"""Per-project trial history, serialized on the append-only file. CPU and local disk only."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from .documents import loads
from .integrity import atomic, digest, local, require, typed

FILE = "TRIAL_LEDGER.jsonl"
HEAD = "TRIAL_LEDGER.head.json"
SCHEMA = "dl-lean.trial@1"
ZERO = "0" * 64


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def fingerprint(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def git_revision(project):
    try:
        p = subprocess.run(["git", "-C", str(project), "rev-parse", "--verify", "HEAD"],
                           stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, capture_output=False,
                           stdout=subprocess.PIPE, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return None
    commit = p.stdout.strip()
    return commit if p.returncode == 0 and re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", commit) else None


def _identity(panel_sha256, config, commit):
    require(_sha(panel_sha256) and type(config) is dict and all(type(k) is str for k in config),
            "use a panel digest and a JSON configuration object")
    require(commit is None or isinstance(commit,str) and re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})",commit),
            "use a full lowercase Git commit id")
    return dict(panel_sha256=panel_sha256, config_sha256=fingerprint(config), git_commit=commit)


def _outcome(exit_code, metric):
    require(type(exit_code) is int and (typed(metric) or exit_code != 0 and metric is None),
            "require an integer exit code and a finite primary metric for successful runs")
    return dict(exit_code=exit_code, metric=metric)


def _fold(row, index, previous, trials):
    require(row["schema"] == SCHEMA and type(row["sequence"]) is int and row["sequence"] == index
            and row["prev_sha256"] == previous and _sha(row["config_sha256"])
            and _sha(row["panel_sha256"]) and _sha(row["sha256"]), "invalid trial linkage")
    commit = row["git_commit"]
    require(commit is None or isinstance(commit,str) and re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})",commit),
            "invalid recorded commit")
    trial, kind = row["trial_id"], row["event"]
    require(type(trial) is int and kind in ("start","finish","trial"), "invalid trial event")
    if kind == "finish":
        first = trials.get(trial)
        require(first and first["event"] == "start" and all(first[k]==row[k] for k in
                ("panel_sha256","config_sha256","git_commit")), "unmatched or duplicate trial completion")
    else:
        require(trial==index and trial not in trials, "invalid trial id")
    if kind == "start":
        require(row["exit_code"] is None and row["metric"] is None, "premature trial outcome")
    else:
        _outcome(row["exit_code"],row["metric"])
    require(set(row) == {"schema","sequence","prev_sha256","sha256","trial_id","event","panel_sha256",
                         "config_sha256","git_commit","exit_code","metric"} and
            fingerprint({k:v for k,v in row.items() if k!="sha256"}) == row["sha256"], "trial digest mismatch")
    # Preserve the linked start digest in memory only. The on-disk schema is unchanged.
    trials[trial] = dict(row,start_sha256=first["sha256"]) if kind=="finish" else row
    return row["sha256"]


@contextmanager
def _locked(root, writer):
    root = Path(root).absolute()
    require(root == root.resolve() and root.is_dir(), "invalid ledger directory")
    path, head = root/FILE, root/HEAD
    require(not head.is_symlink() and not path.is_symlink(), "indirect trial files")
    if head.exists():
        require(path.is_file(), "ledger removed but head survives")
    flags = os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    if writer:
        flags |= os.O_RDWR | os.O_APPEND | os.O_CREAT
    else:
        flags |= os.O_RDONLY
    fd = os.open(path,flags,0o600)
    with os.fdopen(fd,"r+b" if writer else "rb",buffering=0) as stream:
        fcntl.flock(fd,fcntl.LOCK_EX if writer else fcntl.LOCK_SH)
        info = os.fstat(fd)
        require(path.is_file() and info.st_nlink==1 and os.path.samestat(info,path.lstat()), "aliased ledger")
        previous, size, trials = ZERO, 0, {}
        with open(fd,"rb",closefd=False) as reader:
            for size, line in enumerate(reader,1):
                require(line.endswith(b"\n") and len(line)<=4096, "partial or oversized trial event")
                row=loads(line)
                require(canonical(row)+b"\n"==line, "noncanonical trial event")
                previous = _fold(row,size,previous,trials)
        if size or head.exists():
            expected = dict(schema=SCHEMA,events=size,sha256=previous)
            require(canonical(loads(local(root,head).read_bytes()))==canonical(expected),
                    "trial count or trusted tip mismatch")
        else:
            require(writer, "empty or truncated ledger")
        yield stream, size, previous, trials
        require(os.path.samestat(os.fstat(fd),path.lstat()) and path.lstat().st_nlink == 1,
                "ledger replaced during verification")


def _append(root, kind, identity, outcome, trial_id=None):
    require(kind != "finish" or (Path(root)/FILE).exists(), "cannot finish a missing trial")
    with _locked(root,True) as (stream, size, previous, trials):
        if kind == "finish":
            require(type(trial_id) is int and trial_id in trials, "unknown attempt")
            identity = {k:trials[trial_id][k] for k in ("panel_sha256","config_sha256","git_commit")}
        else:
            trial_id = size + 1
        row=dict(schema=SCHEMA,sequence=size+1,prev_sha256=previous,event=kind,trial_id=trial_id,
                 **identity,**outcome)
        row["sha256"]=fingerprint(row)
        _fold(row,size+1,previous,trials)
        payload=canonical(row)+b"\n"
        require(stream.write(payload)==len(payload), "incomplete ledger write")
        os.fsync(stream.fileno())
        atomic(Path(root)/HEAD,dict(schema=SCHEMA,events=size+1,sha256=row["sha256"]))
        return row


def append_trial(project, *, panel_sha256, config, commit, exit_code, metric=None):
    """Import one already completed run, including failures. Prefer begin/finish for new work."""
    return _append(project,"trial",_identity(panel_sha256,config,commit),_outcome(exit_code,metric))


def begin_trial(project, *, panel_sha256, config, commit=None):
    ident=_identity(panel_sha256,config,commit if commit is not None else git_revision(project))
    return _append(project,"start",ident,dict(exit_code=None,metric=None))


def finish_trial(project, trial_id, *, exit_code, metric=None):
    return _append(project,"finish",None,_outcome(exit_code,metric),trial_id)


def summary(project, panel_sha256, *, trial_id=None):
    """Open attempts count, even if the process crashed before returning a metric."""
    require(_sha(panel_sha256), "invalid panel digest")
    with _locked(project,False) as (_,size,head,trials):
        rows=[r for r in trials.values() if r["panel_sha256"]==panel_sha256]
        result=dict(k_ledger=len(rows), pending_trials=sum(r["event"]=="start" for r in rows),
                    failed_trials=sum(r["exit_code"] not in (0,None) for r in rows),
                    missing_commits=sum(r["git_commit"] is None for r in rows),
                    panel_tip_sha256=fingerprint([r["sha256"] for r in rows]),
                    ledger_head_sha256=head, events=size)
        if trial_id is not None:
            require(trial_id in trials and trials[trial_id]["panel_sha256"]==panel_sha256,"trial panel mismatch")
            result["trial"]=dict(trials[trial_id])
            if result["trial"]["event"]=="finish":
                result["start_sha256"]=result["trial"].pop("start_sha256")
        return result


def family(spec_path, spec):
    """Find the owning project, not a caller-selected ledger path."""
    roots = []
    for p in Path(spec_path).absolute().parents:
        if any((p/n).exists() or (p/n).is_symlink() for n in (FILE,HEAD)):
            roots.append(p)
        if (p/".atlas-autopilot"/"BENCHMARK_ANCHOR.json").is_file() or (p/".git").exists():
            break
    require(len(roots)<=1, "ambiguous trial ledger")
    count = len(spec["comparisons"])
    claimed = spec.get("k_claimed",count)
    require(type(claimed) is int and count<=claimed<=2**53, "invalid declared family size")
    if not roots and "panel_sha256" not in spec and "k_claimed" not in spec:
        return {}
    require(roots and _sha(spec.get("panel_sha256")), "provide a panel hash and its actual ledger")
    panel=spec["panel_sha256"]
    info=summary(roots[0],panel)
    require(info["k_ledger"]>0,"no attempts for this panel")
    actual=info["k_ledger"]
    return dict(panel_sha256=panel, k_claimed=claimed,k_effective=max(actual,claimed),
                undisclosed_trials=max(0,actual-claimed),
                **{k:info[k] for k in ("k_ledger","panel_tip_sha256","failed_trials","pending_trials")})


@contextmanager
def track_eval(project, *, panel, config, commit=None):
    """Measure one attempt in Python. Set result['metric'] before leaving the context."""
    root=Path(project).absolute()
    path=local(root,panel)
    sha=digest(path)
    ticket=begin_trial(root,panel_sha256=sha,config=config,commit=commit)
    result={}
    try:
        yield result
        require(digest(local(root,panel))==sha, "panel changed during evaluation")
        require(typed(result.get("metric")), "missing finite primary metric")
    except BaseException as exc:
        code=getattr(exc,"returncode",1)
        finish_trial(root,ticket["trial_id"],exit_code=code if type(code) is int and code else 1)
        raise
    else:
        result["trial"]=finish_trial(root,ticket["trial_id"],exit_code=0,metric=result["metric"])
