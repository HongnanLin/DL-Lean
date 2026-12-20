"""Evidence shared by Atlas, research-gate and the stand-alone CLI. Never execute project code."""

import functools
import hashlib
import json
from .documents import loads, metric_parts
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from . import observations, review_events, review_policy


def atomic(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def serialized(fn):
    @functools.wraps(fn)
    def write(project, *args, **kwargs):
        root = Path(project) / ".atlas-autopilot"
        require(not root.is_symlink(), "metadata path cannot be a link")
        root.mkdir(parents=True, exist_ok=True)
        # Shared with project_store, which also locks the stable directory inode.
        with review_events.directory_lock(root, writer=True):
            return fn(project, *args, **kwargs)

    return write


def digest_stream(source):
    """Read an already opened file without re-resolving its path."""
    if hasattr(hashlib, "file_digest"):
        return hashlib.file_digest(source, "sha256").hexdigest()
    h = hashlib.sha256()
    for chunk in iter(lambda: source.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def digest(path):
    with path.open("rb") as source:
        return digest_stream(source)


def typed(x):
    return type(x) in (int, float) and math.isfinite(x)


def require(ok, why):
    if not ok:
        raise ValueError(why)


# "example_single_token/" is a scientific directory. Never exempt a
# filename, nor skip scanning the rest of the path or an actual secret prefix.
PRIVATE = re.compile(
    r"(?i)(?:^|[/_. -])(?:auth(?:entication)?|(?!(?<=single_)token/)tokens?|"
    r"secrets?|credentials?|passwd|passwords?|private[-_]?key|api[-_]?key|"
    r"id_rsa|id_ed25519|[.]env)(?:$|[./_ -])"
)


def local(root, rel):
    root = Path(root).resolve()
    requested = root / rel
    file = requested.resolve()
    require(
        file.is_relative_to(root) and file == requested.absolute() and file != root,
        "indirect or external evidence path",
    )
    name = file.relative_to(root)
    require(
        not PRIVATE.search(name.as_posix())
        and all(not p.startswith(".") or p == ".atlas-autopilot" for p in name.parts),
        "private or hidden evidence path",
    )
    require(file.is_file(), f"missing project evidence: {name}")
    stat = file.lstat()
    require(stat.st_nlink == 1, "aliased evidence file")
    observations.watch(file, stat)
    return file


def metric(root, row):
    rel, key = row["metric_source"].split("#", 1)
    raw = local(root, rel).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row.get("artifact_sha256"), "source SHA256 mismatch")
    doc = cur = loads(raw)
    for part in metric_parts(key):
        if isinstance(cur, list):
            require(
                re.fullmatch(r"(?:0|[1-9][0-9]*)", part) and int(part) < len(cur),
                "bad metric array index",
            )
            cur = cur[int(part)]
        else:
            require(isinstance(cur, dict) and part in cur, "missing metric field")
            cur = cur[part]
    if not key.startswith("/"):
        key = key.lstrip("$.")
    score = row.get("score", row.get("measured_score"))
    if "score" in row and "measured_score" in row:
        require(
            typed(row["measured_score"]) and row["measured_score"] == score,
            "score cannot override measured_score",
        )
    require(typed(cur) and typed(score) and abs(cur - score) <= 1e-4, "raw score mismatch")
    return doc, key, cur


def outcome(errors, **extra):
    return dict(
        status="fail" if errors else "pass",
        detail=" | ".join(errors[:6]) or "verified",
        failures=errors,
        **extra,
    )


def checked(fn):
    @functools.wraps(fn)
    def check(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            ArithmeticError,
            RuntimeError,
            SyntaxError,
            ImportError,
        ) as exc:
            return outcome([f"{fn.__name__}: invalid/missing evidence ({exc})"])

    return check


@checked
def board(project, *, task_type):
    doc = loads(local(project, ".atlas-autopilot/RESULTS_BOARD.json").read_bytes())
    rows = doc.get("arms") or doc.get("entries") or []
    if isinstance(rows, dict):
        rows = list(rows.values())
    groups, claims = defaultdict(dict), []
    errors, mismatches, drift, seen = [], [], [], set()
    configs = defaultdict(list)
    nr = nc = verified = 0
    for a in rows:
        name = a.get("arm_id")
        candidate = a.get("role") == "candidate"
        nc += candidate
        nr += a.get("role") == "rival"
        try:
            require(
                name
                and (a.get("track"), name, a.get("metric_name"), a.get("eval_panel_id"))
                not in seen,
                "missing/duplicate arm",
            )
            seen.add((a.get("track"), name, a.get("metric_name"), a.get("eval_panel_id")))
            raw, key, val = metric(project, a)
            verified += 1
            n = a.get("n_samples")
            if candidate or n is not None:
                require(type(n) is int and n > 0, "invalid n_samples")
            for interval in [a] + [
                v for k, v in a.items() if v is not None and k.startswith("paired_vs_")
            ]:
                lo, hi = interval.get("ci95_low"), interval.get("ci95_high")
                if interval is not a or (candidate and n >= 30) or lo is not None or hi is not None:
                    require(typed(lo) and typed(hi) and lo <= hi, "missing/nonfinite/inverted CI")
            has = any(
                a.get(k) is not None
                for k in (
                    "seed_mean",
                    "seed_std",
                    "multi_seed_summary",
                    "seed_range",
                    "seed_min",
                    "seed_max",
                )
            ) or a.get("n_seeds") not in (None, 1)
            if not has and not (candidate and task_type == "stochastic") and "seed" not in raw:
                continue
            fp = raw.get("fingerprints") or {}
            seed = raw.get("seed", fp.get("seed"))
            if not has and a.get("claim_scope") == "single_run" and a.get("n_seeds", 1) == 1:
                require(type(seed) is int and seed == a.get("seed", seed), "unverified single seed")
                continue
            model = raw.get("model_kind") or raw.get("model") or fp.get("model")
            method = raw.get("method") or fp.get("method")
            protocol = raw.get("protocol_fingerprint") or fp.get("panel_sha256")
            if (
                not has
                and not (candidate and task_type == "stochastic")
                and not (model and method and protocol)
            ):
                continue
            require(
                type(seed) is int and a.get("seed", seed) == seed == fp.get("seed", seed),
                "seed mismatch",
            )
            require(
                model and method and protocol and a.get("metric_name"),
                "missing raw model/method/protocol/metric",
            )
            if a.get("protocol_fingerprint"):
                prefix = str(a["protocol_fingerprint"])
                require(
                    protocol == prefix or (len(prefix) >= 16 and protocol.startswith(prefix)),
                    "protocol mismatch",
                )
            unit = [
                model,
                method,
                raw.get("order"),
                raw.get("task_order"),
                protocol,
                metric_parts(key),
                a.get("metric_name"),
                a.get("eval_panel_id"),
                a.get("direction"),
                n,
                {
                    k: raw.get(k)
                    for k in ("variant", "budget", "dataset", "split", "config", "hyperparameters")
                },
                {
                    k: fp.get(k)
                    for k in (
                        "model",
                        "method",
                        "order",
                        "panel_sha256",
                        "gen_sha256",
                        "stream_mode",
                        "variant",
                        "budget",
                        "split",
                        "dataset",
                    )
                },
            ]
            group = json.dumps(unit, sort_keys=True)
            configs[group].append(
                {
                    k: json.dumps(v, sort_keys=True)
                    for k, v in fp.items()
                    if k not in ("seed", "runner_sha256")
                }
            )
            require(seed not in groups[group], "duplicate seed in cohort")
            groups[group][seed] = (val, fp.get("runner_sha256"))
            if has or (candidate and task_type == "stochastic"):
                claims.append((name, group, a))
        except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
            errors.append(f"{name}: {exc}")
    for name, group, row in claims:
        parts = groups[group]
        vals = [v for v, _ in parts.values()]
        summary = row.get("multi_seed_summary") or {}
        settings = configs[group]
        keys = set().union(*settings)
        conflicting = any(len({d[k] for d in settings if k in d}) > 1 for k in keys)
        incomplete = any(set(d) != keys for d in settings)
        ok = (
            not conflicting
            and len(vals) >= 3
            and type(row.get("n_seeds")) is int
            and len(vals) == row["n_seeds"]
        )
        if ok:
            stats = dict(
                seed_mean=statistics.mean(vals),
                seed_std=statistics.stdev(vals),
                seed_min=min(vals),
                seed_max=max(vals),
                seed_range=max(vals) - min(vals),
            )
            ok = all(
                typed(row.get(k)) and abs(row[k] - v) <= 1e-4
                for k, v in stats.items()
                if k in row or k == "seed_mean"
            )
            ok &= sorted(summary.get("seeds", parts)) == sorted(parts) and summary.get(
                "n_seeds", len(parts)
            ) == len(parts)
            for k in ("mean", "std", "GSM_strict_mean", "GSM_strict_std"):
                if k in summary and (not k.startswith("GSM") or "GSM" in row["metric_name"]):
                    ok &= (
                        typed(summary[k])
                        and abs(summary[k] - stats["seed_" + k.split("_")[-1]]) <= 1e-4
                    )
        if not ok:
            errors.append(f"{name}: seed cohort/summary mismatch ({len(parts)} distinct)")
            mismatches.append(name)
        elif incomplete or len({h for _, h in parts.values()}) > 1:
            drift.append(name)
    if not nc:
        errors.append("no candidates")
    result = outcome(
        errors,
        total_arms=len(rows),
        candidates=nc,
        rivals=nr,
        has_rivals=bool(nr),
        raw_scores_verified=verified,
        seed_mismatches=mismatches,
        runner_drift=drift,
    )
    if drift and not errors:
        result.update(
            status="warn",
            detail="runner hashes or configuration fields differ across seeds, verify equivalence",
        )
    return result


def validate_plan(plan):
    from . import comparison_protocol as protocol

    protocol.validate_basics(plan)


def _history(project, check_sources=True):
    from . import comparison_protocol as protocol

    project = Path(project).resolve()
    d = project / ".atlas-autopilot"
    f = d / "BENCHMARK_ANCHOR.json"
    record = d / "benchmark-history"
    require(
        f.resolve() == f.absolute() and record.resolve() == record.absolute(),
        "benchmark pointers cannot be links",
    )
    raw = local(project, f).read_bytes()
    entry = loads(raw)
    sha = first = hashlib.sha256(raw).hexdigest()
    history = set()
    last_time = None
    time_after_registration = False
    while sha:
        require(sha not in history and re.fullmatch("[0-9a-f]{64}", sha), "invalid plan lineage")
        history.add(sha)
        snap = record / (sha + ".json")
        require(
            snap.resolve() == snap.absolute() and snap.is_file(), "missing benchmark history file"
        )
        data = local(project, snap).read_bytes()
        require(hashlib.sha256(data).hexdigest() == sha, "benchmark plan changed outside freeze")
        current = loads(data)
        require(
            typed(current["frozen_at"])
            and (last_time is None or current["frozen_at"] <= last_time),
            "implausible plan chronology",
        )
        last_time = current["frozen_at"]
        require(
            type(current["retrospective"]) is bool
            and (
                not (current["retrospective"] or current.get("previous"))
                or protocol.filled(current.get("reason"))
            ),
            "unexplained late registration or amendment",
        )
        time_after_registration |= current["retrospective"]
        sha = current.get("previous")
    require(
        history == {x.stem for x in record.glob("*.json") if re.fullmatch(r"[0-9a-f]{64}", x.stem)},
        "benchmark pointer omits a saved revision",
    )
    if check_sources:
        validate_plan(entry["plan"])
        require(
            protocol.sources(project, entry["plan"]) == entry.get("sources", {}),
            "published source changed after benchmark registration",
        )
    require(digest(f) == first, "benchmark changed during verification")
    return entry, first, len(history), time_after_registration


@serialized
def freeze(project, path, reason=""):
    from . import comparison_protocol as protocol

    project = Path(project).resolve()
    plan = loads(path.read_bytes())
    validate_plan(plan)
    if plan.get("schema") == protocol.SCHEMA:
        from . import obligations

        for key, panel in plan["panels"].items():
            protocol.validate_anchor(plan, key)
            obligations.validate(panel, obligations._names(plan, key))
    proofs = protocol.sources(project, plan)
    d = project / ".atlas-autopilot"
    file = d / "BENCHMARK_ANCHOR.json"
    record = d / "benchmark-history"
    require(
        file.resolve() == file.absolute() and record.resolve() == record.absolute(),
        "benchmark paths cannot be links",
    )
    if file.exists():
        old, previous, _, prior_late = _history(project, check_sources=False)
        require(
            old["plan"].get("schema") != protocol.SCHEMA or plan.get("schema") == protocol.SCHEMA,
            "structured protocol cannot be downgraded",
        )
    else:
        old = previous = None
        prior_late = False
        require(not any(record.glob("*.json")), "anchor missing from existing history")
    board_file = d / "RESULTS_BOARD.json"
    results = (
        loads(local(project, board_file).read_bytes())
        if board_file.exists() or board_file.is_symlink()
        else {}
    )
    late = bool(prior_late or results.get("arms") or results.get("entries"))
    require(
        not (late or old) or protocol.filled(reason),
        "late registration/amendment requires --reason",
    )
    import time

    entry = dict(
        plan=plan,
        retrospective=late,
        reason=reason,
        frozen_at=time.time(),
        previous=previous,
        sources=proofs,
    )
    record.mkdir(exist_ok=True)
    encoded = json.dumps(entry, ensure_ascii=False, indent=2, allow_nan=False).encode()
    sha = hashlib.sha256(encoded).hexdigest()
    archive = record / (sha + ".json")
    require(not archive.exists(), "duplicate plan history")
    atomic(archive, entry)
    require(digest(archive) == sha, "benchmark archive mismatch")
    atomic(file, entry)
    return dict(
        status="pass",
        sha256=sha,
        retrospective=late,
        sources=len(proofs),
        protocol_evidence="structured"
        if plan.get("schema") == protocol.SCHEMA
        else "legacy_declaration",
    )


@checked
def benchmark(project):
    from . import comparison_protocol as protocol

    entry, sha, count, late = _history(project)
    plan = entry["plan"]
    return outcome(
        [],
        task_type=plan["task_type"],
        retrospective=late,
        revisions=count,
        sha256=sha,
        sources=len(entry.get("sources", {})),
        protocol_evidence="structured"
        if plan.get("schema") == protocol.SCHEMA
        else "legacy_declaration",
    )


def input_hashes(project, paths):
    require(paths, "missing evidence inputs")
    return {name: digest(local(project, name)) for name in paths}


# Never import a verifier, evaluator or command specified by a project.
TEMPORAL = ("temporal_mr", "temporal_hl")
REGISTRY = {
    "eq_check": ("L1", 3),
    "grad_check": ("L1", 2),
    "traincheck": ("L1", 1),
    "eval_mutate": ("L2", None),
    "parser_check": ("L2", 2),
    "metamorphic": ("L2", 1),
    "paired_exact": ("L2", 3),
    "paired_mean": ("L2", 3),
    "single_exact": ("L2", 2),
    "single_mean": ("L2", 2),
    **{name: ("L2", 2) for name in TEMPORAL},
    "split_audit": ("L3", 2),
    "stats_check": ("L3", 1),
    "ceiling_probe": ("L2", 4),
    "template_shift": ("L2", None),
}


def recompute(name, paths):
    from . import paired, checks_l3_l4, checks_l1_l2

    require(name in REGISTRY, "unregistered check, keep as diagnostic only")
    count = REGISTRY[name][1]
    require(
        paths
        and (count is None or len(paths) == count)
        and len(paths) == len({(p.stat().st_dev, p.stat().st_ino) for p in paths}),
        "wrong number of distinct inputs",
    )
    if name in ("ceiling_probe", "template_shift"):
        from . import arena

        require(len(paths) >= 4, "need a locked spec, panel and at least two prediction files")
        return (arena.ceiling if name == "ceiling_probe" else arena.shift)(*paths)
    if name in ("eq_check", "grad_check", "parser_check"):
        from . import native_cases

        return native_cases.run(name, paths)
    if name in TEMPORAL:
        from . import temporal

        return temporal.score(*paths, saliency=name == "temporal_hl")
    if name == "split_audit":
        # Only the native default profile, no image paths or project-specified code.
        rows = [checks_l3_l4._load_rows(p) for p in paths]
        keys = checks_l3_l4.DEFAULT_GROUPS + checks_l3_l4.TEXT_FIELDS
        require(
            all(rows)
            and any(
                all(
                    all(
                        checks_l3_l4._norm_text(r.get(k))
                        and (
                            k not in ("question", "prompt", "input", "text")
                            or len(checks_l3_l4._norm_text(r.get(k))) >= 12
                        )
                        for r in part
                    )
                    for part in rows
                )
                for k in keys
            ),
            "no complete shared split field",
        )
        return checks_l3_l4.run_split_audit(*paths)
    if name == "eval_mutate":
        require(
            all(p.suffix in (".py", ".sh") for p in paths),
            "list exact .py/.sh files, not directories or parser commands",
        )
        result = checks_l1_l2.run_eval_mutate(scan_files=[str(p) for p in paths])
        require(result["static_scan"]["files_scanned"] == len(paths), "incomplete static scan")
        return result
    if name == "traincheck":
        return checks_l1_l2.run_traincheck(paths[0])
    if name == "metamorphic":
        return checks_l1_l2.run_metamorphic_check(paths[0])
    if name in ("single_exact", "single_mean"):
        from . import single

        return single.score(*paths, exact=name == "single_exact")
    if name == "paired_exact":
        return paired.score(*paths)
    if name == "paired_mean":
        return paired.mean(*paths)
    return checks_l3_l4.run_stats_check(paths[0])


def replay(project, row):
    name = row["name"]
    require(name in REGISTRY, f"unsupported check {name}, registered: {sorted(REGISTRY)}")
    require(row["layer"] == REGISTRY[name][0], f"{name} requires --layer {REGISTRY[name][0]}")
    require(row["status"] == "pass", "not passed")
    path = local(project, row["evidence_file"])
    require(digest(path) == row["sha256"], "evidence changed")
    refs = row["inputs"]
    order = row.get("input_order", list(refs))
    require(
        isinstance(refs, dict)
        and set(order) == set(refs)
        and len(order) == len(refs)
        and refs == input_hashes(project, order),
        "stale or ambiguous inputs",
    )
    data = loads(path.read_bytes())
    if name == "eval_mutate":
        require(
            not data.get("parser_details") and data.get("static_scan"),
            "only file scan replay is supported, keep parser executions as diagnostics",
        )
    verified = recompute(name, [local(project, k) for k in order])

    def canonical(d):
        return json.dumps(d, sort_keys=True, allow_nan=False)

    require(
        verified["status"] == "pass" and canonical(verified) == canonical(data),
        "independent recomputation differs",
    )
    require(
        refs == input_hashes(project, order) and digest(path) == row["sha256"],
        "changed during replay",
    )
    return verified


def cert_rows(project):
    return loads(local(project, ".atlas-autopilot/DL_LEAN_CERTIFICATES.json").read_bytes())[
        "certificates"
    ]


@checked
def certificates(project, *, proofs=None):
    records = cert_rows(project)
    require(isinstance(records, list) and records, "empty certificates")
    errors, verified = [], {}
    for row in records:
        try:
            key = row.get("id", row["name"])
            require(
                isinstance(key, str) and key.strip() and key not in verified,
                "missing/duplicate check ID",
            )
            proof = replay(project, row)
            if proofs is not None:
                proofs[key] = (row, proof)
            verified[key] = row["layer"]
        except (
            KeyError,
            ValueError,
            OSError,
            TypeError,
            AttributeError,
            ArithmeticError,
            SyntaxError,
            IndexError,
            RecursionError,
            ImportError,
        ) as exc:
            errors.append(f"{row.get('name')}: unverified ({exc})")
    return outcome(
        errors,
        count=len(records),
        independently_recomputed=verified,
        static_only=[r.get("id", r["name"]) for r in records if r["name"] == "eval_mutate"],
    )


def review_fixed_paths(project):
    fixed = [
        ".atlas-autopilot/" + k + ".json"
        for k in (
            "RESULTS_BOARD",
            "HARNESS_LOCK",
            "EVAL_LOCK",
            "BENCHMARK_ANCHOR",
            "BASELINE_FIDELITY",
            "DL_LEAN_CERTIFICATES",
        )
    ]
    fixed += [
        "paper/main.tex",
        "paper/main.pdf",
        "paper/CLAIMS.json",
        "paper/TABLE_PROVENANCE.json",
    ]
    # Omission decisions affect a manuscript. Keep historical, pre-manuscript
    # scale audits stable when they never relied on an inventory.
    extra = ["SEALED_TEST_VAULT", "CALIBRATION_SOURCE"]
    if (project / "paper/CLAIMS.json").is_file() or (
        project / ".atlas-autopilot/OMISSION_MANIFEST.json"
    ).is_file():
        extra.append("OMISSION_MANIFEST")
    fixed += [
        ".atlas-autopilot/" + key + ".json"
        for key in extra
        if (project / ".atlas-autopilot" / (key + ".json")).exists()
    ]
    return fixed


def _fixed_snapshot(project):
    return {
        k: digest(local(project, k)) if (project / k).is_file() else None
        for k in review_fixed_paths(project)
    }


def snapshot(project, paths):
    return input_hashes(project, paths) | _fixed_snapshot(project)


def receipt_verdict(receipt):
    sub = receipt.get("receipt") or {}
    text = str(
        sub.get("summary")
        or receipt.get("reply_summary")
        or receipt.get("result")
        or receipt.get("final_message")
        or receipt.get("output")
        or receipt.get("summary")
        or ""
    ).strip()
    votes = re.findall(r"(?im)^\s*VERDICT\s*=\s*(PASS|FAIL|UNVERIFIED)\s*$", text)
    if len(votes) != 1 or not re.match(r"(?i)^VERDICT\s*=", text):
        return "unverified"
    vote = votes[0].lower()
    if vote == "pass":
        if re.search(r"(?im)\bVERDICT\s*[:=]\s*(?:FAIL|UNVERIFIED|BLOCKED)\b", text) or str(
            sub.get("status") or ""
        ).strip().lower() in {"failed", "blocked", "error", "cancelled"}:
            return "unverified"
        for key in ("reply_summary", "reply_full", "result", "final_message", "output", "summary"):
            alt = receipt.get(key)
            if isinstance(alt, str) and re.search(
                r"(?im)\bVERDICT\s*[:=]\s*(?:FAIL|UNVERIFIED|BLOCKED)\b", alt
            ):
                return "unverified"
    if vote == "pass" and (
        sub.get("blockers")
        or receipt.get("blockers")
        or receipt.get("error")
        or receipt.get("science_verdict") not in (None, "pass")
        or sub.get("science_verdict") not in (None, "pass")
    ):
        return "unverified"
    return vote


def model_family(name):
    key = str(name or "").strip().lower()
    if not key:
        return ""
    found = [
        family
        for family, rule in (
            ("openai", r"(?:^|[/_: .-])(?:gpt|codex|o[134])(?:[-.:\d]|$)"),
            ("google", r"(?:^|[/_: .-])gemini(?:[-.:\d]|$)"),
            ("anthropic", r"(?:^|[/_: .-])(?:claude|opus|sonnet|haiku)(?:[-.:\d]|$)"),
        )
        if re.search(rule, key)
    ]
    return found[0] if len(found) == 1 else ""


def check_independence(receipt):
    worker = (
        receipt.get("worker_sid")
        or receipt.get("thread_id")
        or receipt.get("codex_thread_id")
        or receipt.get("codex_dispatch_id")
    )
    parent = receipt.get("parent_sid") or receipt.get("agy_session_id")
    require(
        worker and parent and worker != parent and not receipt.get("worker_reused"),
        "not an independent session",
    )
    parent_family = model_family(receipt.get("parent_model"))
    worker_family = model_family(receipt.get("model_used"))
    require(
        not (parent_family and worker_family and parent_family == worker_family),
        "same-family review cannot provide independent verification",
    )
    # Standalone builds never infer reviewer identity from local chat history.
    require(
        receipt.get("cross_model_verified") is True,
        "missing heterogeneous auditor attestation, use verified Atlas task",
    )


def check_reviewer_identity(receipt):
    check_independence(receipt)
    if receipt.get("cross_model_verified") is True:
        require(
            model_family(receipt.get("parent_model")) and model_family(receipt.get("model_used")),
            "an attestation alone does not identify both model families",
        )
    worker = receipt.get("worker_sid") or receipt.get("thread_id") or receipt.get("codex_thread_id")
    require(
        isinstance(worker, str) and worker.strip() and worker != receipt.get("codex_dispatch_id"),
        "review must identify an independent worker session",
    )
    for key, expected in (
        ("turn_count", 1),
        ("rollover_count", 0),
        ("pre_row_count", 0),
        ("pre_total_rows", 0),
    ):
        if receipt.get(key) is not None:
            require(
                type(receipt[key]) is int and receipt[key] == expected,
                "review history is not empty at dispatch",
            )
    if "agent_id" in receipt:
        require(
            receipt.get("preset") == "red-team-skeptic"
            and receipt.get("sandbox") == "review_blind",
            "a custom alias does not identify an independent reviewer",
        )


def check_auditor(receipt):
    check_reviewer_identity(receipt)
    require(receipt_verdict(receipt) == "pass", "missing unambiguous scientific PASS")


def outstanding_reviews(project, target, scope, revision, registered):
    return review_events.outstanding(project, target, scope, revision, registered)


def validate_review(project, receipt, target, scope, revision):
    check_auditor(receipt)
    require(receipt.get("status") in review_events.DONE, "audit job unfinished")
    require(
        review_events.header(receipt, include_probes=scope == "probe_only")
        == (target, scope, revision),
        "review scope/revision mismatch",
    )
    if receipt.get("task_id") or receipt.get("agent_id") or receipt.get("specialist_id"):
        require(
            receipt.get("specialist_id") == "red-team-skeptic", "registered receipt is not a review"
        )
    if receipt.get("cwd"):
        cwd = Path(receipt["cwd"])
        require(
            cwd.is_absolute() and cwd.resolve().is_relative_to(project.resolve()),
            "review receipt is from another project",
        )
    else:
        # Some bridge generations lacked cwd. Only a previously bound parent may vouch for it.
        parent = review_events.participant(
            receipt.get("parent_sid") or receipt.get("agy_session_id")
        )
        require(
            review_events.associated(review_events.receipt_roots()[0], parent, project),
            "a review without a directory needs an independent project binding",
        )


REVIEW_FIELDS = frozenset(
    (
        "claim_code_match",
        "confounder_free",
        "global_board_verified",
        "mechanism_consistent",
        "prior_art_clean",
    )
)
REVIEW_SCOPES = ("scale", "submission")


def indexed_audits(doc):
    """Keep the latest entry per target and purpose. A tied negative always takes priority.

    A broken current record is not a deletion and must not silently restore an older pass.
    Unscoped entries are historical discussion notes only.
    """
    snapshots, history = doc["audits"], doc.get("history", [])
    require(isinstance(snapshots, dict) and isinstance(history, list), "invalid audit collection")
    rows = []
    for k, v in snapshots.items():
        require(isinstance(v, dict) and v.get("target_id", k) == k, "invalid audit snapshot")
        rows.append(dict(v, target_id=k))
    selected = {}
    for r in history + rows:
        require(
            isinstance(r, dict) and isinstance(r.get("target_id"), str),
            "invalid audit registration",
        )
        target, scope = r["target_id"], r.get("scope")
        if scope not in REVIEW_SCOPES:
            require(scope in (None, "probe_only"), "invalid audit scope")
            continue
        require(
            review_events.VALID_TARGET.fullmatch(target) and target not in (".", ".."),
            "invalid audit target",
        )
        require(review_events.epoch(r.get("updated_at")) is not None, "invalid audit timestamp")
        require(
            r.get("verdict") in ("pass", "fail", "unverified", "conditional_pass"),
            "invalid audit verdict",
        )
        key = (target, scope)
        rank = (r["updated_at"], r["verdict"] != "pass")
        if key not in selected or rank > selected[key][0]:
            selected[key] = (rank, r)
        elif rank == selected[key][0] and not rank[1]:
            require(r == selected[key][1], "ambiguous audit snapshot")
    return {k: v[1] for k, v in selected.items()}


@checked
def skeptic(project, target_id="", scope="submission"):
    source = local(project, ".atlas-autopilot/SKEPTIC_AUDIT.json")
    raw_doc = source.read_bytes()
    doc = loads(raw_doc)
    selected = {
        k: v
        for k, v in indexed_audits(doc).items()
        if k[1] == scope and (not target_id or k[0] == target_id)
    }
    require(len(selected) == 1, f"missing/ambiguous {scope} audit, specify target-id")
    (target, _), r = next(iter(selected.items()))
    verdict, error = review_policy.decision(doc, target, scope, True, False)
    require(not error and verdict == "pass", error or "invalid registration")
    return _verified_audit(
        project, raw_doc, target, scope, r, vetoes=review_policy.denials(doc, target, scope)
    )


@checked
def probe_recheck(project, document, target, row):
    """Review a recorded probe veto. This cannot grant a scale or submission pass."""
    resolved = {}
    verdict, error = review_policy.decision(
        document, target, "probe_only", False, True, resolutions=resolved
    )
    require(not error and verdict == "pass", error or "unresolved probe challenge")
    rec, vetoes = resolved["probe_only"]
    require(row == rec, "probe registration changed")
    return veto_clearance(project, document, target, "probe_only", rec, vetoes)


@checked
def current_probe_recheck(project, target):
    """Replay a previously challenged probe for discussion eligibility only."""
    doc = loads(local(project, ".atlas-autopilot/SKEPTIC_AUDIT.json").read_bytes())
    row = review_policy.other_challenges(doc)[(target, "probe_only")]
    return probe_recheck(project, doc, target, row)


@checked
def veto_clearance(project, document, target, scope, record, vetoes):
    """A fast-probe exemption cannot undo an observed veto by itself.

    This is only a check of a specific re-review. It issues no positive
    release verdict and it requires no panel for an ordinary unopposed probe.
    """
    require(vetoes and scope in (*REVIEW_SCOPES, "probe_only"), "missing veto scope")
    root = Path(project).resolve()
    raw_doc = local(root, ".atlas-autopilot/SKEPTIC_AUDIT.json").read_bytes()
    require(loads(raw_doc) == document, "audit history changed before verification")
    require(
        record.get("target_id") == target and record.get("scope") == scope,
        "veto clearance target mismatch",
    )
    return _verified_audit(root, raw_doc, target, scope, record, vetoes=vetoes)


def check_re_review_time(receipt, r, vetoes):
    """Reject a cached, simultaneous or recycled receipt for a known denial."""
    if vetoes:
        started = review_events.epoch(receipt.get("created_at"))
        finished = review_events.epoch(receipt.get("finished_at"))
        stamp = review_events.epoch(r.get("updated_at"))
        require(
            started and finished and stamp and started <= finished <= stamp,
            "cannot confirm re-review chronology",
        )
        ids = {
            str(receipt.get(k) or "")
            for k in (
                "task_id",
                "dispatch_id",
                "worker_sid",
                "thread_id",
                "codex_thread_id",
                "agent_id",
                "codex_dispatch_id",
            )
        }
        for denial in vetoes:
            earlier = denial.get("updated_at")
            require(
                review_events.epoch(earlier),
                "missing veto time, restore original dated registration",
            )
            require(started > earlier, "re-review did not start after the registered veto")
            old_ref = str(denial.get("auditor_ref") or "").removesuffix(".json")
            require(
                (not old_ref or old_ref not in ids)
                and (
                    not denial.get("receipt_sha256")
                    or denial["receipt_sha256"] != r["receipt_sha256"]
                ),
                "an auditor receipt cannot clear its own veto",
            )


def _verified_audit(project, raw_doc, target, scope, r, *, vetoes=None):
    require(
        r["verdict"] == "pass"
        and r.get("auditor_verified") is True
        and r.get("blockers", []) == [],
        f"{target}/{scope}: no verified pass",
    )
    require(
        isinstance(r["checks"], dict)
        and REVIEW_FIELDS <= set(r["checks"])
        and all(v == "pass" for v in r["checks"].values()),
        "incomplete checks",
    )
    require(
        isinstance(r.get("review_paths"), list)
        and r["review_paths"]
        and all(isinstance(name, str) and name for name in r["review_paths"]),
        "missing audit inputs",
    )
    path = review_events.active_receipt(r["receipt_path"])
    raw = review_events.receipt_bytes(path)
    receipt = loads(raw)
    review_events.validate_source(path, receipt)
    require(
        hashlib.sha256(raw).hexdigest() == r["receipt_sha256"]
        or (
            r.get("review_payload_sha256")
            and review_events.semantic_digest(receipt) == r["review_payload_sha256"]
        ),
        "stale auditor receipt",
    )
    require(r["reviewed"] == snapshot(project, r["review_paths"]), "stale audit target")
    ref = r["auditor_ref"].removesuffix(".json")
    require(
        ref
        and ref
        in {
            receipt.get(k)
            for k in (
                "task_id",
                "dispatch_id",
                "worker_sid",
                "thread_id",
                "codex_thread_id",
                "agent_id",
            )
        },
        "receipt id mismatch",
    )
    revision = review_id(project, r["review_paths"])
    validate_review(project, receipt, target, scope, revision)
    check_re_review_time(receipt, r, vetoes)
    conflicts = outstanding_reviews(project, target, scope, revision, receipt)
    require(
        r["reviewed"] == snapshot(project, r["review_paths"])
        and review_events.receipt_bytes(path) == raw
        and local(project, ".atlas-autopilot/SKEPTIC_AUDIT.json").read_bytes() == raw_doc,
        "evidence changed during review check",
    )
    return outcome(
        [
            f"skeptic: unresolved {x['verdict']} {x['ref']} for {target}/{scope} revision {revision[:12]}"
            for x in conflicts
        ],
        target=target,
        scope=scope,
        registered=ref,
        revision=revision,
        conflicts=conflicts,
    )


def review_id(project, paths):
    return hashlib.sha256(json.dumps(snapshot(project, paths), sort_keys=True).encode()).hexdigest()


@checked
def _revision(project, proofs=None):
    """Check a single revision across slow replays, review and final decision."""
    pinned = _fixed_snapshot(project)
    if proofs is not None:
        for row, _ in proofs.values():
            for path, expected in ((row["evidence_file"], row["sha256"]), *row["inputs"].items()):
                require(
                    digest(local(project, path)) == expected,
                    "certified input changed during verification",
                )
        if pinned.get("paper/CLAIMS.json"):
            manifest = loads(local(project, "paper/CLAIMS.json").read_bytes())
            require(
                input_hashes(project, manifest["files"]) == manifest["files"],
                "manuscript evidence changed during verification",
            )
        require(observations.stable(), "input changed after it was first read")
    return dict(
        status="pass", pin=hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest()
    )


@observations.isolated
def verdict(
    project,
    scope,
    target="",
    *,
    task_type=None,
    include_deferred=False,
    skip_static_scan=False,
    preflight=False,
    writing=False,
):
    """One read-only evaluation shared by the CLI, launch gate and Atlas.

    Diagnostics deferred to submission are never counted as evidence for scaling.
    CLI-only skip flags cannot produce a verified release.
    """
    from . import truth_check as truth

    require(scope in ("probe_only", "scale", "submission"), "invalid verification scope")
    require(not writing or scope == "submission", "writing checks require submission evidence")
    diagnostic = bool(preflight or scope == "probe_only")
    project = Path(project).resolve()
    target = target or ""
    start = None if diagnostic else _revision(project)
    plan = benchmark(project)
    if plan.get("task_type") == "stochastic" or task_type == "stochastic":
        task_type = "stochastic"
    else:
        task_type = plan.get("task_type", task_type or "stochastic")
    scan = project
    if (
        scope in ("probe_only", "scale")
        and target
        and Path(target).name == target
        and target not in (".", "..")
    ):
        folder = (project / "experiments" / target).resolve()
        if folder.is_relative_to(project) and folder.is_dir():
            scan = folder
    proofs = {}
    checks = {
        "benchmark_anchor": plan,
        "recomputed_checks": certificates(project, proofs=proofs),
        "static_scan": (
            {"status": "warn", "detail": "skipped"}
            if skip_static_scan
            else checked(truth.scan_scripts_static)(scan)
        ),
        "eval_lock": truth._check_eval_lock(project),
        "sealed_test": (
            checked(truth.sealed_test_status)(project)
            if (project / ".atlas-autopilot/SEALED_TEST_VAULT.json").exists()
            else dict(
                status="warn",
                present=False,
                detail="no sealed-test access registry, isolation unverified",
            )
        ),
    }
    if plan.get("status") == "pass" and (
        plan.get("protocol_evidence") == "legacy_declaration" or plan.get("retrospective")
    ):
        details = []
        if plan.get("protocol_evidence") == "legacy_declaration":
            details.append("legacy protocol declaration, independently verify equivalence")
        if plan.get("retrospective"):
            details.append("registered or amended after results, disclose retrospective selection")
        checks["benchmark_provenance"] = dict(status="warn", detail=" | ".join(details))
    if scope in ("scale", "submission"):
        from . import obligations

        checks["obligations"] = checked(obligations.inspect)(project, proofs=proofs, scope=scope)
        checks["harness_lock"] = truth.release_calibration(project)
    deferred = {}
    if scope == "probe_only":
        deferred["needed_for_scale"] = {
            k: checks.pop(k)
            for k in ("benchmark_anchor", "recomputed_checks", "eval_lock")
            if not (
                project
                / ".atlas-autopilot"
                / {
                    "benchmark_anchor": "BENCHMARK_ANCHOR.json",
                    "recomputed_checks": "DL_LEAN_CERTIFICATES.json",
                    "eval_lock": "EVAL_LOCK.json",
                }[k]
            ).exists()
        }
    if scope == "submission" or include_deferred:
        results = board(project, task_type=task_type)
        scholarly = checks if scope == "submission" else deferred
        scholarly.update(
            # Calibration and panel obligations apply before either release.
            baseline_fidelity=checked(truth._check_baseline_fidelity)(
                project, required=bool(results.get("has_rivals", True))
            ),
            results_board=results,
            disk_inventory=checked(truth._check_disk_inventory)(project),
        )
        if results.get("runner_drift"):
            scholarly["runner_consistency"] = outcome(
                [
                    "seed metadata differs, align runner/configuration or restrict claims to single runs"
                ]
            )
    # A clean pre-writing review cannot certify a manuscript that does not exist.
    # A partially written paper is always checked, even at the writing gateway.
    manuscript = any(
        (project / "paper" / name).exists() or (project / "paper" / name).is_symlink()
        for name in ("main.tex", "main.pdf", "CLAIMS.json")
    )
    if scope == "submission" and (manuscript or not writing):
        from . import claims

        checks["paper_claims"] = checked(claims.audit)(project)
        if plan.get("protocol_evidence") == "legacy_declaration":
            checks["benchmark_provenance"] = outcome(
                [
                    "submission requires a structured comparison protocol; migrate with benchmark --upgrade-template and --freeze PLAN --reason REASON"
                ]
            )
    if scope in ("scale", "submission") and skip_static_scan:
        checks["static_scan"] = outcome(["cannot skip the static scan during a formal check"])
    # Re-read the current review at the last possible point, after the potentially slow file checks.
    if not diagnostic:
        checks["skeptic_audit"] = skeptic(project, target, scope)
        if not any(item.get("status") == "fail" for item in checks.values()):
            end = _revision(project, proofs)
            if end["status"] == "fail" or start != end:
                checks["revision_integrity"] = outcome(
                    ["project changed during verification; rerun on a stable revision"]
                )
    else:
        checks["review_boundary"] = dict(
            status="warn",
            detail="independent review not evaluated in this read-only preflight; no authorization",
        )
    failures = []
    warnings = []
    for name, record in checks.items():
        if not isinstance(record, dict) or record.get("status") not in ("pass", "warn", "fail"):
            failures.append(name + ": no verifiable result")
            continue
        why = record.get("detail") or "; ".join(str(x) for x in (record.get("failures") or []))
        if record["status"] == "fail":
            failures.append(f"{name}: {why or 'unresolved check'}")
        elif record["status"] == "warn":
            note = why or str(record.get("finding_count", 0)) + " warnings"
            warnings.append(f"{name}: {note}")
    ready = not failures and not skip_static_scan and not diagnostic
    schema = (
        "atlas.review-preflight@1"
        if diagnostic
        else "atlas.writing-readiness@1"
        if writing
        else "atlas.release-verdict@1"
    )
    return dict(
        schema=schema,
        scope=scope,
        target_id=target,
        task_type=task_type,
        preflight=diagnostic,
        status="fail" if failures else ("warn" if warnings else "pass"),
        verified=ready and not writing,
        writing_ready=bool(ready and writing),
        hard_failures=failures,
        warnings=warnings,
        checks=checks,
        deferred_to_submission=deferred,
    )


def release_checks(project, scope, target="", *, certificate_details=None, audit_details=None):
    if scope not in ("scale", "submission"):
        return ["diagnostic scopes cannot authorize a release"]
    result = verdict(project, scope, target)
    if certificate_details is not None:
        certificate_details.update(result["checks"]["recomputed_checks"])
    if audit_details is not None:
        audit_details.update(result["checks"]["skeptic_audit"])
    return result["hard_failures"]
