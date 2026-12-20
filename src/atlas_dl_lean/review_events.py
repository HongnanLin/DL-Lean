"""Small, append-only observations of *typed* completed audit receipts.

Agents and bridge service directories are the trusted transport. No prompt, model
reply, username or raw path is copied to the journal. The journal can veto a
release. Only a live registered receipt can grant a positive verdict.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

from .documents import loads


DONE = frozenset(("completed", "done", "succeeded", "success"))
SOURCES = (
    ("tasks", "task_id", "agt-"),
    ("instances", "agent_id", "ag-"),
    ("dispatches", "dispatch_id", "d-"),
)
VERSION = "atlas.audit-observation@1"
HEX = re.compile(r"[a-f0-9]{64}")
VALID_REF = re.compile(r"(?:agt|ag|d)-[a-f0-9-]{1,80}")
VALID_TARGET = re.compile(r"[a-zA-Z0-9_.-]{1,128}")


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def project_key(project):
    return fingerprint(str(Path(project).resolve()))


def participant(sid):
    return fingerprint(str(sid)) if sid else ""


def epoch(ts):
    return ts if type(ts) in (float, int) and math.isfinite(ts) and ts > 0 else None


def header(receipt, *, include_probes=False):
    """Match complete fields, never a substring such as 'notrevision=<sha>'."""
    text = str(receipt.get("brief") or receipt.get("prompt") or "")
    words = text.split()

    def one(key):
        values = {x.split("=", 1)[1] for x in words if x.startswith(key + "=")}
        return next(iter(values)) if len(values) == 1 else None

    target, scope, revision = one("target"), one("scope"), one("revision")
    if not revision and not any(x.startswith("revision=") for x in words):
        candidates = {x for x in words if HEX.fullmatch(x)}
        revision = next(iter(candidates)) if len(candidates) == 1 else None
    scopes = ("scale", "submission", "probe_only") if include_probes else ("scale", "submission")
    if (
        not VALID_TARGET.fullmatch(target or "")
        or scope not in scopes
        or not HEX.fullmatch(revision or "")
    ):
        return None
    return target, scope, revision


def semantic_digest(receipt):
    """Transport acknowledgments can change, evidence cannot."""
    fields = (
        "schema",
        "task_id",
        "agent_id",
        "dispatch_id",
        "parent_sid",
        "agy_session_id",
        "specialist_id",
        "worker_sid",
        "thread_id",
        "codex_thread_id",
        "codex_dispatch_id",
        "worker_reused",
        "cross_model_verified",
        "parent_model",
        "model_used",
        "engine_used",
        "pre_row_count",
        "pre_total_rows",
        "sandbox",
        "preset",
        "role_key",
        "permissions",
        "director_epoch",
        "director_engine",
        "review_track",
        "cwd",
        "created_at",
        "started_at",
        "finished_at",
        "status",
        "brief",
        "prompt",
        "receipt",
        "reply_summary",
        "reply_full",
        "result",
        "final_message",
        "output",
        "summary",
        "blockers",
        "science_verdict",
        "turn_id",
        "error",
        "turn_count",
        "rollover_count",
    )
    return fingerprint({key: receipt[key] for key in fields if key in receipt})


def _journal(root, revision):
    if not HEX.fullmatch(revision):
        raise ValueError("Invalid review version")
    path = Path(root).resolve() / "audit-observations" / revision[:2] / revision
    if path.resolve() != path:
        raise ValueError("Untrusted audit observations path")
    return path


def _put(path, item):
    # Independent writers may race. A canonical id and exclusive link make a
    # second observation with the same semantics a no-op.
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw = json.dumps(item, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError("Audit observation identity mismatch")
        return
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(raw)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != raw:
                raise ValueError("Concurrent audit observation differs")
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def bind(root, sid, project):
    """Only an administrator's native handoff may provide a legacy bridge link."""
    if not re.fullmatch(r"[a-f0-9-]{36}", sid):
        return
    parent = participant(sid)
    base = Path(root).resolve() / "audit-observations" / "participants"
    if base.resolve() != base:
        raise ValueError("Untrusted audit participant path")
    _put(base / (parent + ".json"), {"parent": parent, "project": project_key(project)})


def associated(root, parent, project):
    if not HEX.fullmatch(parent or ""):
        return False
    path = Path(root).resolve() / "audit-observations" / "participants" / (parent + ".json")
    if not path.exists():
        return False
    if path.resolve() != path or not path.is_file():
        raise ValueError("Invalid audit participant record")
    return loads(path.read_bytes()) == {"parent": parent, "project": project_key(project)}


def observation(receipt, ref, *, raw_fallback=False):
    if not VALID_REF.fullmatch(ref) or receipt.get("status") not in DONE:
        return None
    field = next(key for _, key, prefix in SOURCES if ref.startswith(prefix))
    if receipt.get(field) != ref:
        return None
    if field != "dispatch_id" and receipt.get("specialist_id") != "red-team-skeptic":
        return None
    fields = header(receipt, include_probes=True)
    if not fields:
        return None
    from .evidence import check_independence, receipt_verdict

    if not raw_fallback and "cross_model_verified" not in receipt:
        # Historical bridge lineage is verified on read. Never make the hot
        # path traverse the model transcript.
        return None
    try:
        check_independence(receipt)
    except ValueError:
        return None
    target, scope, revision = fields
    cwd = receipt.get("cwd")
    if cwd and (not isinstance(cwd, str) or not Path(cwd).is_absolute()):
        return None
    link = receipt.get("codex_dispatch_id")
    return dict(
        schema=VERSION,
        ref=ref,
        target=target,
        scope=scope,
        revision=revision,
        parent=participant(receipt.get("parent_sid") or receipt.get("agy_session_id")),
        cwd=project_key(cwd) if cwd else "",
        directories=[project_key(x) for x in Path(cwd).resolve().parents][:24] if cwd else [],
        linked=link if isinstance(link, str) and VALID_REF.fullmatch(link) else "",
        vote=receipt_verdict(receipt),
        created_at=epoch(receipt.get("created_at")),
        finished_at=epoch(receipt.get("finished_at")),
        evidence=semantic_digest(receipt),
    )


@contextmanager
def directory_lock(path, *, writer):
    """Directory identities survive atomic replacement. Never inherit the lock at exec."""
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError("Indirect audit directory")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if writer else fcntl.LOCK_SH)
        if not os.path.samestat(os.fstat(fd), path.stat(follow_symlinks=False)):
            raise ValueError("Audit directory replaced while locking")
        yield
    finally:
        os.close(fd)


def _hold_version(stack, root, revision, *, writer):
    path = _journal(root, revision)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    stack.enter_context(directory_lock(path, writer=writer))


@contextmanager
def release_guard(project, revision):
    """Used only for an actual launch, never for a preview, check or dry run."""
    with ExitStack() as stack:
        stack.enter_context(directory_lock(Path(project) / ".atlas-autopilot", writer=False))
        for root in sorted(set(receipt_roots())):
            _hold_version(stack, root, revision, writer=False)
        yield


def _record(root, receipt, ref):
    item = observation(receipt, ref)
    if item:
        _put(_journal(root, item["revision"]) / (fingerprint(item) + ".json"), item)


def record(root, receipt, ref):
    fields = header(receipt, include_probes=True) if receipt.get("status") in DONE else None
    if fields:
        with ExitStack() as stack:
            _hold_version(stack, root, fields[2], writer=True)
            _record(root, receipt, ref)


def persist_with_observation(root, receipt, ref, save, logger):
    """Commit the native receipt and the independent veto under one launch barrier.

    Never discard a native receipt if the auxiliary journal is damaged. The
    verifier also checks native records and treats corrupt journals as failures.
    The original storage exception, if any, must reach its caller unchanged.
    """
    fields = header(receipt, include_probes=True) if receipt.get("status") in DONE else None
    if not fields:
        save()
        return
    with ExitStack() as stack:
        try:
            _hold_version(stack, root, fields[2], writer=True)
        except (OSError, ValueError):
            logger.warning("Review barrier unavailable for %s. Saving native receipt.", ref)
        save()
        try:
            _record(root, receipt, ref)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
            logger.warning("Audit observation incomplete for %s. Native receipt retained.", ref)


def entries(root, revision):
    source = _journal(root, revision)
    if not source.exists():
        return
    for path in source.iterdir():
        if path.suffix != ".json":
            continue
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
            raise ValueError("Invalid review observation")
        item = loads(path.read_bytes())
        if (
            item.get("schema") != VERSION
            or item.get("revision") != revision
            or not VALID_REF.fullmatch(item.get("ref", ""))
            or fingerprint(item) != path.stem
        ):
            raise ValueError("Review observation mismatch")
        yield item


def receipt_roots():
    """Only the platform distribution can infer trusted inboxes from its own location."""
    module = Path(__file__).resolve()
    platform = module.parents[2] if module.parents[1].name == "tools" else None
    configured = os.environ.get("ATLAS_PLATFORM_ROOT")
    if configured and platform is None:
        platform = Path(configured)
    roots = []
    for key, sub in (("ATLAS_AGENTS_DIR", "atlas-agents"), ("CODEX_BRIDGE_DIR", "codex-bridge")):
        explicit = os.environ.get(key)
        if explicit:
            path = Path(explicit)
        elif platform is not None:
            path = platform / ".runtime/webapp" / sub
        else:
            raise ValueError(
                "standalone verification needs a trusted ATLAS_PLATFORM_ROOT or both inboxes"
            )
        if not path.is_absolute():
            raise ValueError("require absolute paths for review inboxes")
        roots.append(path.resolve())
    return tuple(roots)


def active_receipt(raw_path):
    """Formal passes must be located in the same inbox scanned for counterevidence."""
    path = Path(raw_path).absolute()
    agents, bridge = receipt_roots()
    if (
        path.suffix != ".json"
        or not VALID_REF.fullmatch(path.stem)
        or not any(
            path.stem.startswith(prefix)
            and path.parent == (bridge if field == "dispatch_id" else agents) / folder
            for folder, field, prefix in SOURCES
        )
        or path.resolve() != path
        or not path.is_file()
        or path.stat().st_nlink != 1
    ):
        raise ValueError("Receipt is not a native review record")
    return path


def receipt_bytes(path):
    """Read only a bounded regular file. Never follow a replacement symlink or FIFO."""
    path = active_receipt(path)
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        limit = 32 * 1024 * 1024
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > limit
            or not os.path.samestat(info, path.stat(follow_symlinks=False))
        ):
            raise ValueError("Invalid native review file")
        raw = stream.read(info.st_size + 1)
        after = os.fstat(fd)
        if len(raw) != info.st_size or info.st_ctime_ns != after.st_ctime_ns:
            raise ValueError("Receipt changed while reading")
        return raw


def validate_source(path, receipt):
    for _, field, prefix in SOURCES:
        if path.stem.startswith(prefix) and receipt.get(field) == path.stem:
            return
    raise ValueError("Receipt transport identity mismatch")


def outstanding(project, target, scope, revision, registered):
    """Merge transport and journal by actual work ID. A newer registered review
    must start strictly after an outstanding review finished to supersede it.
    """
    agents, bridge = receipt_roots()
    parent = participant(registered.get("parent_sid") or registered.get("agy_session_id"))
    start = epoch(registered.get("created_at"))
    project_id = project_key(project)
    blocked = {}
    linked = set()

    def accept(item):
        if not item or item["target"] != target or item["scope"] != scope or item["vote"] == "pass":
            return
        if item["cwd"]:
            if item["cwd"] != project_id and project_id not in item.get("directories", []):
                return
        elif not (
            (parent and item["parent"] == parent) or associated(agents, item["parent"], project)
        ):
            return
        end = item["finished_at"]
        if start and end and end < start and (not item["created_at"] or item["created_at"] <= end):
            return
        if item.get("linked"):
            linked.add(item["linked"])
        ref = item["ref"]
        previous = blocked.get(ref)
        if not previous or (item["vote"] == "fail", end or 0) > (
            previous["verdict"] == "fail",
            previous["finished_at"] or 0,
        ):
            blocked[ref] = dict(ref=ref, verdict=item["vote"], finished_at=end)

    for root in {agents, bridge}:
        for item in entries(root, revision):
            accept(item)
    # Include pre-upgrade reviews. No stale cache can convert a negative into a positive.
    for folder, field, prefix in SOURCES:
        source = (bridge if field == "dispatch_id" else agents) / folder
        if not source.exists():
            continue
        if source.is_symlink() or not source.is_dir():
            raise ValueError("Invalid audit inbox")
        for path in source.iterdir():
            if (
                not path.name.startswith(prefix)
                or not VALID_REF.fullmatch(path.stem)
                or path.suffix != ".json"
            ):
                continue
            try:
                raw = receipt_bytes(path)
            except FileNotFoundError:
                continue
            if revision.encode() not in raw:
                continue
            item = observation(loads(raw), path.stem, raw_fallback=True)
            if item and item["revision"] == revision:
                accept(item)
    return sorted(
        (entry for ref, entry in blocked.items() if ref not in linked),
        key=lambda v: (v["finished_at"] or 0, v["ref"]),
    )
