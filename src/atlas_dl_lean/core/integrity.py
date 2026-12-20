"""Local evidence files, stable fingerprints and serialized writes."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from . import observations
from .documents import loads, metric_parts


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


def atomic(path, data):
    path = Path(path).absolute()
    require(path.resolve() == path, "indirect output path")
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    sync_dir(path.parent)


def sync_dir(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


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


# Classify components, not projects. A descriptive directory ending in a
# qualified unit is allowed; its child files and all restricted components
# are checked separately, including bearer and credential directories.
PRIVATE = re.compile(
    r"(?i)(?:^|[/_. -])(?:auth(?:entication|orization)?|oauth|bearer|"
    r"secrets?|credentials?|passwd|passwords?|private[-_]?key|api[-_]?key|"
    r"(?:access|refresh|id|session|bearer|api|personal|service|github|login)[_. -]?tokens?|"
    r"id_rsa|id_ed25519|[.]env)(?=$|[./_ -])|(?:^|/)tokens?(?=/)|"
    r"(?:^|[/_. -])tokens?(?=$|[._ -])"
)


def local(root, rel):
    root=Path(root).resolve()
    requested=root/rel
    file=requested.resolve()
    require(file.is_relative_to(root) and file==requested.absolute() and file!=root,
            "indirect or external evidence path")
    name=file.relative_to(root)
    require(not PRIVATE.search(name.as_posix()) and
            all(not p.startswith(".") or p==".atlas-autopilot" for p in name.parts),
            "private or hidden evidence path")
    require(file.is_file(), f"missing project evidence: {name}")
    stat = file.lstat()
    require(stat.st_nlink==1, "aliased evidence file")
    observations.watch(file, stat)
    return file


def metric(root, row):
    rel, key = row["metric_source"].split("#", 1)
    raw = local(root, rel).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row.get("artifact_sha256"), "source SHA256 mismatch")
    doc = cur = loads(raw)
    for part in metric_parts(key):
        if isinstance(cur, list):
            require(re.fullmatch(r"(?:0|[1-9][0-9]*)",part) and int(part)<len(cur),"bad metric array index")
            cur = cur[int(part)]
        else:
            require(isinstance(cur,dict) and part in cur,"missing metric field")
            cur = cur[part]
    if not key.startswith("/"):
        key = key.lstrip("$.")
    score = row.get("score", row.get("measured_score"))
    if "score" in row and "measured_score" in row:
        require(typed(row["measured_score"]) and row["measured_score"]==score,
                "score cannot override measured_score")
    require(typed(cur) and typed(score) and abs(cur - score) <= 1e-4, "raw score mismatch")
    return doc, key, cur
