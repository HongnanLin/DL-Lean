"""Detect files changing during the interval between checking data and issuing a verdict.

The durable bindings are content digests. These short-lived filesystem observations
also cover sources scanned outside certificates and new directory entries. They
are per evaluation, including when several requests share a worker process.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
from pathlib import Path


_READS = ContextVar("atlas_dl_lean_reads", default=None)


def isolated(fn):
    @wraps(fn)
    def evaluate(*args, **kwargs):
        token = _READS.set({})
        try:
            return fn(*args, **kwargs)
        finally:
            _READS.reset(token)

    return evaluate


def _identity(st):
    return st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_nlink, st.st_mtime_ns, st.st_ctime_ns


def watch(path: Path, st=None):
    reads = _READS.get()
    if reads is not None and path not in reads:
        reads[path] = _identity(st if st is not None else path.lstat())


def stable():
    reads = _READS.get()
    return not reads or all(_identity(path.lstat()) == expected for path, expected in reads.items())
