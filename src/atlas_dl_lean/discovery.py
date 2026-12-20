"""Broad source/result discovery, separate from checking each declared evidence file."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat

from .evidence import PRIVATE
from .observations import watch


def _dependency_roots(here, folders):
    """Recognize local pip --target installs. An empty .dist-info name is not evidence."""
    packages = set()
    for name in folders:
        match = re.fullmatch(r"([A-Za-z0-9_.]+)-[0-9][A-Za-z0-9_.+\-]*[.]dist-info", name)
        if not match or PRIVATE.search(name):
            continue
        path = here / name
        if path.is_symlink():
            continue
        if all(
            not (path / file).is_symlink() and (path / file).is_file()
            for file in ("METADATA", "RECORD")
        ):
            packages.update((match[1].casefold(), name.casefold()))
    return packages


def walk(root, *, suffixes, skipped):
    """Never follow links. Only broad discovery skips installed packages and archives."""
    root = Path(root)

    def unreadable(_):
        skipped["unreadable_directory"] += 1

    for base, folders, names in os.walk(root, topdown=True, followlinks=False, onerror=unreadable):
        here = Path(base)
        watch(here)
        installed = _dependency_roots(here, folders)
        descend = []
        for name in sorted(folders):
            if name.startswith(".") or name in {"__pycache__", "archive", "backup", "backups"}:
                continue
            path = here / name
            if PRIVATE.search(name + "/"):
                skipped["restricted"] += 1
            elif path.is_symlink():
                skipped["linked_directory"] += 1
            elif name.casefold() in installed or name in {"site-packages", "dist-packages"}:
                skipped["dependency_directories"] += 1
            else:
                descend.append(name)
        folders[:] = descend
        for name in sorted(names):
            if name.startswith(".") or not name.endswith(suffixes):
                continue
            path = here / name
            if PRIVATE.search(name):
                skipped["restricted"] += 1
                continue
            try:
                status = path.lstat()
            except OSError:
                skipped["unreadable_file"] += 1
                continue
            if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
                skipped["linked_or_nonregular_file"] += 1
                continue
            watch(path, status)
            yield path
