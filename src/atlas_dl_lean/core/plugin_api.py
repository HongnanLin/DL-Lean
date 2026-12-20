"""Application-owned registries. Documents may select names, never executable imports."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Callable

from .integrity import require


@dataclass(frozen=True)
class ScorerPlugin:
    name: str
    inputs: int | None
    run: Callable
    layer: str = "L2"


@dataclass(frozen=True)
class TaskPlugin:
    name: str
    required: tuple[str, ...]


@dataclass(frozen=True)
class PolicyHook:
    name: str
    check: Callable


class Registry:
    """Isolate local extensions from formal built-ins. Lock before exposing them."""

    def __init__(self):
        self._entries = {}
        self._sealed = False

    def register(self, item):
        require(not self._sealed, "registry locked")
        require(type(item) in (TaskPlugin, PolicyHook, ScorerPlugin), "unsupported plugin")
        require(isinstance(item.name, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", item.name)
                and item.name not in self._entries, "invalid or duplicate plugin name")
        if isinstance(item, ScorerPlugin):
            require(item.layer in ("L0", "L1", "L2", "L3", "L4") and callable(item.run)
                    and (item.inputs is None or type(item.inputs) is int and item.inputs > 0),
                    "invalid scorer")
        elif isinstance(item, TaskPlugin):
            require(type(item.required) is tuple and item.required and
                    all(isinstance(k, str) and k.strip() for k in item.required)
                    and len(set(item.required)) == len(item.required), "invalid obligations")
        else:
            require(callable(item.check), "invalid policy")
        self._entries[item.name] = item
        return self

    def seal(self):
        self._entries = MappingProxyType(dict(self._entries))
        self._sealed = True
        return self

    def get(self, name, expected):
        plugin = self._entries.get(name)
        require(isinstance(plugin, expected), "unregistered check, keep as diagnostic only")
        return plugin

    def catalog(self):
        return {k:(v.layer, v.inputs) for k,v in self._entries.items() if isinstance(v, ScorerPlugin)}

    def score(self, name, paths):
        scorer = self.get(name, ScorerPlugin)
        paths = tuple(map(Path, paths))
        require(paths and (scorer.inputs is None or len(paths) == scorer.inputs)
                and all(p.is_file() and not p.is_symlink() for p in paths), "invalid input files")
        def identities():
            return [(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns) for s in (p.stat() for p in paths)]
        before = identities()
        require(len({s[:2] for s in before}) == len(paths), "wrong number of distinct inputs")
        result = scorer.run(*paths)
        require(identities() == before, "inputs changed during scoring")
        require(isinstance(result, dict) and result.get("status") in ("pass", "warn", "fail"),
                "invalid scorer verdict")
        json.dumps(result, allow_nan=False)
        return result
