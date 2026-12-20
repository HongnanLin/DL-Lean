"""Combine mandatory inputs and task-specific requirements without allowing subtraction."""
from .plugin_api import TaskPlugin
from .integrity import require


def derive(registry, tasks, *, fixed=()):
    required = set(fixed)
    for name in tasks:
        required.update(registry.get(name, TaskPlugin).required)
    require(required and all(isinstance(key, str) and key.strip() for key in required),
            "no defined requirements")
    return frozenset(required)


def unique_evidence(records, check, condition):
    matches = [(label, paths, result) for label, kind, paths, result in records
               if kind == check and condition(paths, result)]
    require(len(matches) == 1, f"expected one matching {check} certificate, got {len(matches)}")
    return matches[0]
