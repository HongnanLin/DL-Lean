"""Aggregate complete diagnostic records. This module cannot grant resources."""
from .plugin_api import PolicyHook
from .integrity import require


def evaluate(checks, *, registry=None, policies=(), context=None):
    records = dict(checks)
    require(records, "no checks")
    for name in policies:
        require(name not in records and registry is not None, "ambiguous policy")
        records[name] = registry.get(name, PolicyHook).check(context)
    failures, warnings = [], []
    for name, record in records.items():
        if not isinstance(record, dict) or record.get("status") not in ("pass", "warn", "fail"):
            failures.append(name + ": no verifiable result")
            continue
        why = record.get("detail") or "; ".join(map(str, record.get("failures") or []))
        if record["status"] == "fail" or record.get("failures"):
            failures.append(f"{name}: {why or 'unresolved check'}")
        elif record["status"] == "warn":
            warnings.append(f"{name}: {why or str(record.get('finding_count', 0))+' warnings'}")
    return failures, warnings
