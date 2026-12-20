"""Registration and access history for sealed panels."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
from typing import Any

from ..core.documents import loads
from ..core.integrity import atomic, digest as _sha256_file, local
from ..evidence import serialized


def _vault_path(project: Path) -> Path:
    d = project.resolve() / ".atlas-autopilot"
    path = d / "SEALED_TEST_VAULT.json"
    if path.resolve()!=path.absolute():
        raise ValueError("indirect sealed registry path")
    return path


def _load_vault(project: Path) -> dict[str, Any]:
    vp = _vault_path(project)
    if vp.is_file():
        doc = loads(local(project,vp).read_text(encoding="utf-8"))
        if doc.get("schema")!="atlas.sealed-test-vault@1" or not isinstance(doc.get("splits"),dict):
            raise ValueError("invalid access registry")
        return doc
    return {"schema": "atlas.sealed-test-vault@1", "splits": {}}


def _save_vault(project: Path, doc: dict[str, Any]) -> Path:
    vp = _vault_path(project)
    atomic(vp, doc)
    return vp




@serialized
def sealed_test_register(project: Path, name: str, file_path: Path) -> dict[str, Any]:
    fp = local(project, file_path.absolute() if file_path.is_file() else file_path)
    doc = _load_vault(project)
    digest = _sha256_file(fp)
    if not name.strip() or not fp.stat().st_size:
        raise ValueError("empty split or name")
    for key, old in doc["splits"].items():
        if key == name or old["path"] == str(fp) or old["sha256"] == digest:
            if (key, old["path"], old["sha256"]) != (name, str(fp), digest):
                raise ValueError("sealed name/path/hash conflict")
            return dict(sealed_test_status(project), name=name, sha256=digest, reused=True)
    from ..plugins.atlas_platform import policy
    metadata = policy.registration(project.resolve(),fp,doc,name)
    doc["splits"][name] = {
        **metadata,
        "path": str(fp),
        "sha256": _sha256_file(fp),
        "registered_at": dt.datetime.now().isoformat(timespec="seconds"),
        "access_count": 0,
        "access_log": [],
    }
    vp = _save_vault(project, doc)
    return {"status": "pass", "vault": str(vp), "name": name, "sha256": doc["splits"][name]["sha256"]}


@serialized
def sealed_test_access(project: Path, name: str, reason: str) -> dict[str, Any]:
    doc = _load_vault(project)
    if name not in doc["splits"]:
        raise KeyError(f"Sealed split '{name}' not registered in SEALED_TEST_VAULT.json")
    entry = doc["splits"][name]
    if not isinstance(reason,str) or not reason.strip():
        raise ValueError("missing evaluation reason")
    fp = local(project,entry["path"])
    actual_sha = _sha256_file(fp)
    from ..plugins.atlas_platform import policy
    gate = policy.access(project.resolve(),doc,name)
    if gate and gate["status"] == "fail":
        return dict(gate, name=name, access_count=entry["access_count"])
    entry["access_count"] = int(entry.get("access_count") or 0) + 1
    entry.setdefault("access_log", []).append({
        "at": dt.datetime.now().isoformat(timespec="seconds"),
        "reason": reason[:200],
        "sha256_intact": actual_sha == entry["sha256"],
    })
    _save_vault(project, doc)
    failures = []
    if actual_sha != entry["sha256"]:
        failures.append(f"SEALED_TEST_TAMPERED: SHA-256 mismatch for {name}")
    if entry["access_count"] > 1:
        failures.append(
            f"REPEATED_TEST_PEEK: sealed split '{name}' accessed {entry['access_count']} times (> 1); "
            f"risk of adaptive test-set overfitting"
        )
    return {
        "status": "fail" if failures else "pass",
        **({"arena":gate} if gate else {}),
        "name": name,
        "access_count": entry["access_count"],
        "sha256_intact": actual_sha == entry["sha256"],
        "failures": failures,
    }


def sealed_test_status(project: Path) -> dict[str, Any]:
    vp = _vault_path(project)
    if not vp.is_file():
        return {"check": "sealed_test", "present": False, "status": "warn", "failures": [], "splits": {}}
    doc = _load_vault(project)
    failures = []
    summary = {}
    seen = set()
    if "arena_events" in doc or any("arena_class" in r for r in doc["splits"].values()):
        from ..plugins.atlas_platform import policy
        try:
            policy._history(project.resolve(),doc)
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            failures.append("INVALID_ARENA_HISTORY")
    if not doc.get("splits"):
        failures.append("EMPTY_VAULT")
    for name, entry in (doc.get("splits") or {}).items():
        try:
            fp = local(project,entry["path"])
            intact = _sha256_file(fp) == entry.get("sha256")
        except (OSError,ValueError,KeyError,TypeError):
            intact = False
        cnt = int(entry.get("access_count") or 0)
        summary[name] = {"sha256_intact": intact, "access_count": cnt}
        if not intact:
            failures.append(f"SEALED_TEST_TAMPERED: {name}")
        log = entry.get("access_log")
        try:
            start = dt.datetime.fromisoformat(entry["registered_at"])
            valid = isinstance(log,list) and len(log)==cnt
            for item in log:
                stamp = dt.datetime.fromisoformat(item["at"])
                valid &= (start <= stamp <= dt.datetime.now(tz=stamp.tzinfo) and
                          item.get("sha256_intact") is True and isinstance(item.get("reason"),str)
                          and bool(item["reason"].strip()))
                start = stamp
        except (ValueError,TypeError,KeyError,AttributeError):
            valid = False
        if entry.get("sha256") in seen or type(entry.get("access_count")) is not int or cnt < 0 or not valid:
            failures.append(f"INVALID_VAULT_HISTORY: {name}")
        seen.add(entry.get("sha256"))
        if cnt > 1:
            failures.append(f"REPEATED_TEST_PEEK: {name} accessed {cnt} times (> 1)")
    return {
        "check": "sealed_test",
        "present": True,
        "status": "fail" if failures else "warn",
        "detail": ", ".join(failures) or "Registry only. Direct filesystem access is not observable.",
        "direct_access_verified": False,
        "splits": summary,
        "failures": failures,
    }
