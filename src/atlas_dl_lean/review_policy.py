"""Interpret the registration journal consistently across CLI, launcher, handoff and web.

A positive row is only a claim. Consumers still have to open the real receipt,
resolve subsequent conflicts, and verify a fresh snapshot of the reviewed files.
"""

import json

SCOPES = ("probe_only", "scale", "submission")
VETOES = {"reject", "rejected", "fail", "failed", "block", "blocked", "veto"}


def verdict_of(row):
    return str(row.get("verdict") or row.get("status") or "").strip().lower()


def veto(row):
    return verdict_of(row) in VETOES or bool(row.get("blockers"))


def rows(data, target=None):
    history = data.get("history", [])
    audits = data.get("audits", {})
    if not isinstance(history, list) or not isinstance(audits, dict):
        raise ValueError("invalid audit history or snapshot")
    entries = [(None, rec) for rec in history]
    if data.get("verdict") or data.get("status") or data.get("blockers"):
        entries.append((None, data))
    # The materialized snapshot must not replay an old pass after a later denial.
    seen = {json.dumps(row, sort_keys=True, allow_nan=False) for row in history}
    for key, row in audits.items():
        if not (
            isinstance(row, dict)
            and row.get("target_id") == key
            and json.dumps(row, sort_keys=True, allow_nan=False) in seen
        ):
            entries.append((key, row))
    for key, rec in entries:
        if not isinstance(rec, dict):
            raise ValueError("invalid audit entry")
        tid = rec.get("target_id") or rec.get("phase") or key
        if key is not None and key != tid and (target is None or target in (key, tid)):
            raise ValueError("audit key conflicts with target_id")
        if target is None or tid in (None, target):
            yield tid, rec, verdict_of(rec), rec.get("scope")


def denials(data, target, scope):
    """Earlier scoped objections plus legacy objections whose scope is unknown."""
    return [
        r
        for _, r, _, purpose in rows(data, target)
        if veto(r) and (purpose == scope or purpose not in SCOPES)
    ]


def other_challenges(data):
    """Keep legacy scope distinct. Only a scoped pass can resolve that particular use."""
    selected = {}
    for target, row, _, scope in rows(data):
        key = (target, "probe_only")
        unknown = (target, "unspecified")
        if veto(row) and scope not in SCOPES:
            selected[unknown] = row
        elif scope == "probe_only" and (veto(row) or key in selected or unknown in selected):
            selected[key] = row
    return selected


def decision(data, target, scope, required, fast, *, resolutions=None):
    """A conditional grant cannot clear a veto. Callers must check the originals."""
    vetoes = set()
    challenges = {}
    grant = None
    for tid, rec, verdict, purpose in rows(data, target):
        if veto(rec):
            kind = purpose if purpose in SCOPES else None
            vetoes.add(kind)
            challenges.setdefault(kind, []).append(rec)
            continue
        if tid != target:
            continue
        verified = rec.get("auditor_verified") is True
        if verified and verdict == "pass" and purpose in SCOPES:
            if resolutions is not None:
                earlier = challenges.get(purpose, []) + (
                    challenges.get(None, []) if purpose == scope else []
                )
                if earlier:
                    resolutions[purpose] = (rec, earlier)
            vetoes.discard(purpose)
            if purpose == scope:
                vetoes.discard(None)
        if purpose == scope:
            grant = verdict if verified else "unverified"
        elif verdict == "conditional_pass" and (purpose not in SCOPES or fast) and grant is None:
            grant = "invalid_scope"
    if scope in vetoes or None in vetoes or (scope == "probe_only" and vetoes):
        return "fail", f"局外人赏金红队一票否决未解除（{target}/{scope}）"
    if grant == "pass" or (fast and scope == "probe_only" and grant == "conditional_pass"):
        return grant, None
    if required or grant is not None:
        return grant, f"SKEPTIC_AUDIT.json 缺少 {target}/{scope} 已验证授权（{grant or 'missing'}）"
    return "none", None
