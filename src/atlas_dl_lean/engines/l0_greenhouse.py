"""Development-only results cannot be promoted by editing a display field."""
from __future__ import annotations

from ..core.integrity import require

DEV = "synthetic_or_dev"
OFFICIAL = "official_hard"
MARK = "[DEV_ONLY]"


def guard(arena_class, *, rounds, use="explore"):
    """rounds counts the proposed round, including failed earlier runs since official registration."""
    require(arena_class in (DEV, OFFICIAL) and type(rounds) is int and rounds >= 0, "invalid arena classification")
    require(use in ("explore", "scale", "primary", "submission", "probe_only"), "unknown evidence use")
    dev = arena_class == DEV
    reasons = []
    if dev and use in ("primary", "submission"):
        reasons.append("development results cannot support a primary claim")
    if dev and rounds >= 3:
        reasons.append("register an independent official panel before round three")
    warning = dev and rounds == 2
    return dict(status="fail" if reasons else "warn" if warning else "pass", arena_class=arena_class,
                watermark=MARK if dev else "", rounds=rounds, use=use, failures=reasons,
                detail=" | ".join(reasons) or ("switch to a fixed official panel now" if warning else "classified"))


def validate_arm(panel, arm, *, primary=False):
    kind = panel["arena_class"]
    state = guard(kind, rounds=0, use="primary" if primary else "explore")
    require(state["status"] != "fail", state["detail"])
    require(arm.get("arena_class") == kind and arm.get("watermark") == state["watermark"],
            "arena class or watermark missing, changed or incompatible")
    if kind == DEV:
        require(arm.get("track") == "dev", "cannot promote a development arm")
    return state


def rounds(vault):
    """Derive the streak from separate access records, preserving order even within one second."""
    records = vault.get("arena_events", [])
    require(isinstance(records, list), "ambiguous arena history")
    active = set()
    count = 0
    for name in records:
        entry = vault["splits"][name]
        kind = entry["arena_class"]
        require(name not in active and kind in (OFFICIAL, DEV)
                and (kind == OFFICIAL or entry["access_count"] > 0), "invalid arena event")
        active.add(name)
        count = 0 if kind == OFFICIAL else count + 1
    expected = {k for k,r in vault["splits"].items() if "arena_class" in r and
                (r["arena_class"] == OFFICIAL or r["access_count"] > 0)}
    require(active == expected, "incomplete arena event log")
    return count
