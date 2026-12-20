"""Check a development ceiling and prompt robustness from actual per-item runs.

A certificate verifies the files, counts and arithmetic. The asserted duration,
whether a template was truly unseen and the original off-box execution need
separate records and independent review.
"""

from __future__ import annotations

from .. import comparison_protocol as protocol
from .. import evidence as ev
from ..documents import loads
from ..single import read

require = ev.require
FIXED = {"none", "fixed-input", "无", "无提示模板"}
# @1 names remain the explicit frozen legacy contract for byte-exact replays.
SPECS = {"ceiling_probe": "atlas.ceiling-probe@1", "template_shift": "atlas.template-shift@1"}


CURRENT = {k:v.replace("@1", "@2") for k,v in SPECS.items()}


def _policy(policy):
    require(type(policy) is dict and set(policy) <= {"min_headroom_pp", "min_fire_rate", "action"},
            "unknown probe policy")
    for key, top in (("min_headroom_pp", 100), ("min_fire_rate", 1)):
        if key in policy:
            require(ev.typed(policy[key]) and 0 <= policy[key] <= top, "invalid " + key)
    require(policy.get("action", "warn") in ("warn","block"), "invalid policy action")
    return dict(policy)


def _diagnostic(doc, metric, values, errors):
    if doc["schema"] in SPECS.values():
        from .legacy_arena import apply
        apply(metric, values, errors)
        return {}
    policy = _policy(doc.get("policy", {}))
    threshold = policy.get("min_" + metric)
    notes = []
    if threshold is not None:
        for label, value in values:
            if value is not None and value + 1e-10 < threshold:
                notes.append(f"{label}: {metric} below configured minimum {threshold}")
    if policy.get("action") == "block":
        errors.extend(notes)
    return dict(policy=policy, diagnostics=notes)


def template():
    return dict(mode="", probe="", native="", ceiling="", shift="", templates=[])


def paths(v, panel):
    config = v["arena"]
    mode = config["mode"]
    require(
        (set(config) - {"policy"}) == set(template()) and mode in ("fixed", "prompted", "gated"),
        "declare arena mode fixed, prompted or gated",
    )
    fixed = panel["prompt_decode"].strip().casefold() in FIXED
    require((mode == "fixed") == fixed, "prompt protocol contradicts arena mode")
    _policy(config.get("policy", {}))
    trials = config["templates"]
    require(isinstance(trials, list), "provide unseen output filenames in template order")
    out = [config[k] for k in ("probe", "native", "ceiling")]
    if fixed:
        require(config["shift"] == "" and not trials, "fixed-input protocol cannot claim prompt transfer")
    else:
        require(len(trials) >= 2, "evaluate at least two unseen templates")
        out += [config["shift"], *trials]
    return out


def identity(panel):
    v = panel["verification"]
    return dict(
        checkpoint_id=panel["backbone"],
        eval_panel_id=panel["eval_panel_id"],
        protocol_fingerprint=panel["protocol_fingerprint"],
        metric_name=panel["metric_name"],
        direction=panel["direction"],
        scorer=v["scorer"],
        mode=v["arena"]["mode"],
    )


def spec(panel, name):
    policy = _policy(panel["verification"]["arena"].get("policy", {}))
    result = dict(schema=CURRENT[name], policy=policy, **identity(panel))
    if name == "ceiling_probe":
        result.update(probe_kind="", elapsed_seconds=None)
    else:
        require(result["mode"] != "fixed", "no prompt templates for fixed-input evaluations")
        result.update(
            seen_templates=[""],
            unseen=[
                dict(name="", template="", source="") for _ in panel["verification"]["arena"]["templates"]
            ],
        )
    return result


def _score(header, panel, path):
    scorer = header["scorer"]
    if scorer in ev.TEMPORAL:
        proof = ev.recompute(scorer, [panel, path])
        value = proof["metrics"][header["metric_name"]]
    else:
        proof = ev.recompute("single_" + scorer, [panel, path])
        value = proof["ours"]
        if scorer == "mean":
            require(
                all(0 <= r["value"] <= 1 for r in read(path).values()),
                "use per-item fractions for a pp ceiling",
            )
    require(proof["status"] == "pass" and 0 <= value <= 1, "need per-item normalized scores")
    return value * 100, proof["n"]


def _header(name, config):
    doc = loads(config.read_bytes())
    require(doc["schema"] in (SPECS[name], CURRENT[name]), "unknown arena spec")
    if doc["schema"] == SPECS[name]:
        require("policy" not in doc, "explicit policy needs a current probe spec")
    common = {
        k: doc[k]
        for k in (
            "checkpoint_id",
            "eval_panel_id",
            "protocol_fingerprint",
            "metric_name",
            "direction",
            "scorer",
            "mode",
        )
    }
    require(
        all(protocol.filled(x) for x in common.values())
        and common["direction"] in ("higher", "lower")
        and common["scorer"] in ("exact", "mean", *ev.TEMPORAL)
        and common["mode"] in ("fixed", "prompted", "gated"),
        "invalid arena identity",
    )
    if common["scorer"] != "mean":
        require(common["direction"] == "higher", "unsupported score direction")
    return doc, common


def _flags(path, key):
    rows = [loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(rows and all(type(r.get(key)) is bool for r in rows), f"missing per-example boolean {key}")
    return sum(r[key] for r in rows) / len(rows)


def ceiling(config, panel, native, upper):
    doc, common = _header("ceiling_probe", config)
    seconds = doc["elapsed_seconds"]
    require(ev.typed(seconds) and 0 < seconds <= 900, "document a ceiling probe of up to 15 minutes")
    require(
        doc["probe_kind"] in ("oracle", "always_on", "strong_baseline"), "declare the ceiling mechanism"
    )
    base, n = _score(common, panel, native)
    high, other_n = _score(common, panel, upper)
    require(n == other_n, "different probe denominators")
    gap = (high - base) * (1 if common["direction"] == "higher" else -1)
    errors = []
    extra = _diagnostic(doc, "headroom_pp", [("development", gap)], errors)
    truncation = format_errors = None
    if common["mode"] != "fixed":
        truncation = _flags(native, "truncated")
        format_errors = _flags(native, "format_or_neither_error")
        if truncation > 0.30 and format_errors > 0.50:
            errors.append("format or truncation dominated")
    return ev.outcome(
        errors,
        **extra,
        check="ceiling_probe",
        identity=common,
        n=n,
        native_pp=base,
        ceiling_pp=high,
        headroom_pp=gap,
        declared_seconds=seconds,
        probe_kind=doc["probe_kind"],
        truncation_rate=truncation,
        format_or_neither_error_share=format_errors,
        high_truncation=truncation is not None and truncation > 0.20,
    )


def shift(config, panel, *predictions):
    doc, common = _header("template_shift", config)
    require(common["mode"] != "fixed", "fixed-input models have no prompt transfer")
    seen = doc["seen_templates"]
    trials = doc["unseen"]
    require(
        isinstance(seen, list) and seen and all(protocol.filled(x) for x in seen),
        "provide all previously used template texts",
    )
    require(
        isinstance(trials, list) and len(trials) == len(predictions) >= 2,
        "provide predictions for at least two unseen templates",
    )
    surfaces = {protocol.work_key(x) for x in seen}
    names = set()
    out = []
    errors = []
    for row, path in zip(trials, predictions):
        require(
            all(protocol.filled(row.get(k)) for k in ("name", "template", "source")),
            "identify the official unseen template and source",
        )
        key = protocol.work_key(row["template"])
        label = protocol.work_key(row["name"])
        require(key not in surfaces and label not in names, "repeated or previously seen template")
        surfaces.add(key)
        names.add(label)
        score, n = _score(common, panel, path)
        digest = ev.digest(path)
        fire = None
        if common["mode"] == "gated":
            fire = _flags(path, "fired")

        out.append(dict(name=row["name"], n=n, score_pp=score, fire_rate=fire, sha256=digest))
    extra = _diagnostic(doc, "fire_rate", [(r["name"],r["fire_rate"]) for r in out], errors)
    if doc["schema"] == CURRENT["template_shift"]:
        extra.update(min_fire_rate=min((r["fire_rate"] for r in out if r["fire_rate"] is not None), default=None))
    worst = (min if common["direction"] == "higher" else max)(r["score_pp"] for r in out)
    return ev.outcome(
        errors,
        **extra,
        check="template_shift",
        identity=common,
        unseen=out,
        unseen_count=len(out),
        worst_score_pp=worst,
        low_activation=any(r["fire_rate"] is not None and r["fire_rate"] < 0.80 for r in out),
    )
