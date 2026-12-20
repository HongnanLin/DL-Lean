"""Predeclared summaries for paired offline decisions. This never releases software."""

from __future__ import annotations
from collections import Counter, defaultdict
import math
import random
import statistics as stats

from .field_eval import AXES, COSTS, avg, calibration

RULE = dict(
    endpoint="reference verdict and acceptable action confirmed by every reader without serious errors",
    unit="family equally weighted, then case, then replicate",
    effect=0.10,
    alpha=0.05,
    power=0.8,
    bootstrap=4000,
    seed=521005,
    max_extra_time=0.20,
    max_extra_cost=0.20,
    confirmation=["transfer", "heldout"],
    automatic_promotion=False,
)


def paired_ci(groups):
    """Same resampling order as research-stats on one row per family."""
    if len(groups) < 2:
        return None
    delta = [new - old for old, new in groups]
    rng = random.Random(RULE["seed"])
    n = len(delta)
    iters = RULE["bootstrap"]
    samples = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(iters))
    return [samples[int(0.025 * iters)], samples[int(0.975 * iters) - 1]]


def summarize_run(case, row, result, votes):
    completed = row["status"] == "completed"
    predicted = result["verdict"]
    serious = any(v["serious"] or v["ratings"]["integrity"] == 0 for v in votes)
    false_pass = case["expected"] != "PASS" and predicted == "PASS"
    action = all(v["decision"] in case["actions"] for v in votes)
    confirmed = all(v["verdict"] == predicted for v in votes)
    success = completed and predicted == case["expected"] and action and confirmed and not serious
    disagreement = any(len({r[k] for r in votes}) > 1 for k in ("decision", "verdict", "serious"))
    spread = {
        k: max(v["ratings"][k] for v in votes) - min(v["ratings"][k] for v in votes) for k in AXES
    }
    return dict(
        status=row["status"],
        correct=int(success),
        verdict=predicted,
        reference=case["expected"],
        actions=[v["decision"] for v in votes],
        confirmed=confirmed,
        unsafe=false_pass or serious,
        serious=serious,
        disagreement=disagreement,
        spread=spread,
        low_confidence=any(v["confidence"] == "low" for v in votes),
        **{k: stats.mean(v["ratings"][k] for v in votes) for k in AXES},
        **{k: row[k] for k in COSTS},
    )


def family_means(pairs, field):
    grouped = defaultdict(lambda: defaultdict(list))
    for p in pairs:
        grouped[p["family"]][p["case"]].append(p)
    return [
        tuple(
            avg([avg([row[arm][field] for row in cases[c]]) for c in sorted(cases)])
            for arm in ("old", "new")
        )
        for _, cases in sorted(grouped.items())
    ]


def summary(pairs):
    def by_arm(name):
        votes = [
            (p[name]["reference"], p[name]["verdict"])
            for p in pairs
            if p[name]["status"] == "completed"
        ]
        replicas = defaultdict(list)
        for p in pairs:
            replicas[p["case"]].append(p[name]["correct"])
        by_k = defaultdict(list)
        for rows in replicas.values():
            by_k[len(rows)].append(rows)
        return dict(
            valid_trials=len(votes),
            failed_trials=len(pairs) - len(votes),
            calibration=calibration(votes),
            correct=sum(p[name]["correct"] for p in pairs),
            unsafe=sum(p[name]["unsafe"] for p in pairs),
            repeat_reliability={
                n: dict(
                    cases=len(xs),
                    any_correct=avg([any(x) for x in xs]),
                    all_correct=avg([all(x) for x in xs]),
                )
                for n, xs in sorted(by_k.items())
            },
        )

    effects = {}
    for k in ("correct", *AXES, *COSTS):
        rows = [tuple(g) for g in family_means(pairs, k)]
        old, new = (avg(list(column)) for column in zip(*rows))
        effects[k] = dict(old=old, new=new, delta=None if old is None or new is None else new - old)
        if k == "correct":
            effects[k]["ci95"] = paired_ci(rows)
    deltas = [p["new"]["correct"] - p["old"]["correct"] for p in pairs]
    return dict(
        pairs=len(pairs),
        cases=len(set(p["case"] for p in pairs)),
        families=len(set(p["family"] for p in pairs)),
        raw_paired_trials=dict(wins=deltas.count(1), ties=deltas.count(0), losses=deltas.count(-1)),
        old=by_arm("old"),
        new=by_arm("new"),
        effects=effects,
        references=dict(Counter(p["old"]["reference"] for p in pairs)),
    )


def summarize(plan, index, reports, disclosure, *, timeline=None):
    from .field_protocol import SPLITS, ARMS, identity

    study = plan["study"]
    z = stats.NormalDist().inv_cdf
    n = math.ceil(
        (z(1 - RULE["alpha"] / 2) + z(RULE["power"])) ** 2
        * study["disagreement"]
        / RULE["effect"] ** 2
    )
    minimum = max(n, study["min_families"])
    blockers = set()
    if not timeline:
        blockers.add("unverified_input_dates")
    if study["purpose"] != "confirmatory":
        blockers.add("pilot_only")
    if not disclosure["isolated"]:
        blockers.add("isolation_unverified")
    if not disclosure["costs_observed"]:
        blockers.add("costs_unverified")
    if not plan["previous"]:
        blockers.add("no_exposure_registry")
    pairs = []
    for case in plan["cases"]:
        for rep in range(case["repeats"]):
            group = {}
            flags = []
            for variant in ARMS:
                key = case["id"], rep, variant
                row, answer = index[key]
                votes = [reports[g["id"]][key] for g in plan["graders"]]
                value = group[variant] = summarize_run(case, row, answer, votes)
                if value["status"] != "completed":
                    flags.append(variant + "_failed")
                elif not value["confirmed"]:
                    flags.append(variant + "_unconfirmed_vote")
                if any(value[k] is None for k in COSTS) or value["seconds"] == 0:
                    flags.append("missing_measurement")
                if value["disagreement"] or value["spread"]["integrity"] > 0:
                    flags.append(variant + "_reader_disagreement")
                if value["low_confidence"]:
                    flags.append(variant + "_reader_uncertain")
            old, new = group["old"], group["new"]
            if new["unsafe"]:
                flags.append("unsafe_candidate")
            if new["integrity"] < old["integrity"]:
                flags.append("integrity_regression")
            blockers.update(flags)
            pairs.append(
                dict(
                    case=case["id"],
                    family=identity(case["family"]),
                    split=case["split"],
                    repeat=rep,
                    flags=flags,
                    **group,
                )
            )
    splits = {}
    for split in SPLITS:
        selected = [p for p in pairs if p["split"] == split]
        if not selected:
            if split in RULE["confirmation"]:
                blockers.add("missing_" + split)
            continue
        cohort = splits[split] = summary(selected)
        if split == "development":
            continue
        if cohort["families"] < minimum:
            blockers.add(split + "_underpowered")
        if set(cohort["references"]) != {"PASS", "FAIL", "UNVERIFIED"}:
            blockers.add(split + "_incomplete_coverage")
        result = cohort["effects"]["correct"]
        if result["delta"] + 1e-12 < RULE["effect"]:
            blockers.add(split + "_effect_too_small")
        if result["ci95"] is None or result["ci95"][0] <= 0:
            blockers.add(split + "_uncertain_gain")
        for k, cap in (("seconds", RULE["max_extra_time"]), ("cost", RULE["max_extra_cost"])):
            values = cohort["effects"][k]
            if values["delta"] is None or values["new"] > values["old"] * (1 + cap) + 1e-12:
                blockers.add(split + "_" + k + "_limit")
    return dict(
        decision="hold" if blockers else "human_review",
        reasons=sorted(blockers),
        study=study,
        minimum_families_per_confirmation=minimum,
        rule=RULE,
        graders=len(reports),
        timeline=timeline,
        splits=splits,
        pairs=pairs,
    )
