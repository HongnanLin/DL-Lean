"""Independent weighted exact-match scorer. Only emits aggregates, never raw labels."""

from .evidence import require, typed, digest
import json
import math
from pathlib import Path
import secrets


from .single import read


def output_agreement(a, b, counts, *, exact):
    """A net gain of zero can conceal equal numbers of wins and losses."""
    n = len(a)
    complete = all(isinstance(row.get("raw"), str) for rows in (a, b) for row in rows.values())
    raw_equal = sum(a[i]["raw"] == b[i]["raw"] for i in a) if complete else None
    binary = exact or all(row["value"] in (0, 1) for rows in (a, b) for row in rows.values())
    changed = counts["win"] + counts["loss"]
    return dict(
        n=n,
        score_changes=changed,
        decision_flips=changed if binary else None,
        prediction_changes=sum(a[i]["prediction"] != b[i]["prediction"] for i in a)
        if exact
        else None,
        raw_text_identical_count=raw_equal,
        raw_text_identical_rate=raw_equal / n if complete else None,
        exact_text_zero_diff=(raw_equal == n and changed == 0) if complete else None,
    )


def score(plan, ours, rival):
    data, a, b = [read(path) for path in (plan, ours, rival)]
    require(data.keys() == a.keys() == b.keys(), "missing or unexpected predictions")
    scores = [[], []]
    counts = dict(win=0, loss=0, tie=0, invalid=0)
    weights = []
    invalid = 0
    for k, row in data.items():
        w = row.get("weight", 1)
        require(typed(w) and w > 0, "invalid sample weight")
        require(not any("weight" in v[k] for v in (a, b)), "prediction cannot supply weights")
        aliases = row.get("aliases", [row.get("label")])
        require(
            isinstance(aliases, list)
            and aliases
            and all(isinstance(x, str) and x.strip() for x in aliases),
            "empty reference",
        )
        hits = []
        bad = False
        for i, side in enumerate((a, b)):
            pred = side[k]["prediction"]
            require(pred is None or isinstance(pred, str), "prediction must be string or null")
            bad |= not (pred or "").strip()
            hits.append(pred in aliases)
            scores[i].append(w * hits[-1])
        weights.append(w)
        counts["win" if hits[0] > hits[1] else "loss" if hits[0] < hits[1] else "tie"] += 1
        invalid += int(bad)
    counts["invalid"] = invalid
    sums = list(map(math.fsum, scores))
    total = math.fsum(weights)
    require(
        math.isfinite(total)
        and total > 0
        and counts["win"] + counts["loss"] + counts["tie"] == len(data),
        "denominator mismatch",
    )
    return dict(
        check="paired_exact",
        status="pass",
        n=len(data),
        denominator=total,
        ours=sums[0] / total,
        rival=sums[1] / total,
        delta=(sums[0] - sums[1]) / total,
        counts=counts,
        zero_degradation_audit=output_agreement(a, b, counts, exact=True),
        sha256=[digest(f) for f in (plan, ours, rival)],
        scorer_sha256=digest(Path(__file__)),
    )


def reserve(source, destination, count):
    """One fresh blind reserve. Hand only dev.jsonl to the implementer."""
    records = list(read(source).values())
    require(0 < count < len(records), "holdout must leave a development set")
    secrets.SystemRandom().shuffle(records)
    destination.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name, rows in [("reserve", records[:count]), ("dev", records[count:])]:
        with (destination / (name + ".jsonl")).open("x") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dict(
        status="pass",
        n=len(records),
        reserved=count,
        source_sha256=digest(source),
        holdout_sha256=digest(destination / "reserve.jsonl"),
        isolation="requires independent custodian",
    )


def mean(plan, ours, rival):
    """Weighted mean of already scored per-example values. Never implies metric validity."""
    data, a, b = [read(p) for p in (plan, ours, rival)]
    require(data.keys() == a.keys() == b.keys(), "missing or unexpected samples")
    scores, weights = [[], []], []
    counts = dict(win=0, loss=0, tie=0)
    for k, row in data.items():
        w = row.get("weight", 1)
        require(typed(w) and w > 0, "invalid sample weight")
        x, y = a[k]["value"], b[k]["value"]
        require(typed(x) and typed(y) and all("weight" not in r[k] for r in (a, b)), "bad sample")
        scores[0].append(w * x)
        scores[1].append(w * y)
        weights.append(w)
        counts["win" if x > y else "loss" if x < y else "tie"] += 1
    sums = list(map(math.fsum, scores))
    total = math.fsum(weights)
    require(all(typed(x) for x in sums + [total, sums[0] - sums[1]]), "nonfinite sum or delta")
    return dict(
        check="paired_mean",
        status="pass",
        n=len(data),
        denominator=total,
        ours=sums[0] / total,
        rival=sums[1] / total,
        delta=(sums[0] - sums[1]) / total,
        counts=counts,
        zero_degradation_audit=output_agreement(a, b, counts, exact=False),
        sha256=[digest(p) for p in (plan, ours, rival)],
        scorer_sha256=digest(Path(__file__)),
    )
