"""Replay one actual method, independent of any literature comparator."""

from __future__ import annotations

from pathlib import Path
from .documents import loads
import math

from .evidence import digest, require, typed


def read(path):
    rows = {}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = loads(line)
            idx = row["id"]
            require(
                type(idx) in (str, int)
                and str(idx).strip()
                and str(idx) == str(idx).strip()
                and str(idx) not in seen,
                "missing/duplicate item",
            )
            seen.add(str(idx))
            rows[idx] = row
    require(rows, "empty input")
    return rows


def score(plan, observed, *, exact):
    """Weights and reference answers come only from the panel, never from predictions."""
    data, items = read(plan), read(observed)
    require(data.keys() == items.keys(), "missing/unexpected observations")
    weights = []
    scores = []
    invalid = 0
    for idx, ref in data.items():
        w = ref.get("weight", 1)
        row = items[idx]
        require(typed(w) and w > 0 and "weight" not in row, "invalid or output-defined weight")
        if exact:
            labels = ref.get("aliases", [ref.get("label")])
            require(
                isinstance(labels, list)
                and labels
                and all(isinstance(x, str) and x.strip() for x in labels),
                "missing reference labels",
            )
            pred = row["prediction"]
            require(pred is None or isinstance(pred, str), "expected string or null")
            invalid += int(not (pred or "").strip())
            value = int(pred in labels)
        else:
            value = row["value"]
            require(typed(value), "missing or nonfinite per-item value")
        weights.append(w)
        scores.append(value * w)
    total = math.fsum(weights)
    estimate = math.fsum(scores) / total
    require(
        total > 0 and math.isfinite(total) and math.isfinite(estimate), "bad denominator or score"
    )
    out = dict(
        check="single_exact" if exact else "single_mean",
        status="pass",
        n=len(data),
        denominator=total,
        ours=estimate,
        sha256=[digest(plan), digest(observed)],
        scorer_sha256=digest(Path(__file__)),
        scope="own_samples_only",
    )
    if exact:
        out.update(invalid=invalid)
    return out
