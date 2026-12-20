"""Independent QVHighlights moment retrieval and highlight detection.

R@1 uses the first submitted prediction (not an oracle maximum over predictions).
For AP only, the first ten submitted windows are sorted by score within each query.
Unlike metrics on precomputed per-example values, this reads raw time intervals.
"""

from __future__ import annotations

from pathlib import Path
from itertools import groupby
import math

from ..documents import loads
from ..core.integrity import digest, require, typed

THRESHOLDS = tuple(i / 100 for i in range(50, 100, 5))
PROTOCOL = "qvhighlights-mr-full@1"
HL_PROTOCOL = "qvhighlights-hl@1"
RANGES = {"short": (0, 10), "middle": (10, 30), "long": (30, 150)}
LEVELS = {"Fair": 2, "Good": 3, "VeryGood": 4}
HL_METRICS = frozenset(f"HL-min-{name}-{k}" for name in LEVELS for k in ("mAP", "Hit1"))


def tiou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if inter > 0 else 0.0


def _read(path, predictions, *, saliency=False):
    rows = {}
    field = "pred_relevant_windows" if predictions else "relevant_windows"
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = loads(line)
            idx = row["qid"]
            require(
                type(idx) in (str, int)
                and str(idx)
                and str(idx) == str(idx).strip()
                and str(idx) not in rows,
                "missing or duplicate qid",
            )
            if saliency:
                rows[str(idx)] = row
                continue
            windows = row[field]
            require(type(windows) is list and (predictions or windows), "missing ground truth windows")
            for window in windows:
                require(
                    isinstance(window, list)
                    and len(window) == (3 if predictions else 2)
                    and all(typed(value) for value in window)
                    and 0 <= window[0] < window[1],
                    f"{idx}: invalid window or nonfinite score",
                )
            if not predictions:
                require(len({tuple(w) for w in windows}) == len(windows), "duplicate reference intervals")
                if "duration" in row:
                    require(
                        typed(row["duration"]) and all(w[1] <= row["duration"] for w in windows),
                        "reference interval outside video duration",
                    )
            rows[str(idx)] = row
    require(rows, "empty temporal panel")
    return rows


def _ap(overlaps, ngt, threshold):
    """Area of the interpolated precision envelope, with one match per truth."""
    taken, precisions = set(), []
    for rank, matches in enumerate(overlaps, 1):
        for iou, target in matches:
            if iou < threshold:
                break
            if target not in taken:
                taken.add(target)
                precisions.append(len(taken) / rank)
                break
    envelope, area = 0.0, 0.0
    for precision in reversed(precisions):
        envelope = max(envelope, precision)
        area += envelope
    return area / ngt


def _query(gt, pred):
    top = max((tiou(pred[0], x) for x in gt), default=0.0) if pred else 0.0
    ordered = sorted(pred[:10], key=lambda x: -x[2])
    overlaps = [sorted(((tiou(w, g), i) for i, g in enumerate(gt)), reverse=True) for w in ordered]
    results = {"mIoU": top}
    for t in THRESHOLDS:
        results[f"R1@{t}"] = float(top >= t)
        results[f"mAP@{t}"] = _ap(overlaps, len(gt), t)
    results["mAP"] = math.fsum(results[f"mAP@{t}"] for t in THRESHOLDS) / len(THRESHOLDS)
    return results


def _aligned(panel, predictions, *, saliency=False):
    truth = _read(panel, False, saliency=saliency)
    predicted = _read(predictions, True, saliency=saliency)
    require(truth.keys() == predicted.keys(), "missing or unexpected query IDs")
    for key, ref in truth.items():
        row = predicted[key]
        require(row["qid"] == ref["qid"] and type(row["qid"]) is type(ref["qid"]), "qid type mismatch")
        require("weight" not in row and "weight" not in ref, "unweighted query mean required")
        if "vid" in ref or "vid" in row:
            require(
                isinstance(ref.get("vid"), str) and ref["vid"].strip() and ref["vid"] == row.get("vid"),
                f"video mismatch for {key}",
            )
        yield ref, row


def _highlight_ap(positives, ranks):
    """Interpolated precision at each distinct recall change, including tied scores."""
    hits = 0
    precision = []
    for end, indices in ranks:
        extra = sum(positives[i] for i in indices)
        if extra:
            hits += extra
            precision.append(hits / end)
    if not precision:
        return 0.0
    envelope = area = 0.0
    for value in reversed(precision):
        envelope = max(envelope, value)
        area += envelope
    return area / len(precision)


def _saliency(ref, row):
    duration = ref["duration"]
    require(typed(duration) and 2 <= duration <= 150, "invalid QVHighlights duration")
    n = int(duration / 2)
    clips, votes = ref["relevant_clip_ids"], ref["saliency_scores"]
    require(
        isinstance(clips, list)
        and isinstance(votes, list)
        and len(clips) == len(votes)
        and all(type(i) is int and 0 <= i < n for i in clips)
        and len(set(clips)) == len(clips),
        "invalid or duplicate annotated clip",
    )
    ratings = [(0, 0, 0)] * n
    for i, r in zip(clips, votes):
        require(
            isinstance(r, list) and len(r) == 3 and all(type(v) is int and 0 <= v <= 4 for v in r),
            "expected three integer votes, each between 0 and 4",
        )
        ratings[i] = r
    values = row["pred_saliency_scores"]
    # The published example is one clip short on some videos. Preserve the
    # original argmax, pad only the AP input and disclose the padding count.
    require(
        isinstance(values, list) and values and len(values) in (n - 1, n) and all(typed(v) for v in values),
        "invalid or incomplete saliency vector",
    )
    best = max(range(len(values)), key=values.__getitem__)
    padded = len(values) != n
    scores = values + [0.0] * int(padded)
    order = sorted(range(n), key=scores.__getitem__, reverse=True)
    ranks = []
    end = 0
    for _, group in groupby(order, key=scores.__getitem__):
        indices = tuple(group)
        end += len(indices)
        ranks.append((end, indices))
    metrics = {}
    for name, level in LEVELS.items():
        ap = (
            math.fsum(_highlight_ap([v >= level for v in annotator], ranks) for annotator in zip(*ratings))
            / 3
        )
        metrics[f"HL-min-{name}-mAP"] = ap
        metrics[f"HL-min-{name}-Hit1"] = float(max(ratings[best]) >= level)
    return metrics, padded


def observations(panel, predictions, *, saliency=False):
    for ref, row in _aligned(panel, predictions, saliency=saliency):
        if saliency:
            values, padded = _saliency(ref, row)
            yield ref, values, padded
        else:
            windows = row["pred_relevant_windows"]
            yield ref, _query(ref["relevant_windows"], windows), not windows


def _summary(rows):
    if not rows:
        return dict(n=0, metrics=None, percent=None)
    metrics = {k: math.fsum(r[k] for r in rows) / len(rows) for k in rows[0]}
    return dict(n=len(rows), metrics=metrics, percent={k: round(100 * v, 2) for k, v in metrics.items()})


def score(panel: Path, predictions: Path, *, saliency=False):
    if saliency:
        table = list(observations(panel, predictions, saliency=True))
        result = dict(
            check="temporal_hl",
            protocol=HL_PROTOCOL,
            **_summary([r for _, r, _ in table]),
            padded_queries=sum(short for _, _, short in table),
        )
    else:
        rows = []
        groups = {name: [] for name in RANGES}
        empty = outside = 0
        for ref, row in _aligned(panel, predictions):
            truth = ref["relevant_windows"]
            windows = row["pred_relevant_windows"]
            empty += not windows
            outside += int("duration" in ref and any(w[1] > ref["duration"] for w in windows))
            full = _query(truth, windows)
            rows.append(full)
            for name, (low, high) in RANGES.items():
                subset = [w for w in truth if low < w[1] - w[0] <= high]
                if subset:
                    groups[name].append(full if subset == truth else _query(subset, windows))
        result = dict(
            check="temporal_mr",
            protocol=PROTOCOL,
            **_summary(rows),
            invalid=empty,
            queries_outside_duration=outside,
            ranges={k: _summary(v) for k, v in groups.items()},
        )
    return dict(
        **result,
        status="pass",
        denominator=result["n"],
        unit="fraction",
        sha256=[digest(panel), digest(predictions)],
        scorer_sha256=digest(Path(__file__)),
    )


PINS = {
    "qvhighlights-val-mr": (1550, "57118d5264bb53bfa98194ff714f930d84134b9a22bc4c14a22bf0f7a755283c"),
    "qvhighlights-val-hl": (1550, "67821b0c1ed96cbe1e8512caac4bad322fc061ae19ec65f7e111dd8d9e4f329e"),
}


def _video(row, *, saliency):
    require("weight" not in row, "QVHighlights uses query means")
    record = [row["qid"], row["vid"], row["query"], row["duration"]]
    if saliency:
        clips, votes = row["relevant_clip_ids"], row["saliency_scores"]
        require(
            isinstance(clips, list) and isinstance(votes, list) and len(clips) == len(votes),
            "misaligned saliency annotations",
        )
        return [*record, sorted(zip(clips, votes))]
    return [*record, sorted(row["relevant_windows"])]
