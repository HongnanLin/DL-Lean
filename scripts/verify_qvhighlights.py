"""Offline reference check for the public Moment-DETR QVHighlights validation example.

The release library never loads upstream code. This optional developer test
extracts the reviewed definitions from two byte-for-byte pinned files.
"""

from __future__ import annotations

import argparse
import copy
import ast
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import sklearn
from sklearn.metrics import precision_recall_curve
from atlas_dl_lean import evidence as ev, temporal, truth_check as tc

REVISION = "b7e553ac3b0c898ee6b85e03ee507c064eab89ca"
PINS = {
    "eval.py": "679e43d8f83ca08a682dbe2e4e3f4629ddc2e6911981bcd0c0e54cf1c0cfabca",
    "utils.py": "7cb2f9733ffb3fe22d0b4044ef7ba82679b85972a3e7e0ac88b3eee44904d637",
    "sample_val_preds_metrics_raw.json": "ddd5e405c480c6bde6abe2d54561d68ce7098bc7c10a42ed40a9e72e2eda5841",
    "highlight_val_release.jsonl": "f668a1eaea156ec5315e14718999cea043a8cf948d3cafbd8e8d655318c3cd02",
    "sample_val_preds.jsonl": "df3227ef84985db846f102e75cda43b5f9f962d12b95b990028eed88f1901b40",
}


def pinned(path, key):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PINS[key]:
        raise ValueError(f"Unexpected {key}. Use Moment-DETR revision {REVISION}")
    return raw


def reference(path):
    namespace = dict(
        np=np, defaultdict=defaultdict, copy=copy, precision_recall_curve=precision_recall_curve
    )
    for file, names in [
        (
            "utils.py",
            {
                "compute_temporal_iou_batch_paired",
                "compute_temporal_iou_batch_cross",
                "interpolated_precision_recall",
                "compute_average_precision_detection",
                "get_ap",
            },
        ),
        (
            "eval.py",
            {
                "compute_average_precision_detection_wrapper",
                "compute_mr_ap",
                "compute_mr_r1",
                "get_window_len",
                "get_data_by_range",
                "compute_ap_from_tuple",
                "compute_hl_ap",
                "compute_hl_hit1",
                "mk_gt_scores",
            },
        ),
    ]:
        tree = ast.parse(pinned(path / file, file))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        if len(tree.body) != len(names):
            raise ValueError("missing reference definitions")
        exec(compile(tree, file, "exec"), namespace)
    return namespace


def compare(official, idx, gold, pred):
    own = temporal._query(gold, pred)
    thresholds = list(temporal.THRESHOLDS)

    def format_row(w, prediction):
        row = {"video-id": idx, "t-start": w[0], "t-end": w[1]}
        if prediction:
            row["score"] = w[2]
        return row

    ref = official["compute_average_precision_detection"](
        [format_row(w, False) for w in gold],
        [format_row(w, True) for w in pred[:10]],
        tiou_thresholds=thresholds,
    )
    ious = official["compute_temporal_iou_batch_cross"](np.array([pred[0][:2]]), np.array(gold))[0]
    for threshold, ap in zip(thresholds, ref):
        if not np.isclose(ap, own[f"mAP@{threshold}"], rtol=0, atol=1e-12):
            raise ValueError(f"{idx} AP mismatch at {threshold}")
        if float(ious.max() >= threshold) != own[f"R1@{threshold}"]:
            raise ValueError(f"{idx} recall mismatch at {threshold}")


def verify(folder, gold_path, pred_path):
    official = reference(folder)
    raw = json.loads(
        pinned(folder / "sample_val_preds_metrics_raw.json", "sample_val_preds_metrics_raw.json")
    )
    gold = [
        json.loads(row) for row in pinned(gold_path, "highlight_val_release.jsonl").splitlines()
    ]
    pred = [json.loads(row) for row in pinned(pred_path, "sample_val_preds.jsonl").splitlines()]
    with tempfile.TemporaryDirectory(prefix="dl-lean-moment-") as tmp:
        root = Path(tmp)
        files = ["val.jsonl", "predictions.jsonl"]
        for src, dst in zip((gold_path, pred_path), files):
            shutil.copyfile(src, root / dst)
        tc.certify(root, "temporal_mr", files)
        tc.certify(root, "temporal_hl", files)
        proofs = {r["name"]: ev.replay(root, r) for r in ev.cert_rows(root)}
        result, high = proofs["temporal_mr"], proofs["temporal_hl"]
    expected = {}
    counts = {}
    for group, span in {
        "full": (0, 150),
        "short": (0, 10),
        "middle": (10, 30),
        "long": (30, 150),
    }.items():
        predictions, truth = official["get_data_by_range"](pred, gold, span)
        actual = raw[group]
        if not (
            official["compute_mr_ap"](predictions, truth, num_workers=1) == actual["MR-mAP"]
            and official["compute_mr_r1"](predictions, truth) == actual["MR-R1"]
        ):
            raise ValueError("upstream evaluator disagrees with published " + group)
        by_id = {r["qid"]: r["pred_relevant_windows"] for r in predictions}
        for row in truth:
            compare(official, row["qid"], row["relevant_windows"], by_id[row["qid"]])
        checked = result if group == "full" else result["ranges"][group]
        expected[group] = {
            name[3:] + ("@" + label if label != "average" else ""): value
            for name, values in actual.items()
            for label, value in values.items()
        }
        counts[group] = len(truth)
        if (
            len(expected[group]) != 21
            or checked["n"] != len(truth)
            or any(checked["percent"][k] != v for k, v in expected[group].items())
        ):
            raise ValueError("independent MR score disagrees with " + group)
    predicted = {r["qid"]: r for r in pred}
    annotations = {r["qid"]: official["mk_gt_scores"](r) for r in gold}
    highlights = {}
    for level, threshold in (("Fair", 2), ("Good", 3), ("VeryGood", 4)):
        votes = {k: (s >= threshold).astype(float) for k, s in annotations.items()}
        prefix = "HL-min-" + level
        for key, value in (
            ("Hit1", official["compute_hl_hit1"](predicted, votes)),
            ("mAP", official["compute_hl_ap"](predicted, votes, num_workers=1)),
        ):
            target = prefix + "-" + key
            if value != raw[prefix]["HL-" + key] or value != high["percent"][target]:
                raise ValueError("highlight score differs for " + target)
            highlights[target] = value
    # Check tied scores and negative values on fresh cases against the pinned
    # implementation, including padding applied only to AP.
    generator = random.Random(991)
    sample_count = 128
    for idx in range(sample_count):
        n = generator.randint(3, 20)
        ref = dict(
            duration=2 * n,
            relevant_clip_ids=list(range(n)),
            saliency_scores=[[generator.randrange(5) for _ in range(3)] for _ in range(n)],
        )
        example = dict(pred_saliency_scores=[generator.randint(-3, 3) for _ in range(n - idx % 2)])
        own, _ = temporal._saliency(ref, example)
        for level, threshold in (("Fair", 2), ("Good", 3), ("VeryGood", 4)):
            votes = (official["mk_gt_scores"](ref) >= threshold).astype(float)
            ap = np.mean(
                [
                    official["compute_ap_from_tuple"](
                        (idx, i, votes[:, i], np.array(example["pred_saliency_scores"]))
                    )[2]
                    for i in range(3)
                ]
            )
            hit = official["compute_hl_hit1"]({idx: example}, {idx: votes}) / 100
            if abs(ap - own[f"HL-min-{level}-mAP"]) > 1e-12 or hit != own[f"HL-min-{level}-Hit1"]:
                raise ValueError(f"highlight disagreement on generated query {idx}")
    rng = random.Random(1201)

    def spans(prediction):
        for _ in range(rng.randint(1, 16 if prediction else 5)):
            start = rng.randint(0, 20)
            window = [start, start + rng.randint(1, 10)]
            if prediction:
                window.append(rng.randint(0, 4) / 4)
            yield window

    extra = 512
    for i in range(extra):
        compare(official, i, list(spans(False)), list(spans(True)))
    return dict(
        status="pass",
        revision=REVISION,
        n=result["n"],
        missing=result["invalid"],
        mr_percent=expected,
        hl_percent=highlights,
        padded_saliency_queries=high["padded_queries"],
        queries_outside_duration=result["queries_outside_duration"],
        aggregate_metrics=sum(map(len, expected.values())) + len(highlights),
        mr_queries_per_range=counts,
        query_threshold_checks=2 * sum(counts.values()) * len(temporal.THRESHOLDS),
        randomized_highlight_queries=sample_count,
        randomized_highlight_checks=sample_count * 6,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        randomized_queries=extra,
        randomized_threshold_checks=2 * extra * len(temporal.THRESHOLDS),
        precision="per query AP absolute tolerance 1e-12; aggregate percent at official precision",
        release_scope="full MR and HL, plus descriptive range breakdowns",
        sha256=PINS,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standalone_eval", type=Path)
    parser.add_argument("gold", type=Path)
    parser.add_argument("predictions", type=Path)
    opts = parser.parse_args()
    print(
        json.dumps(
            verify(opts.standalone_eval, opts.gold, opts.predictions), indent=2, sort_keys=True
        )
    )
