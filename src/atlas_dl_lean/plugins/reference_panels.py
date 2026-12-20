"""Content pins for known public evaluation panels. No downloads or stored labels.

An order-independent multiset pin binds questions and annotations. It cannot
establish that a model saw the stated prompt, or that training excluded a split.
All digests below are reproducible with scripts/verify_references.py.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from ..core.documents import loads
from ..core.integrity import PRIVATE, require, typed

from .gsm8k import PIN, GSM_ORDER, _indexed, _number, _problem, gsm_order, gsm_answer, verify_gsm_answers, prepare_gsm
from .qvhighlights import PINS, _video

PANELS = {"gsm8k-test": PIN, **PINS}


def fingerprint(name, rows):
    require(name in PANELS, "unknown reference panel")
    items = []
    for row in rows:
        fields = _problem(row) if name == "gsm8k-test" else _video(row, saliency=name.endswith("-hl"))
        items.append(json.dumps(fields, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    wire = (name + "\n" + "\n".join(sorted(items))).encode("utf-8")
    return hashlib.sha256(wire).hexdigest()


def _validate(name, rows):
    count, expected = PANELS[name]
    require(len(rows) == count, f"{name} needs {count} records, observed {len(rows)}")
    value = fingerprint(name, rows)
    require(value == expected, f"{name} content differs from the public reference")
    if name == "gsm8k-test" and any("id" in r for r in rows):
        indexed = _indexed(rows)
        require(gsm_order([_problem(r)[0] for r in indexed]) == GSM_ORDER, "GSM8K question ID mismatch")
        for row in indexed:
            label = _problem(row)[1]
            require(
                row.get("label") == label and row.get("aliases", [label]) == [label],
                "scored GSM8K labels must use the canonical number",
            )
    return dict(status="pass", panel=name, n=count, content_sha256=value, verified=False)


def check(name, path: Path):
    with path.open(encoding="utf-8") as f:
        return _validate(name, [loads(line) for line in f if line.strip()])


def identify(dataset, split, scorer, *, calibration=False):
    """Constrain explicit official splits. A differently named subset is a separate protocol."""
    split = split.strip().casefold().replace("_", " ").replace("-", " ")
    if re.search(r"gsm[\s_-]*8k", dataset, re.I) and (
        calibration or split in ("test", "official test", "test full", "full test")
    ):
        require(scorer in ("exact", "single_exact"), "official GSM8K requires raw exact-match answers")
        return "gsm8k-test"
    if re.search(r"qv[\s_-]*highlights", dataset, re.I) and (
        split in ("val", "validation", "official val", "official validation", "val full", "full val")
        or calibration
        and re.search(r"(?:^|[^a-z])val(?:idation)?(?:[^a-z]|$)", dataset, re.I)
    ):
        require(
            scorer in ("temporal_mr", "temporal_hl"), "official QVHighlights requires a native video replay"
        )
        return "qvhighlights-val-mr" if scorer == "temporal_mr" else "qvhighlights-val-hl"
    return None
