"""A four-item comparison that can be reproduced from the generated JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import paired


def _compare(root: Path) -> dict:
    def write(name, field, values):
        path = root / name
        with path.open("x", encoding="utf-8") as stream:
            for i, value in enumerate(values, start=1):
                stream.write(json.dumps({"id": i, field: value}) + "\n")
        return path

    gold = write("gold.jsonl", "label", ["yes", "no", "yes", "no"])
    a = write("a.jsonl", "prediction", ["yes", "no", "no", "yes"])
    b = write("b.jsonl", "prediction", ["no", "yes", "yes", "no"])
    short = write("incomplete.jsonl", "prediction", ["no", "yes", "yes"])
    result = paired.score(gold, b, a)
    try:
        paired.score(gold, short, a)
    except ValueError as exc:
        if "missing or unexpected predictions" not in str(exc):
            raise
    else:
        raise RuntimeError("incomplete predictions were accepted")

    return {
        "synthetic": True,
        "n": result["n"],
        "accuracy_a": result["rival"],
        "accuracy_b": result["ours"],
        "wins_b": result["counts"]["win"],
        "losses_b": result["counts"]["loss"],
        "decision_flips": result["zero_degradation_audit"]["decision_flips"],
        "missing_row_blocked": True,
    }


def run(destination: Path | None = None) -> dict:
    if destination is not None:
        destination.mkdir(mode=0o700)
        return _compare(destination)
    with TemporaryDirectory(prefix="dl-lean-demo-") as folder:
        return _compare(Path(folder))
