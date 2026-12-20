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

from .documents import loads
from .evidence import PRIVATE, require, typed

PANELS = {
    "gsm8k-test": (1319, "65171c914f294003cebc199997b7aa01d23ef3109428f2820674f4d5b0d8ddd7"),
    "qvhighlights-val-mr": (
        1550,
        "57118d5264bb53bfa98194ff714f930d84134b9a22bc4c14a22bf0f7a755283c",
    ),
    "qvhighlights-val-hl": (
        1550,
        "67821b0c1ed96cbe1e8512caac4bad322fc061ae19ec65f7e111dd8d9e4f329e",
    ),
}


# SHA256 of the normalized question list in the official zero-based file order.
# A multiset of question/label pairs alone would not prevent swapping two IDs.
GSM_ORDER = "a2e62799a90b7fc7d0f5a1113e21add925ea45208be8d4e67383f0e37e883a9f"


def gsm_order(questions):
    return hashlib.sha256(
        json.dumps(questions, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def gsm_answer(raw):
    """OpenAI grade-school-math dataset.py, first marked answer. Unparseable output stays in n."""
    require(isinstance(raw, str) and len(raw) <= 1024**2, "expected a bounded raw completion")
    match = re.search(r"#### (-?[\d.,]+)", raw, flags=re.ASCII)
    return match[1].replace(",", "") if match else None


def verify_gsm_answers(path, parser):
    """Require consistency between the locked raw protocol and every scored answer."""
    from .single import read

    require(parser in ("native", "gsm8k"), "unsupported GSM8K answer format")
    for item in read(path).values():
        if parser == "gsm8k":
            expected = gsm_answer(item["raw"])
        else:
            expected = item.get("raw", item["prediction"])
        require(item["prediction"] == expected, "GSM8K answer differs from raw output")


def _number(label):
    require(
        isinstance(label, str)
        and re.fullmatch(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", label),
        "expected a single GSM8K numeric answer",
    )
    return label.replace(",", "")


def _problem(row):
    question = row["question"]
    require(isinstance(question, str) and question.strip(), "missing problem text")
    require(
        typed(row.get("weight", 1)) and row.get("weight", 1) == 1,
        "official test uses equal weights",
    )
    answers = set()
    if "answer" in row:
        answers.add(_number(row["answer"].rsplit("####", 1)[-1].strip()))
    if "label" in row:
        answers.add(_number(row["label"]))
    if "aliases" in row:
        aliases = row["aliases"]
        require(isinstance(aliases, list) and aliases, "empty numeric reference")
        answers.update(_number(label) for label in aliases)
    require(len(answers) == 1, "contradictory or missing reference answers")
    return [question.strip().replace("\r\n", "\n"), answers.pop()]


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


def fingerprint(name, rows):
    require(name in PANELS, "unknown reference panel")
    items = []
    for row in rows:
        fields = (
            _problem(row) if name == "gsm8k-test" else _video(row, saliency=name.endswith("-hl"))
        )
        items.append(json.dumps(fields, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    wire = (name + "\n" + "\n".join(sorted(items))).encode("utf-8")
    return hashlib.sha256(wire).hexdigest()


def _indexed(rows):
    count = PANELS["gsm8k-test"][0]
    ids = [r["id"] for r in rows if "id" in r]
    require(
        len(rows) == len(ids) == count
        and all(type(i) is int for i in ids)
        and set(ids) == set(range(count)),
        "need every zero-based GSM8K ID exactly once",
    )
    return sorted(rows, key=lambda r: r["id"])


def _validate(name, rows):
    count, expected = PANELS[name]
    require(len(rows) == count, f"{name} needs {count} records, observed {len(rows)}")
    value = fingerprint(name, rows)
    require(value == expected, f"{name} content differs from the public reference")
    if name == "gsm8k-test" and any("id" in r for r in rows):
        indexed = _indexed(rows)
        require(
            gsm_order([_problem(r)[0] for r in indexed]) == GSM_ORDER, "GSM8K question ID mismatch"
        )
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


def prepare_gsm(kind, source: Path, output: Path):
    """Create a new JSONL without overwriting a panel or silently reindexing answers."""
    require(kind in ("panel", "answers"), "choose panel or answers")
    for path in (source, output):
        require(
            not PRIVATE.search(path.as_posix()) and path.absolute() == path.resolve(),
            "use direct public input and output paths",
        )
    with source.open(encoding="utf-8") as f:
        rows = [loads(line) for line in f if line.strip()]
    if kind == "panel":
        _validate("gsm8k-test", rows)
        if any("id" in row for row in rows):
            rows = _indexed(rows)
        items = [dict(id=i, question=q, label=a) for i, (q, a) in enumerate(map(_problem, rows))]
        _validate("gsm8k-test", items)
    else:
        items = []
        for row in _indexed(rows):
            pred = gsm_answer(row["raw"])
            require(
                row.get("prediction", pred) == pred and "weight" not in row, "contradictory answer"
            )
            items.append(dict(id=row["id"], raw=row["raw"], prediction=pred))
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in items)
    with output.open("x", encoding="utf-8") as f:
        f.write(payload)
    return dict(
        status="pass",
        kind=kind,
        n=len(items),
        verified=False,
        sha256=hashlib.sha256(payload.encode()).hexdigest(),
    )


def identify(dataset, split, scorer, *, calibration=False):
    """Constrain explicit official splits. A differently named subset is a separate protocol."""
    split = split.strip().casefold().replace("_", " ").replace("-", " ")
    if re.search(r"gsm[\s_-]*8k", dataset, re.I) and (
        calibration or split in ("test", "official test", "test full", "full test")
    ):
        require(
            scorer in ("exact", "single_exact"), "official GSM8K requires raw exact-match answers"
        )
        return "gsm8k-test"
    if re.search(r"qv[\s_-]*highlights", dataset, re.I) and (
        split
        in ("val", "validation", "official val", "official validation", "val full", "full val")
        or calibration
        and re.search(r"(?:^|[^a-z])val(?:idation)?(?:[^a-z]|$)", dataset, re.I)
    ):
        require(
            scorer in ("temporal_mr", "temporal_hl"),
            "official QVHighlights requires a native video replay",
        )
        return "qvhighlights-val-mr" if scorer == "temporal_mr" else "qvhighlights-val-hl"
    return None
