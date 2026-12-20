"""GSM8K reference order, official marked answer parser and preparation."""
import hashlib
import json
from pathlib import Path
import re

from ..core.documents import loads
from ..core.integrity import PRIVATE, require, typed

PIN = (1319, "65171c914f294003cebc199997b7aa01d23ef3109428f2820674f4d5b0d8ddd7")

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
    from ..single import read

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
    require(typed(row.get("weight", 1)) and row.get("weight", 1) == 1, "official test uses equal weights")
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


def _indexed(rows):
    from .reference_panels import PANELS
    count = PANELS["gsm8k-test"][0]
    ids = [r["id"] for r in rows if "id" in r]
    require(
        len(rows) == len(ids) == count
        and all(type(i) is int for i in ids)
        and set(ids) == set(range(count)),
        "need every zero-based GSM8K ID exactly once",
    )
    return sorted(rows, key=lambda r: r["id"])


def prepare_gsm(kind, source: Path, output: Path):
    """Create a new JSONL without overwriting a panel or silently reindexing answers."""
    from .reference_panels import _validate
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
            require(row.get("prediction", pred) == pred and "weight" not in row, "contradictory answer")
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
