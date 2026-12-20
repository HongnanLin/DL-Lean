"""Compare the native parser with OpenAI grade-school-math (commit 3101c7d5).

This developer-only check uses the pinned public files and synthetic completions,
never model outputs. Do not use these numbers as benchmark results.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from atlas_dl_lean import evidence as ev, reference_panels as ref
from atlas_dl_lean.single import read

SCORER = "c22b81bccaaebfd1123be296e8b3c3dca3ddc704c46b70bf4a50603bb627e197"
DATA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def verify(scorer, source, tmp):
    code = scorer.read_bytes()
    if hashlib.sha256(code).hexdigest() != SCORER or ev.digest(source) != DATA:
        raise ValueError("expected original pinned grade-school-math dataset.py and test.jsonl")
    # The public module defines a torch Dataset. Only this reference test needs it.
    upstream = {"__name__": "openai_gsm8k_reference"}
    exec(compile(code, str(scorer), "exec"), upstream)
    raw = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    panel = tmp / "panel.jsonl"
    ref.prepare_gsm("panel", source, panel)
    data = read(panel)
    if ref.gsm_order([row["question"] for row in data.values()]) != ref.GSM_ORDER:
        raise ValueError("unexpected question order")

    def lines(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def compare(text):
        expected = upstream["extract_answer"](text)
        if ref.gsm_answer(text) != (None if expected == upstream["INVALID_ANS"] else expected):
            raise ValueError("parser mismatch")

    count = 0
    for i, example in enumerate(raw):
        answer = example["answer"]
        compare(answer)
        if upstream["extract_answer"](answer) != data[i]["label"]:
            raise ValueError("canonical label mismatch")
        count += 1
    rng = random.Random(123)
    for _ in range(4096):
        marker = rng.choice(("#### ", "####", "####  ", "## ", "#", ""))
        number = "".join(rng.choices("12.3,-+٤54000 $e", k=rng.randrange(1, 16)))
        tail = rng.choice(("", "USD", "\n#### 42", "#### -2", " "))
        compare("detail\n" + marker + number + tail)
    observations = tmp / "raw.jsonl"
    answers = tmp / "predictions.jsonl"
    # Keep the original, omit the marker, or give an intentionally wrong numeric answer.
    completions = [
        dict(id=i, raw=(row["answer"], "", "#### -123456789")[i % 3]) for i, row in enumerate(raw)
    ]
    lines(observations, reversed(completions))
    ref.prepare_gsm("answers", observations, answers)
    ref.verify_gsm_answers(answers, "gsm8k")
    result = ev.recompute("single_exact", [panel, answers])
    expected = sum(upstream["is_correct"](r["raw"], raw[r["id"]]) for r in completions)
    blank = sum(
        upstream["extract_answer"](r["raw"]) == upstream["INVALID_ANS"] for r in completions
    )
    if (
        result["ours"] != expected / len(raw)
        or result["n"] != len(raw)
        or result["invalid"] != blank
    ):
        raise ValueError(("scored example mismatch", result, expected, blank))
    rows = list(data.values())
    rows[0]["id"], rows[-1]["id"] = rows[-1]["id"], rows[0]["id"]
    lines(tmp / "changed.jsonl", rows)
    try:
        ref.check("gsm8k-test", tmp / "changed.jsonl")
    except ValueError as error:
        if "ID mismatch" not in str(error):
            raise
    else:
        raise AssertionError("swapped question IDs accepted")
    return dict(
        status="pass",
        completions="synthetic",
        official_answer_matches=count,
        generated_string_matches=4096,
        matched_aggregate=True,
        swapped_ids_blocked=True,
        n=len(raw),
        unparsed=result["invalid"],
        correct=expected,
        scorer_sha256=SCORER,
        source_sha256=DATA,
        question_order_sha256=ref.GSM_ORDER,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorer", type=Path)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        print(json.dumps(verify(args.scorer, args.test, Path(folder)), indent=2))
