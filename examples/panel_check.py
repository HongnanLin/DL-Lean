"""Minimal end-to-end example. All data are synthetic. No independent review is simulated."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas_dl_lean import cli, comparison_protocol as protocol, evidence, track_eval


def command(*args, expect=0):
    # Exactly the same argument parser and exit codes as atlas-dl-lean.
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = cli.main([str(x) for x in args])
    report = json.loads(stdout.getvalue())
    if code != expect:
        raise ValueError((args, code, report))
    return report


def run(root):
    data = root / ".atlas-autopilot"
    data.mkdir()
    project = ["--project", root]
    plan = command("benchmark", *project, "--template")
    plan.update(
        task="Synthetic classification",
        protocol="Held-out four-item example",
        task_type="deterministic",
        cutoff="2026-12-01",
        search="Two synthetic comparator cards",
    )
    panel = plan["panels"]["primary"]
    panel.update(
        dataset="example",
        arena_class="synthetic_or_dev",
        split="val",
        backbone="example-b",
        train_data="none",
        budget="one call per item",
        prompt_decode="greedy",
        evaluator="exact labels",
        statistical_unit="item",
        metric_name="accuracy",
        unit="fraction",
        direction="higher",
        eval_panel_id="fixed-val",
        protocol_fingerprint="example-v1",
    )
    (root / "anchor.txt").write_text("Table 1. Synthetic benchmark\n")
    panel["anchor"].update(
        publication="Synthetic benchmark",
        table="Table 1",
        checkpoint_id="example-b",
        excerpt=dict(file="anchor.txt", line=1, quote="Table 1. Synthetic benchmark"),
    )
    panel["verification"].update(
        method="evaluation",
        scorer="exact",
        parser="native",
        mechanism=False,
        development="dev.jsonl",
        panel="gold.jsonl",
        evaluator="score.py",
        predictions="answers.jsonl",
        unit_key="id",
    )
    for row, key, value in zip(plan["neighbors"], ("A", "B"), (0.75, 0.50)):
        line = f"Synthetic {key} {value:.2f}"
        (root / f"{key}.txt").write_text(line + "\n")
        row.update(
            id=key,
            work_id="paper-" + key,
            reason="same evaluation",
            publication="Synthetic benchmark",
            location="Table 1, row " + key,
            citation="Synthetic reference " + key,
            source_precision=2,
            reported_value=value,
            excerpt=dict(file=f"{key}.txt", line=1, quote=line),
            observed={k: panel[k] for k in protocol.PROFILE},
            matched=True,
        )

    def lines(name, records):
        (root / name).write_text("".join(json.dumps(row) + "\n" for row in records))

    lines("dev.jsonl", [dict(id=0, label="no")])
    lines("gold.jsonl", [dict(id=i, label=x) for i, x in enumerate(("yes", "yes", "no", "no"), 1)])
    (root / "score.py").write_text("def correct(label, prediction): return label == prediction\n")
    evidence.atomic(root / "plan.json", plan)
    command("benchmark", *project, "--freeze", root / "plan.json")
    locked = {k: evidence.digest(root / k) for k in ("dev.jsonl", "gold.jsonl", "score.py")}
    evidence.atomic(data / "EVAL_LOCK.json", dict(files=locked))
    vault = ("sealed-test", *project, "--name", "evaluation", "--action")
    command(*vault, "register", "--path", root / "gold.jsonl")
    with track_eval(root, panel="gold.jsonl", config=plan) as trial:
        command(*vault, "access", "--reason", "only evaluation of this synthetic panel")
        lines("answers.jsonl", [dict(id=i, prediction=x) for i, x in enumerate(("yes", "yes", "no", None), 1)])
        trial["metric"] = evidence.recompute("single_exact", [root / "gold.jsonl", root / "answers.jsonl"])["ours"]
    for name, inputs in (
        ("single_exact", ["gold.jsonl", "answers.jsonl"]),
        ("split_audit", ["dev.jsonl", "gold.jsonl"]),
        ("eval_mutate", ["score.py"]),
    ):
        args = [arg for path in inputs for arg in ("--input", path)]
        result = command("certify", *project, "--name", name, *args)
        if not result["certified"] or result["verified"]:
            raise AssertionError(result)
        if name == "single_exact":
            proof = json.loads((root / result["evidence_file"]).read_text())
    evidence.atomic(root / "observed.json", proof)
    ci = command("board-ci", *project)
    if ci["verified"] or ci["fields"] != dict(ci_type="self", ci95_low=0.25, ci95_high=1.0):
        raise AssertionError(ci)
    arm = dict(
        **ci["fields"],
        arm_id="demo",
        backbone_id=panel["backbone"],
        track="dev",
        watermark="[DEV_ONLY]",
        arena_class=panel["arena_class"],
        role="candidate",
        metric_name="accuracy",
        direction="higher",
        score=proof["ours"],
        metric_source="observed.json#ours",
        artifact_sha256=evidence.digest(root / "observed.json"),
        n_samples=proof["n"],
        eval_panel_id="fixed-val",
        protocol_fingerprint="example-v1",
        evidence_paths=["gold.jsonl", "answers.jsonl"],
    )
    evidence.atomic(data / "RESULTS_BOARD.json", dict(arms=[arm]))
    panel_ok = command("obligations", *project)
    bundle = command("cold-audit-pack", *project, "--scope", "scale")
    assert "[DEV_ONLY]" in bundle["alerts"]
    report = command(
        "truth-check", *project, "--scope", "scale", "--preflight", "--out-bundle", "-", expect=2
    )
    if report["verified"] or report["checks"]["harness_lock"]["status"] != "fail":
        raise AssertionError(report)
    # Dropping the unanswered item would inflate the displayed score from 75% to 100%.
    predictions = (root / "answers.jsonl").read_text().splitlines()
    (root / "answers.jsonl").write_text("\n".join(predictions[:-1]) + "\n")
    changed = command("obligations", *project, expect=2)
    if "score" not in changed["missing"] or (proof["n"], proof["ours"], proof["invalid"]) != (4, 0.75, 1):
        raise AssertionError(changed)
    return dict(
        synthetic=True,
        sample_count=proof["n"],
        unanswered=proof["invalid"],
        score=proof["ours"],
        single_arm_ci95=[arm["ci95_low"], arm["ci95_high"]],
        panel_checks=panel_ok["satisfied"],
        panel_required=panel_ok["required"],
        scale_verified=report["verified"],
        missing_calibration_blocked=True,
        dropped_item_blocked=True,
    )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="dl-lean-example-") as tmp:
        print(json.dumps(run(Path(tmp).resolve()), indent=2))
