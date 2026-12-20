"""Small controlled, trainable project for kernel and Atlas HTTP integration tests only."""

from __future__ import annotations

import json
from pathlib import Path

from .. import checks_l3_l4 as vault, comparison_protocol as protocol
from .. import arena, evidence as ev, obligations, truth_check as tc


def prepare(root: Path, arms, *, board_schema="atlas.results-board@1", prompted=False):
    data = root / ".atlas-autopilot"
    data.mkdir(exist_ok=True)
    plan = protocol.template()
    plan.update(
        task="Trainable fixture",
        protocol="Four held-out observations",
        cutoff="2026-12-01",
        task_type="deterministic",
        search="Fixed external works in a test workspace",
    )
    panel = plan["panels"]["primary"]
    panel.update(
        dataset="test fixture",
        split="val",
        backbone="fixture-b",
        train_data="train-v1",
        budget="4-epochs",
        prompt_decode="none",
        evaluator="fixture scorer",
        statistical_unit="item",
        metric_name="R1",
        direction="higher",
        unit="fraction",
        eval_panel_id="official",
        protocol_fingerprint="fixture-v1",
    )
    (root / "anchor.txt").write_text("Table 1. Frozen comparison\n")
    panel["anchor"].update(
        publication="Paper frozen",
        table="Table 1",
        checkpoint_id="fixture-b",
        excerpt=dict(file="anchor.txt", line=1, quote="Table 1. Frozen comparison"),
    )
    panel["verification"] = v = obligations.template("trainable", "mean", "native")
    v.update(
        development="development",
        panel="gold",
        evaluator="grader.py",
        predictions="predicted",
        unit_key="id",
        kernel="method",
        implementation="method.py",
        reference="ref.py",
        interventions="interventions.json",
        telemetry="trace.json",
        mechanism=True,
        controls={"rival": "reference"},
        arena=dict(
            mode="fixed",
            probe="ceiling.json",
            native="dev-base",
            ceiling="dev-upper",
            shift="",
            templates=[],
        ),
    )
    if prompted:
        panel["prompt_decode"] = "Chat template α, greedy"
        v["arena"].update(mode="gated", shift="shift.json", templates=["variant-0", "variant-1"])
    for row, key in zip(plan["neighbors"], ("rival", "frozen")):
        row.update(
            id=key,
            work_id="external-" + key,
            reason="same protocol",
            matched=True,
            citation="Fixture paper " + key + ", Table 1",
            publication="Paper " + key,
            location="Table 1",
            observed={k: panel[k] for k in protocol.PROFILE},
        )
    primary, simple = plan["neighbors"]
    primary.update(
        track="controlled",
        cross_architecture=False,
        budget="4-epochs",
        implementation="controlled fixture",
        fidelity_id="rival",
        control_reason="paired item-level check",
    )
    (root / "frozen.txt").write_text("External frozen 0.70\n")
    simple.update(
        excerpt=dict(file="frozen.txt", line=1, quote="External frozen 0.70"),
        source_precision=2,
        reported_value=0.70,
    )
    ev.atomic(root / "plan.json", plan)
    ev.freeze(
        root, root / "plan.json", reason="Testing post-result registration for a restored anchor"
    )
    ev.atomic(
        root / "ceiling.json",
        dict(arena.spec(panel, "ceiling_probe"), probe_kind="always_on", elapsed_seconds=30),
    )
    for name, value in (("development", None), ("dev-base", 0.70), ("dev-upper", 0.84)):
        data_rows = [
            dict(id="dev-" + str(i)) if value is None else dict(id="dev-" + str(i), value=value)
            for i in range(4)
        ]
        (root / name).write_text("\n".join(map(json.dumps, data_rows)) + "\n")
    if prompted:
        for name in ("dev-base", "dev-upper"):
            rows = [
                dict(json.loads(line), truncated=False, format_or_neither_error=False)
                for line in (root / name).read_text().splitlines()
            ]
            (root / name).write_text("\n".join(map(json.dumps, rows)) + "\n")
        shift = arena.spec(panel, "template_shift")
        shift["seen_templates"] = ["Training {item}"]
        for i, meta in enumerate(shift["unseen"]):
            meta.update(
                name=f"Official-{i}", source="Synthetic reference", template=f"Variant {i} {{item}}"
            )
            rows = [dict(id=f"dev-{j}", fired=True, value=(i + j) / 10.0) for j in range(4)]
            (root / f"variant-{i}").write_text("\n".join(map(json.dumps, rows)) + "\n")
        ev.atomic(root / "shift.json", shift)
    (root / "grader.py").write_text("def score(x): return x\n")
    ev.atomic(
        data / "BASELINE_FIDELITY.json",
        dict(
            schema="atlas.baseline-fidelity@1",
            baselines=[
                dict(
                    name="rival",
                    paper_ref="Fixture section 1",
                    official_source="test control",
                    fidelity_tier="exact_official",
                    optimizer_coord_exact=True,
                    hyperparam_budget_equal=True,
                    deviations=[],
                    impl_files=["grader.py"],
                )
            ],
        ),
    )
    (root / "ref.py").write_text("def reference(x): return (x + 1) * 2\n")
    (root / "method.py").write_text("def method(x): return x*2 + 2\n")
    ev.atomic(root / "eq.json", dict(reference="reference", function="method", shapes=[[2, 4]]))
    ev.atomic(root / "grad.json", dict(function="method", shapes=[[2, 4]]))
    values = {
        "gold": None,
        "predicted": 0.84,
        "reference": 0.80,
        "native": 0.70,
        "off": 0.70,
        "batch": 0.84,
        "placebo": 0.71,
    }
    for name, score in values.items():
        rows = [dict(id=i) if score is None else dict(id=i, value=score) for i in range(4)]
        (root / name).write_text("\n".join(map(json.dumps, rows)) + "\n")
    vault.sealed_test_register(root, "evaluation", root / "gold")
    vault.sealed_test_access(root, "evaluation", "frozen synthetic evaluation")
    spec = obligations.interventions(
        root, panel, {k: k for k in ("off", "batch", "placebo", "native")}
    )
    ev.atomic(root / v["interventions"], spec)
    hashes = {
        field + "_sha256": ev.digest(root / v[field])
        for field in ("implementation", "panel", "predictions")
    }
    ev.atomic(
        root / v["telemetry"],
        dict(
            **hashes,
            schema="atlas.optimizer-trace@1",
            collector="external",
            benchmark_revision=ev._history(root)[1],
            panel_key="primary",
            trainable_names=["adapter.a", "adapter.b"],
            steps=[
                dict(
                    step=i,
                    grad_norm=0.5,
                    trainable_count=2,
                    missing_grad_count=0,
                    nonzero_grad_indices=[0, 1],
                    updated_indices=[0, 1],
                    main_loss=1 / i,
                    trainable_params_changed_count=2,
                    frozen_params_max_delta=0.0,
                )
                for i in range(1, 4)
            ],
        ),
    )
    ev.atomic(root / "pairs.json", obligations.pairs(root, panel))
    lock_path = data / "EVAL_LOCK.json"
    lock = json.loads(lock_path.read_bytes()) if lock_path.exists() else {}
    locked = [
        "ceiling.json",
        "development",
        "gold",
        "grader.py",
        "method.py",
        "ref.py",
        "eq.json",
        "grad.json",
    ]
    if prompted:
        locked.append("shift.json")
        check = tc.certify(
            root, "template_shift", ["shift.json", "development", "variant-0", "variant-1"]
        )
        if not check["certified"]:
            raise ValueError(check)
    lock.setdefault("files", {}).update({path: ev.digest(root / path) for path in locked})
    ev.atomic(lock_path, lock)
    for name, files in (
        ("ceiling_probe", ["ceiling.json", "development", "dev-base", "dev-upper"]),
        ("paired_mean", ["gold", "predicted", "reference"]),
        ("eq_check", ["eq.json", "ref.py", "method.py"]),
        ("grad_check", ["grad.json", "method.py"]),
        ("split_audit", ["development", "gold"]),
        ("eval_mutate", ["grader.py", "method.py"]),
        ("metamorphic", [v["interventions"]]),
        ("traincheck", [v["telemetry"]]),
        ("stats_check", ["pairs.json"]),
    ):
        result = tc.certify(root, name, files)
        if not result["certified"]:
            raise ValueError(result)
    rows = [dict(row) for row in arms]
    for row in rows:
        path = root / (row["arm_id"] + ".json")
        ev.atomic(path, dict(metric=row["score"]))
        row.update(
            metric_source=path.name + "#metric",
            backbone_id=panel["backbone"],
            artifact_sha256=ev.digest(path),
            n_samples=4,
            protocol_fingerprint=panel["protocol_fingerprint"],
        )
        row["evidence_paths"] = [
            "gold",
            {"candidate": "predicted", "native": "native", "rival": "reference"}[row["role"]],
        ]
    ev.atomic(data / "RESULTS_BOARD.json", dict(schema=board_schema, arms=rows))
    return plan


def calibration(root, correct):
    """Independent, synthetic 100-item official calibration for the test projects."""
    gold = root / "calibration-set.jsonl"
    gold.write_text("".join(json.dumps(dict(id=i, label="yes")) + "\n" for i in range(100)))
    observed = root / "baseline-answers.jsonl"
    observed.write_text(
        "".join(
            json.dumps(dict(id=i, prediction="yes" if i < correct else "no")) + "\n"
            for i in range(100)
        )
    )
    lock_path = root / ".atlas-autopilot/EVAL_LOCK.json"
    lock = json.loads(lock_path.read_bytes())
    lock["files"][gold.name] = ev.digest(gold)
    ev.atomic(lock_path, lock)
    tc.certify(root, "single_exact", [gold.name, observed.name], "calibration")
