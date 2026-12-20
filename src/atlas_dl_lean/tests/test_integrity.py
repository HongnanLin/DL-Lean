"""Production incident regressions with paired positive and negative controls."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_dl_lean import (
    evidence as ev,
    truth_check as tc,
    checks_l1_l2 as l2,
    checks_l3_l4 as vault,
)


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.d = self.p / ".atlas-autopilot"
        self.d.mkdir()
        self.code = self.p / "grader.py"
        self.code.write_text("def score(x): return x\n")
        self.source = self.p / "native.json"
        ev.atomic(self.source, dict(metric=80.1))
        self.save("EVAL_LOCK", dict(files={"grader.py": ev.digest(self.code)}))
        self.harness = dict(
            status="passed",
            official_score=80,
            measured_score=80.1,
            official_citation="Paper XYZ, Table 1",
            artifact_sha256=ev.digest(self.source),
            metric_source="native.json#metric",
        )
        self.save("HARNESS_LOCK", self.harness)

    def save(self, name, data):
        ev.atomic(self.d / (name + ".json"), data)

    def test_locks(self):
        self.assertEqual(tc._check_eval_lock(self.p)["status"], "pass")
        self.save("EVAL_LOCK", dict(files={"grader.py": {}}))
        self.assertEqual(tc._check_eval_lock(self.p)["status"], "fail")
        self.assertEqual(tc._check_harness_lock(self.p)["status"], "pass")
        self.save("HARNESS_LOCK", dict(self.harness, official_score=20))
        self.assertEqual(tc._check_harness_lock(self.p)["status"], "fail")

    def test_seed_and_scores(self):
        rows = []

        def board():
            self.save("RESULTS_BOARD", dict(arms=rows))
            return ev.board(self.p, task_type="stochastic")

        for seed in range(3):
            file = self.p / f"run-{seed}.json"
            ev.atomic(
                file,
                dict(
                    seed=seed,
                    method="M",
                    model="model",
                    order="a",
                    protocol_fingerprint="dev",
                    raw=[80 + seed],
                ),
            )
            rows.append(
                dict(
                    role="candidate",
                    arm_id=file.stem,
                    n_samples=100,
                    metric_name="acc",
                    metric_source=file.name + "#raw[0]",
                    artifact_sha256=ev.digest(file),
                    score=80 + seed,
                    n_seeds=3,
                    seed_mean=81,
                    seed_std=1,
                    ci95_low=70,
                    ci95_high=90,
                )
            )
        self.assertEqual(board()["status"], "pass")
        for key, v in (
            ("seed_mean", 82),
            ("score", 0),
            ("n_seeds", 1),
            ("ci95_low", 95),
            ("artifact_sha256", "bad"),
        ):
            old = rows[0][key]
            rows[0][key] = v
            self.assertEqual(board()["status"], "fail", key)
            rows[0][key] = old
        for key, v in (
            ("order", "b"),
            ("method", "N"),
            ("model", "other"),
            ("seed", 1),
            ("protocol_fingerprint", "test"),
        ):
            data = json.loads(file.read_bytes())
            changed = self.p / "changed.json"
            ev.atomic(changed, dict(data, **{key: v}))
            rows[-1].update(metric_source="changed.json#raw[0]", artifact_sha256=ev.digest(changed))
            self.assertEqual(board()["status"], "fail", key)

    def test_sealed_access(self):
        vault.sealed_test_register(self.p, "a", self.source)
        self.source.read_bytes()
        self.assertEqual(vault.sealed_test_status(self.p)["status"], "warn")
        self.assertEqual(vault.sealed_test_access(self.p, "a", "blind")["status"], "pass")
        with self.assertRaises(ValueError):
            vault.sealed_test_register(self.p, "alias", self.source)
        vault.sealed_test_register(self.p, "a", self.source)
        self.assertEqual(vault.sealed_test_access(self.p, "a", "again")["status"], "fail")
        self.assertEqual(vault.sealed_test_register(self.p, "a", self.source)["status"], "fail")

    def test_eval(self):
        file = self.p / "parse.py"
        file.write_text(
            "def good(x):return x[-2] if x.endswith(')') else x[:1]\ndef empty(x):return None\ndef match(x,ys):return x in ys\ndef miss(x,ys):return False\n"
        )
        for name, mode, want in (
            ("empty", "mc", "fail"),
            ("good", "mc", "pass"),
            ("match", "alias_match", "pass"),
            ("miss", "alias_match", "fail"),
        ):
            self.assertEqual(l2.run_eval_mutate(f"{file}:{name}", mode=mode)["status"], want)

    def cert(self):
        for k, x in [("gold", {}), ("a", dict(value=0.801)), ("b", dict(value=0.79))]:
            (self.p / k).write_text(json.dumps(dict(id="sample", **x)))
        paths = ["gold", "a", "b"]
        ev.atomic(self.p / "result.json", ev.recompute("paired_mean", [self.p / k for k in paths]))
        tc.record_certificate(self.p, "paired_mean", "L2", "pass", "", "result.json", paths)

    def test_reject_self_report(self):
        ev.atomic(self.p / "result.json", dict(check="eval_mutate", status="pass", failures=[]))
        with self.assertRaises(ValueError):
            tc.record_certificate(
                self.p, "eval_mutate", "L2", "pass", "", "result.json", ["grader.py"]
            )

    def test_cert(self):
        self.save("DL_LEAN_CERTIFICATES", dict(certificates=[]))
        self.assertEqual(ev.certificates(self.p)["status"], "fail")
        tc.record_certificate(self.p, "li", "L1", "pass", "free prose")
        self.assertEqual(ev.certificates(self.p)["status"], "fail")
        self.cert()
        self.assertEqual(ev.certificates(self.p)["status"], "pass")
        (self.p / "a").write_text("changed")
        self.assertEqual(ev.certificates(self.p)["status"], "fail")

    def anchor(self):
        plan = dict(
            task="measure",
            protocol="same",
            cutoff="2026-12-01",
            search="primary",
            task_type="deterministic",
            neighbors=[
                dict(
                    id=k,
                    role=k,
                    relation="same_task",
                    main=True,
                    matched=True,
                    citation="Table 1",
                    reason="comparable",
                    track="reported",
                )
                for k in ("published_strong", "minimal")
            ],
        )
        path = self.p / "plan.json"
        ev.atomic(path, plan)
        ev.freeze(self.p, path)
        return path

    def test_anchor(self):
        path = self.anchor()
        self.assertEqual(ev.benchmark(self.p)["status"], "pass")
        with self.assertRaises(ValueError):
            ev.freeze(self.p, path)
        ev.freeze(self.p, path, "new publication")
        self.assertEqual(ev.benchmark(self.p)["revisions"], 2)
        plan = json.loads(path.read_bytes())
        plan["neighbors"][0]["matched"] = False
        with self.assertRaises(ValueError):
            ev.validate_plan(plan)
        (self.d / "BENCHMARK_ANCHOR.json").write_text("{}")
        self.assertEqual(ev.benchmark(self.p)["status"], "fail")

    def test_submission_and_review(self):
        self.anchor()
        self.cert()
        row = dict(
            arm_id="ours",
            role="candidate",
            metric_name="acc",
            n_samples=100,
            score=80.1,
            ci95_low=70,
            ci95_high=90,
            artifact_sha256=ev.digest(self.source),
            metric_source="native.json#metric",
        )
        self.save("RESULTS_BOARD", dict(arms=[row]))
        paths = ["grader.py"]
        (self.p / "tasks").mkdir()
        packet = self.p / "tasks/agt-a.json"

        def receipt(verdict):
            ev.atomic(
                packet,
                dict(
                    task_id="agt-a",
                    worker_sid="reviewer",
                    parent_sid="lead",
                    specialist_id="red-team-skeptic",
                    cwd=str(self.p),
                    parent_model="gpt-fixture",
                    model_used="gemini-fixture",
                    cross_model_verified=True,
                    status="completed",
                    receipt=dict(summary="VERDICT=" + verdict + "\nI verified both sides."),
                    brief="target=phase scope=submission " + ev.review_id(self.p, paths),
                ),
            )
            fields = "claim_code_match confounder_free global_board_verified mechanism_consistent prior_art_clean".split()
            review = dict(
                target_id="phase",
                scope="submission",
                updated_at=1,
                verdict="pass",
                auditor_verified=True,
                checks=dict.fromkeys(fields, "pass"),
                receipt_path=str(packet),
                auditor_ref="agt-a",
                receipt_sha256=ev.digest(packet),
                review_paths=paths,
                reviewed=ev.snapshot(self.p, paths),
            )
            self.save(
                "SKEPTIC_AUDIT",
                dict(
                    audits=dict(
                        phase=review, probe=dict(scope="probe_only", verdict="pass", updated_at=5)
                    )
                ),
            )

        with patch.dict(
            os.environ, ATLAS_AGENTS_DIR=str(self.p), CODEX_BRIDGE_DIR=str(self.p / "bridge")
        ):
            receipt("FAIL")
            self.assertEqual(ev.skeptic(self.p)["status"], "fail")
            receipt("PASS")
            self.assertEqual(ev.skeptic(self.p)["status"], "pass")
            # A correct legacy review remains authentic, but does not grant strict release.
            errors = ev.release_checks(self.p, "submission")
            self.assertTrue(any("legacy comparison plan" in message for message in errors), errors)
            self.assertEqual(ev.skeptic(self.p, "phase", "scale")["status"], "fail")
            self.code.write_text("pass")
            self.assertEqual(ev.skeptic(self.p)["status"], "fail")

    def test_real_denominator(self):
        from atlas_dl_lean.paired import score, reserve

        plan, a, b = [self.p / x for x in ("gold.jsonl", "ours.jsonl", "rival.jsonl")]

        def lines(path, rows):
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        items = [
            dict(id=1, aliases=["A", "a"], weight=2),
            dict(id=2, label="b"),
            dict(id=3, label="c"),
        ]
        lines(plan, items)
        lines(
            a, [dict(id=1, prediction="a"), dict(id=2, prediction=""), dict(id=3, prediction=None)]
        )
        preds = [dict(id=1, prediction="X"), dict(id=2, prediction="b"), dict(id=3, prediction="X")]
        lines(b, preds)
        result = score(plan, a, b)
        self.assertEqual(
            (result["denominator"], result["delta"], result["counts"]["invalid"]), (4, 0.25, 2)
        )
        ev.atomic(self.p / "score.json", result)
        tc.record_certificate(
            self.p, "paired_exact", "L2", "pass", "", "score.json", [x.name for x in (plan, a, b)]
        )
        self.assertEqual(ev.certificates(self.p)["status"], "pass")
        for wrong in [
            preds[:2],
            preds + [preds[0]],
            preds + [dict(id=4, prediction="X")],
            [dict(preds[0], weight=3)] + preds[1:],
        ]:
            lines(b, wrong)
            with self.assertRaises(ValueError):
                score(plan, a, b)
        reserve(plan, self.p / "panel", 1)
        self.assertEqual(len((self.p / "panel/dev.jsonl").read_text().splitlines()), 2)
        with self.assertRaises(FileExistsError):
            reserve(plan, self.p / "panel", 1)

    def test_unknown_configuration_variant(self):
        rows = []
        for i in range(3):
            f = self.p / f"{i}.json"
            ev.atomic(
                f,
                dict(
                    seed=i,
                    method="novel",
                    model="model",
                    order="a",
                    protocol_fingerprint="dev",
                    raw=10,
                    fingerprints={"new_setting": i == 2},
                ),
            )
            rows.append(
                dict(
                    role="candidate",
                    arm_id=f.stem,
                    n_samples=10,
                    metric_name="acc",
                    metric_source=f.name + "#raw",
                    artifact_sha256=ev.digest(f),
                    score=10,
                    n_seeds=3,
                    seed_mean=10,
                )
            )
        self.save("RESULTS_BOARD", dict(arms=rows))
        self.assertEqual(ev.board(self.p, task_type="stochastic")["status"], "fail")
