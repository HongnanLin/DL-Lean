"""Release stages and measured batch effects, using synthetic projects only."""

import json
import tempfile
import unittest
from pathlib import Path

from atlas_dl_lean import checks_l1_l2 as checks, checks_l3_l4 as vault
from atlas_dl_lean import evidence as ev, history, obligations as ob
from atlas_dl_lean.tests import test_published_path as published, training_case


def read(path):
    return json.loads(path.read_bytes())


def before_run(root, keep):
    """Turn a *synthetic* completed fixture into an unopened run, without a scoreboard."""
    bank = root / ".atlas-autopilot"
    path = bank / "DL_LEAN_CERTIFICATES.json"
    certs = read(path)
    certs["certificates"] = [
        row for row in certs["certificates"] if row.get("id", row["name"]) in keep
    ]
    ev.atomic(path, certs)
    # Only disposable test fixtures. Real access records cannot be reset.
    (bank / "RESULTS_BOARD.json").unlink()
    (bank / "SEALED_TEST_VAULT.json").unlink()


class ReleaseScopes(unittest.TestCase):
    def setUp(self):
        self.f = f = published.PublishedOnly()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.p, self.d = f.p, f.d
        for name in ("observations", "score.json", "paper/main.tex", "paper/table.tex"):
            (f.p / name).unlink()
        before_run(f.p, {"calibration", "split_audit", "eval_mutate"})
        vault.sealed_test_register(f.p, "evaluation", f.p / "panel")

    def test_unopened_panel_only_defers_final_artifacts(self):
        report = ev.verdict(self.p, "scale", "phase", preflight=True)
        self.assertEqual(report["hard_failures"], [])
        self.assertFalse(report["verified"])
        row = report["checks"]["obligations"]
        self.assertEqual(row["missing"], [])
        self.assertEqual(row["scope"], "scale")
        self.assertIn("score", row["deferred"]["primary"])
        self.assertNotIn("score", [c["check"] for c in row["obligations"]])
        cli = self.f.cli("obligations", "--project", ".", "--scope", "scale")
        self.assertEqual(cli["missing"], [])
        self.assertFalse(cli["verified"])
        self.assertIn("score", history._inspect(self.p, False)["obligations_missing"])
        self.assertEqual(
            vault.sealed_test_status(self.p)["splits"]["evaluation"]["access_count"], 0
        )
        self.assertFalse(ev.verdict(self.p, "scale", "phase")["verified"])
        for report in (ob.inspect(self.p), self.f.cli("obligations", "--project", ".")):
            self.assertTrue({"sealed_test", "score"} <= set(report["missing"]))
        self.assertRaises(ValueError, ob.inspect, self.p, scope="typo")

    def test_reviewed_scale_requires_current_calibration_and_no_leak(self):
        receipt = self.f.review(scope="scale", paths=["panel", "grader.py", "development"])
        self.assertTrue(receipt.is_file())
        report = ev.verdict(self.p, "scale", "paper")
        self.assertTrue(report["verified"], report["hard_failures"])
        self.assertFalse(ev.release_checks(self.p, "scale", "paper"))
        self.assertFalse(ev.verdict(self.p, "submission", "paper")["verified"])
        (self.d / "CALIBRATION_SOURCE.json").unlink()
        report = ev.verdict(self.p, "scale", "paper")
        self.assertFalse(report["verified"])
        self.assertEqual(report["checks"]["harness_lock"]["status"], "fail")
        self.assertEqual(report["checks"]["skeptic_audit"]["status"], "fail")

    def test_scale_does_not_excuse_unregistered_or_precomputed_results(self):
        (self.p / "observations").write_text("undisclosed final predictions")
        self.assertIn("sealed_test", ob.inspect(self.p, scope="scale")["missing"])
        (self.p / "observations").unlink()
        (self.d / "SEALED_TEST_VAULT.json").unlink()
        self.assertIn("sealed_test", ob.inspect(self.p, scope="scale")["missing"])
        vault.sealed_test_register(self.p, "other", self.p / "development")
        self.assertIn("sealed_test", ob.inspect(self.p, scope="scale")["missing"])

    def test_prior_access_requires_full_replay_and_never_accepts_a_second_peek(self):
        vault.sealed_test_access(self.p, "evaluation", "first fixture measurement")
        self.assertIn("score", ob.inspect(self.p, scope="scale")["missing"])
        vault.sealed_test_access(self.p, "evaluation", "unexpected second access")
        self.assertIn("sealed_test", ob.inspect(self.p, scope="scale")["missing"])

    def test_locked_inputs_and_development_certificates_stay_mandatory(self):
        (self.p / "grader.py").write_text("pass")
        decision = ev.verdict(self.p, "scale", preflight=True)
        self.assertFalse(decision["verified"])
        self.assertTrue(
            {"eval_lock", "eval_mutate"} <= set(decision["checks"]["obligations"]["missing"])
        )

    def test_prompted_trainable_still_needs_every_prerun_assay(self):
        root = self.p.parent / "train"
        root.mkdir()
        training_case.prepare(root, [], prompted=True)
        keep = {
            "eval_mutate",
            "split_audit",
            "ceiling_probe",
            "template_shift",
            "eq_check",
            "grad_check",
        }
        before_run(root, keep)
        for name in ("predicted", "reference", "trace.json", "interventions.json", "pairs.json"):
            (root / name).unlink()
        vault.sealed_test_register(root, "test", root / "gold")
        result = ob.inspect(root, scope="scale")
        self.assertEqual(result["missing"], [], result)
        self.assertTrue(
            {"traincheck", "score", "results", "metamorphic", "stats_check"}
            <= set(result["deferred"]["primary"])
        )
        path = root / ".atlas-autopilot/DL_LEAN_CERTIFICATES.json"
        certs = read(path)
        for kind in sorted(keep):
            with self.subTest(kind=kind):
                rows = [r for r in certs["certificates"] if r["name"] != kind]
                ev.atomic(path, dict(certs, certificates=rows))
                self.assertIn(kind, ob.inspect(root, scope="scale")["missing"])


class BatchDrift(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "model.py").write_text("pass")

    def run_effect(self, gold, own, batch, *, off=None, metric="exact"):
        root = self.root
        v = dict(
            method="inference",
            scorer=metric,
            parser="native",
            unit_key="id",
            panel="gold",
            predictions="own",
            mechanism=False,
            implementation="model.py",
        )
        panel = dict(verification=v, unit="percent", direction="higher")

        def write(name, rows):
            (root / name).write_text(
                "".join(json.dumps(dict(id=i, **r)) + "\n" for i, r in enumerate(rows))
            )

        write("gold", [dict(label="yes", weight=w) for w in gold])
        for name, values in (
            ("own", own),
            ("batch", batch),
            ("native", own),
            ("off", own if off is None else off),
        ):
            write(
                name,
                [
                    dict(prediction="yes" if x else "no") if metric == "exact" else dict(value=x)
                    for x in values
                ],
            )
        data = ob.interventions(root, panel, {k: k for k in ("native", "off", "batch")})
        path = root / "effect.json"
        ev.atomic(path, data)
        return data, checks.run_metamorphic_check(path)["status"]

    def test_one_in_four_thousand_is_not_one_hundred_points(self):
        x, result = self.run_effect([1] * 4000, [1] * 4000, [0] + [1] * 3999)
        self.assertAlmostEqual(x["batch_invariance_max_diff_pp"], 0.025)
        self.assertEqual(result, "pass")
        self.assertEqual(x["batch_changes"]["decreased"], 1)

    def test_locked_weights_limit_and_sign(self):
        for weight, result in ((2, "pass"), (3, "pass"), (4, "fail")):
            with self.subTest(weight=weight):
                x, status = self.run_effect([weight, 1000 - weight], [0, 1], [1, 1])
                self.assertAlmostEqual(x["batch_invariance_max_diff_pp"], weight / 10)
                self.assertEqual(status, result)

    def test_offsets_are_visible_and_off_switch_remains_pointwise(self):
        x, status = self.run_effect([1, 1], [0, 1], [1, 0], off=[1, 0])
        self.assertEqual(x["batch_invariance_max_diff_pp"], 0)
        self.assertEqual(x["batch_changes"], dict(increased=1, decreased=1, max_item_diff=1))
        self.assertEqual(x["off_switch_max_diff"], 1)
        self.assertEqual(status, "fail")

    def test_fractional_panel_and_missing_ids(self):
        x, status = self.run_effect([1, 3], [0.5, 0.7], [0.49, 0.7], metric="mean")
        self.assertAlmostEqual(x["batch_invariance_max_diff_pp"], 0.25)
        self.assertEqual(status, "pass")
        _, boundary = self.run_effect([1], [0.5], [0.497], metric="mean")
        self.assertEqual(boundary, "pass")
        _, above = self.run_effect([1], [0.5], [0.49699999], metric="mean")
        self.assertEqual(above, "fail")
        with self.assertRaises(ValueError):
            self.run_effect([1, 3], [0, 1], [1])
