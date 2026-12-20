"""Real CPU SGD smoke tests. No external models or datasets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from atlas_dl_lean import (
    evidence as ev,
    training,
    truth_check as tc,
    obligations,
    checks_l1_l2 as checks,
)
from atlas_dl_lean.tests import training_case


class OptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = checks._try_import_torch()
        if not cls.torch:
            raise unittest.SkipTest("install the torch extra for the SGD integration")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Path(temp.name)
        self.model = self.torch.nn.Linear(1, 1, device="cpu")
        with self.torch.no_grad():
            self.model.weight.fill_(1.0)
            self.model.bias.zero_()
        self.model.bias.requires_grad_(False)

    def run_trace(self, *, fault="", project=None):
        torch, model = self.torch, self.model
        if fault == "disconnected":
            model.unused = torch.nn.Parameter(torch.ones(1))
        trace = training.OptimizerTrace(model, project=project)
        opt = torch.optim.SGD(model.parameters(), lr=0.0 if fault == "disabled" else 0.1)
        for i in range(3):
            opt.zero_grad(set_to_none=True)
            loss = model(torch.tensor([[1.0]])).square().mean()
            loss.backward()
            with trace.step(loss):
                opt.step()
                if fault == "frozen_drift" and i == 1:
                    with torch.no_grad():
                        model.bias.add_(0.01)
        return trace

    def test_loss_gradient_and_update(self):
        report = self.run_trace().report()
        self.assertEqual([r["step"] for r in report["steps"]], [1, 2, 3])
        for i, row in enumerate(report["steps"]):
            self.assertAlmostEqual(row["main_loss"], 0.8 ** (2 * i), places=6)
            self.assertAlmostEqual(row["grad_norm"], 2 * 0.8**i, places=6)
            self.assertEqual(row["trainable_params_changed_count"], 1)
            self.assertEqual(row["frozen_params_max_delta"], 0.0)
        ev.atomic(self.p / "steps.json", report)
        self.assertEqual(checks.run_traincheck(self.p / "steps.json")["status"], "pass")

    def test_dead_updates_disconnected_and_frozen_drift(self):
        for fault, needle in (
            ("disabled", "DEAD_OPTIMIZER"),
            ("frozen_drift", "FROZEN_WEIGHT_CORRUPTION"),
            ("disconnected", "DISCONNECTED_PARAMETERS"),
        ):
            with self.subTest(fault=fault):
                report = self.run_trace(fault=fault).report()
                ev.atomic(self.p / "steps.json", report)
                result = checks.run_traincheck(self.p / "steps.json")
                self.assertEqual(result["status"], "fail")
                self.assertIn(needle, str(result["failures"]))

    def test_replay_after_binding_to_predictions(self):
        base = dict(track="R1", metric_name="R1", direction="higher", eval_panel_id="official")
        arms = [
            dict(base, role=role, arm_id=key, score=score)
            for role, key, score in (
                ("candidate", "adapter", 0.84),
                ("native", "frozen", 0.70),
                ("rival", "rival", 0.80),
            )
        ]
        training_case.prepare(self.p, arms)
        target = self.p / "trace.json"
        trace = self.run_trace(project=self.p)
        with self.assertRaises(FileExistsError):
            trace.save()
        target.rename(self.p / "old-trace.json")
        self.assertEqual(trace.save(), target)
        self.assertTrue(tc.certify(self.p, "traincheck", [target.name])["certified"])
        self.assertEqual(obligations.inspect(self.p)["missing"], [])
        (self.p / "method.py").write_text("def method(x): return x\n")
        with self.assertRaisesRegex(ValueError, "implementation changed"):
            trace.save()

    def test_snapshot_limits_and_interrupted_step(self):
        with self.assertRaisesRegex(ValueError, "CPU"):
            training.OptimizerTrace(self.model, max_snapshot_bytes=1)
        trace = training.OptimizerTrace(self.model)
        with self.assertRaises(RuntimeError):
            with trace.step(self.torch.tensor(1.0)):
                raise RuntimeError("interrupted")
        with self.assertRaises(ValueError):
            trace.report()

    def test_nonzero_gradients_omitted_from_optimizer(self):
        torch, model = self.torch, self.model
        model.bias.requires_grad_(True)
        opt = torch.optim.SGD([model.weight], lr=0.1)
        trace = training.OptimizerTrace(model)
        for i in range(3):
            model.zero_grad(set_to_none=True)
            loss = model(torch.tensor([[1.0]])).square().mean()
            loss.backward()
            with trace.step(loss):
                opt.step()
        doc = trace.report()
        self.assertEqual(doc["trainable_names"], ["bias", "weight"])
        self.assertEqual(doc["steps"][0]["nonzero_grad_indices"], [0, 1])
        self.assertEqual(doc["steps"][0]["updated_indices"], [1])
        ev.atomic(self.p / "trace.json", doc)
        result = checks.run_traincheck(self.p / "trace.json")
        self.assertEqual(result["status"], "fail")
        self.assertIn("PARTIAL_OPTIMIZER", str(result["failures"]))
        doc["steps"][0]["updated_indices"].append(1)
        self.assertEqual(trace.report()["steps"][0]["updated_indices"], [1])
        ev.atomic(self.p / "trace.json", doc)
        with self.assertRaises(ValueError):
            checks.run_traincheck(self.p / "trace.json")

    def test_nonfinite_observation_cannot_be_omitted_from_prefix(self):
        trace = training.OptimizerTrace(self.model)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            with trace.step(self.torch.tensor(float("nan"))):
                self.fail("must not step")
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with trace.step(self.torch.tensor(1.0)):
                self.fail("broken trace resumed")
