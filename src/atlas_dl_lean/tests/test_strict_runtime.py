"""Positive and negative controls for the verifier, independent of the release adapter."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import contextlib
import io
import json
import math
import unittest

from atlas_dl_lean import (
    checks_l1_l2 as l1,
    checks_l3_l4 as l3,
    cli,
    evidence as ev,
    temporal,
    truth_check as truth,
)


class StrictRuntime(unittest.TestCase):
    def test_standalone_review_inboxes_are_explicit(self):
        import os
        from unittest.mock import patch
        from atlas_dl_lean import review_events as review

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            platform = Path(tmp).resolve()
            expected = tuple(
                platform / ".runtime/webapp" / d for d in ("atlas-agents", "codex-bridge")
            )
            with patch.object(
                review, "__file__", str(platform / "src/atlas_dl_lean/review_events.py")
            ):
                with self.assertRaisesRegex(ValueError, "trusted ATLAS_PLATFORM_ROOT"):
                    review.receipt_roots()
                with patch.dict(os.environ, ATLAS_PLATFORM_ROOT="relative"):
                    with self.assertRaisesRegex(ValueError, "absolute"):
                        review.receipt_roots()
                with patch.dict(os.environ, ATLAS_PLATFORM_ROOT=str(platform)):
                    self.assertEqual(review.receipt_roots(), expected)
                with patch.dict(os.environ, ATLAS_AGENTS_DIR=str(platform)):
                    with self.assertRaisesRegex(ValueError, "both inboxes"):
                        review.receipt_roots()
            with patch.object(
                review, "__file__", str(platform / "tools/atlas_dl_lean/review_events.py")
            ):
                self.assertEqual(review.receipt_roots(), expected)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Path(temp.name)

    def write(self, file, data):
        path = self.p / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return path

    def lines(self, name, rows):
        return self.write(name, "".join(json.dumps(r) + "\n" for r in rows))

    def certificate(self, name, paths):
        output = ev.recompute(name, paths)
        self.assertEqual(output["status"], "pass", output)
        path = self.write(name + ".json", output)
        truth.record_certificate(
            self.p,
            name,
            ev.REGISTRY[name][0],
            "pass",
            "",
            path.name,
            [str(k.relative_to(self.p)) for k in paths],
        )
        self.assertEqual(ev.certificates(self.p)["status"], "pass")
        return output

    def test_help_and_registry(self):
        for args in (["--help"], ["stats-check", "--help"]):
            with (
                self.assertRaises(SystemExit) as ctx,
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                cli.main(args)
            self.assertEqual(ctx.exception.code, 0)
            self.assertIn("95%", out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main(["registry"])
        self.assertTrue(
            {"temporal_mr", "eq_check", "grad_check", "parser_check"}
            <= json.loads(out.getvalue())["checks"].keys()
        )

    def test_hidden_and_private_paths(self):
        path = self.write("experiments/example_single_token/src/measure.py", "pass")
        self.assertEqual(ev.local(self.p, path), path)
        # Only strings, never real sensitive files.
        for name in (
            "auth.json",
            "secret.json",
            "api_token.txt",
            "single_token.json",
            "single_token/token.json",
            "x/single_token/api_key.py",
            "credentials/x",
            "x/.hidden",
            "tests/.env",
            "id_rsa",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "private or hidden"):
                ev.local(self.p, name)

    def test_alternate_parity_and_manual_cases(self):
        def f(x):
            return x * 2

        def g(x):
            return x * 2 + x.shape[-1] % 2

        result = l1.run_eq_check(f, g, shapes=[[2, 4]], backend="numpy", n_trials=6)
        self.assertEqual([r["status"] for r in result["cases"]], ["pass", "fail"])
        self.assertEqual(result["cases"][1]["shapes"], [[2, 5]])
        self.assertEqual(result["status"], "fail")
        self.assertEqual(
            l1.run_eq_check(
                f, f, shapes=[[2, 4]], shape_cases=[[[1, 1]]], backend="numpy", n_trials=6
            )["status"],
            "pass",
        )
        self.assertEqual(
            l1.run_eq_check(f, f, shapes=[[2, 256]], backend="numpy")["status"], "warn"
        )

    def test_elementwise_tolerance_and_live_view(self):
        import numpy as np

        def ref(x):
            return np.array([1e9, 0.0])

        def bad(x):
            return np.array([1e9, 1.0])

        self.assertEqual(
            l1.run_eq_check(ref, bad, shapes=[[2, 2]], backend="numpy")["status"], "fail"
        )
        self.assertEqual(
            l1.run_grad_check(
                lambda x: x[:, 1:], input_shape=[2, 3], masked_slices=[0], backend="numpy"
            )["status"],
            "pass",
        )
        self.assertEqual(
            l1.run_grad_check(lambda x: x, input_shape=[2, 3], masked_slices=[0], backend="numpy")[
                "status"
            ],
            "fail",
        )

    def test_torch_forward_backward_and_mask(self):
        if not l1._try_import_torch():
            self.skipTest("torch extra absent; also run in the CPU torch environment")
        import torch

        def f(x):
            return x * x

        def wrong(x):
            return x.detach() * x

        for func, expected in [(f, "pass"), (wrong, "fail"), (lambda x: f(x).detach(), "fail")]:
            with self.subTest(expected=expected):
                out = l1.run_eq_check(f, func, shapes=[[2, 4]], backend="torch", n_trials=6)
                self.assertEqual(out["status"], expected, out)
        for func, expected in [
            (lambda x: x[:, 1:], "pass"),
            (lambda x: x, "fail"),
            (lambda x: x.detach(), "fail"),
        ]:
            result = l1.run_grad_check(func, input_shape=[2, 4], masked_slices=[0], backend="torch")
            self.assertEqual(result["status"], expected, result)
        x = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(f, (x,)))
        self.assertFalse(torch.autograd.gradcheck(wrong, (x,), raise_exception=False))

    def test_trajectory_is_mandatory_and_ordered(self):
        step = dict(
            grad_norm=2,
            main_loss=3.0,
            trainable_params_changed_count=1,
            frozen_params_max_delta=0.0,
        )
        rows = [dict(step, step=i) for i in range(1, 5)]
        path = self.write("trace.json", step)
        self.assertEqual(l1.run_traincheck(path)["status"], "warn")
        for malformed in (rows[:2], [rows[0], rows[2], rows[3]], [*rows, rows[-1]]):
            with self.assertRaises(ValueError):
                l1.run_traincheck(self.write("trace.json", dict(steps=malformed)))
        for extra in (
            dict(grad_norm=0.0),
            dict(frozen_params_max_delta=1.0),
            dict(trainable_params_changed_count=0),
        ):
            broken = [*rows[:2], dict(rows[2], **extra), rows[3]]
            result = l1.run_traincheck(self.write("trace.json", dict(steps=broken)))
            self.assertIn("step 3", str(result["failures"]))
        self.certificate("traincheck", [self.write("trace.json", dict(steps=rows))])

    def test_known_labels_and_ambiguous_negative(self):
        for label, parser, expected in (
            ("correct", lambda s: {"yes": "yes", "no": "no"}.get(s.lower().strip()), "pass"),
            ("inverted", lambda s: {"yes": "no", "no": "yes"}.get(s.lower().strip()), "fail"),
            ("silent no", lambda s: s.strip().lower() == "yes", "fail"),
            (
                "bad repetition",
                lambda s: {"yes": "yes", "no": "no"}.get(
                    s.strip().lower(), "yes" if s.startswith("sticker") else None
                ),
                "fail",
            ),
        ):
            with self.subTest(case=label):
                self.assertEqual(l1.run_eval_mutate(parser)["status"], expected)
        self.assertEqual(
            l1.run_eval_mutate(scan_files=[str(self.p / "missing.py")])["status"], "fail"
        )
        self.assertEqual(l1.run_eval_mutate(scan_dir=str(self.p))["status"], "fail")

    def test_bounded_native_replay_and_source_drift(self):
        spec = self.write(
            "spec.json", dict(reference="reference", function="method", shapes=[[2, 4]])
        )
        ref = self.write("ref.py", "def reference(x): return (x + 1) * 2\n")
        imp = self.write("impl.py", "def method(x): return x * 2 + 2\n")
        self.certificate("eq_check", [spec, ref, imp])
        self.certificate(
            "grad_check", [self.write("g.json", dict(function="method", shapes=[[2, 4]])), imp]
        )
        parser = self.write(
            "parser.py", 'def classify(s): return {"yes":"yes", "no":"no"}.get(s.strip().lower())\n'
        )
        self.certificate(
            "parser_check", [self.write("p.json", dict(function="classify", mode="yesno")), parser]
        )
        imp.write_text("def method(x): return x * 2 + 2 + x.shape[-1] % 2\n")
        self.assertEqual(ev.certificates(self.p)["status"], "fail")
        self.assertEqual(ev.recompute("eq_check", [spec, ref, imp])["status"], "fail")
        imp.write_text("print('unexpected import')\ndef method(x): return 2*x+2\n")
        with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()) as seen:
            ev.recompute("eq_check", [spec, ref, imp])
        self.assertEqual(seen.getvalue(), "")

    def test_source_aliases_and_additive_group_keys(self):
        def audit(a, b, **kw):
            return l3.run_split_audit(
                self.write("dev.json", [a]), self.write("test.json", [b]), **kw
            )

        a = dict(id=1, source_video="abc", family="p")
        for b in (
            dict(id=2, source_video="abc"),
            dict(id=2, parent_video_id="abc"),
            dict(id=2, video_id="abc"),
            dict(id=2),
            dict(id=2, source_video=""),
        ):
            self.assertEqual(audit(a, b)["status"], "fail")
        b = dict(id=1, source_video="def", family="q")
        self.assertEqual(audit(a, b, group_keys=["family"])["status"], "fail")
        self.assertEqual(audit(a, dict(b, id=3), group_keys=["family"])["status"], "pass")
        self.assertEqual(
            audit(dict(id="a", vid="abcdefghijk_0_150"), dict(id="b", vid="abcdefghijk_150_300"))[
                "status"
            ],
            "fail",
        )
        self.assertEqual(audit(dict(id="a"), dict(id="b"), check_dhash=True)["status"], "fail")

    def test_stats_does_not_promise_significance(self):
        pairs = [dict(id=i, cluster_id=i, ours=1.0, base=0.0) for i in range(2)]

        def calc(values):
            return l3.run_stats_check(
                self.write("test.json", dict(comparisons=[dict(name="A", items=values)]))
            )

        result = calc(pairs)
        self.assertTrue(result["comparisons"][0]["ci95_excludes_zero"])
        self.assertFalse(result["all_significant"])
        for altered in (
            [dict(x, source_video="same") for x in pairs],
            [*pairs, pairs[0]],
            [pairs[0], dict(pairs[1], cluster_id="0")],
        ):
            with self.assertRaises(ValueError):
                calc(altered)

    def test_temporal_hand_computed(self):
        panel = self.lines(
            "truth.jsonl",
            [
                dict(qid=1, vid="a", relevant_windows=[[0, 2], [5, 7]]),
                dict(qid=2, vid="b", relevant_windows=[[0, 1]]),
            ],
        )
        # R1=0: wrong first prediction. AP hits at ranks 1 and 3 after sorting
        # by score (duplicate hits count once), query 2 is an explicit miss.
        preds = self.lines(
            "output.jsonl",
            [
                dict(qid=2, vid="b", pred_relevant_windows=[]),
                dict(
                    qid=1,
                    vid="a",
                    pred_relevant_windows=[[2, 4, 0.1], [0, 2, 0.9], [0, 2, 0.8], [5, 7, 0.6]],
                ),
            ],
        )
        out = self.certificate("temporal_mr", [panel, preds])
        self.assertEqual((out["n"], out["invalid"]), (2, 1))
        self.assertAlmostEqual(out["metrics"]["mAP"], (1 + 2 / 3) / 4)
        self.assertEqual(out["metrics"]["R1@0.5"], 0.0)
        self.assertEqual(temporal.tiou([0, 2], [2, 4]), 0.0)
        self.assertEqual(temporal.tiou([0, 2], [1, 2]), 0.5)
        self.assertAlmostEqual(temporal.tiou([0, 2], [1, 3]), 1 / 3)

    def test_temporal_limits_and_invalid_inputs(self):
        p = self.lines("ref.jsonl", [dict(qid=1, vid="a", relevant_windows=[[0, 2]])])
        sample = dict(qid=1, vid="a", pred_relevant_windows=[[0, 1, 0.2]])

        def score(rows):
            return temporal.score(p, self.lines("output.jsonl", rows))["metrics"]

        self.assertEqual(score([sample])["R1@0.5"], 1)
        self.assertEqual(score([sample])["R1@0.55"], 0)
        self.assertEqual(
            score([dict(sample, pred_relevant_windows=[[2, 4, 0.2]] * 10 + [[0, 2, 1]])])["mAP"], 0
        )
        for rows in (
            [sample, sample],
            [],
            [dict(sample, vid="b")],
            [dict(sample, qid="1")],
            [dict(sample, pred_relevant_windows=[[1, 1, 1]])],
            [dict(sample, pred_relevant_windows=[[1, 2, math.nan]])],
        ):
            with self.assertRaises(ValueError):
                score(rows)

    def test_scan_discovers_local_scripts_next_to_dependencies_and_checks_explicit_paths(self):
        folder = self.p / "tmp" / "cpu"
        for name in ("METADATA", "RECORD"):
            self.write("tmp/cpu/lib-1.0.dist-info/" + name, "package metadata")
        third = self.write("tmp/cpu/lib/synthetic.py", "return False\n")
        self.write("tmp/cpu/site-packages/pkg/a.py", "break\n")
        for i in range(402):
            self.write(f"tmp/cpu/work/sample{i}.py", "x = 1\n")
        self.write("tmp/cpu/zzz-1.0.dist-info/empty.txt", "unrelated")
        self.write("tmp/cpu/zzz/local.py", "return 1\n")
        result = l1.scan_scripts_static(self.p)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["files_scanned"], 403)
        self.assertEqual(result["discovery_skipped"]["dependency_directories"], 3)
        self.assertEqual(
            [Path(x["file"]).name for x in result["findings"] if x["severity"] == "fail"],
            ["local.py"],
        )
        self.assertEqual(l1.scan_scripts_static(files=[third])["status"], "fail")
        self.assertEqual(l1.scan_scripts_static(files=[])["status"], "fail")
        self.assertEqual(l1.scan_scripts_static(folder / "absent")["status"], "fail")
        alias = folder / "copy.py"
        alias.hardlink_to(folder / "work/sample0.py")
        self.assertEqual(l1.scan_scripts_static(files=[alias])["status"], "fail")

    def test_inventory_requires_justification_and_preserves_all_broken_links(self):
        from atlas_dl_lean.inventory import inventory

        board = ".atlas-autopilot/RESULTS_BOARD.json"
        manifest = ".atlas-autopilot/OMISSION_MANIFEST.json"
        example = self.write("experiments/round1/metrics.json", {"accuracy": 0.8})
        entry = {
            "metric_source": "experiments/round1/metrics.json#accuracy",
            "artifact_sha256": ev.digest(example),
        }
        self.write(board, {"arms": [entry]})
        self.lines("experiments/round1/predictions.jsonl", [dict(qid=1, score=0.9)])
        self.write("outputs/eval.json", dict(status="failed", accuracy=0))
        self.lines("logs/steps.jsonl", [dict(step=1, metrics=dict(accuracy=0.6))])
        self.assertEqual(inventory(self.p)["status"], "pass")
        path = "logs/other.jsonl"
        result = self.lines(
            path, [dict(step=2, status="running"), dict(status="completed", accuracy=0.1)]
        )
        self.write(
            board,
            {
                "arms": [
                    entry,
                    {},
                    dict(metric_source="gone.json#x"),
                    dict(entry, artifact_sha256="0" * 64),
                ]
            },
        )
        self.write(manifest, dict(omissions=[dict(path=path, reason="debug only")]))
        found = inventory(self.p)
        self.assertEqual(found["status"], "fail")
        self.assertEqual(found["broken_board_rows"], 3)
        self.assertEqual(found["omissions_needing_hash"], 1)
        self.assertEqual(found["sample_unaccounted"], [path])
        self.write(board, {"arms": [entry]})
        self.write(
            manifest,
            dict(omissions=[dict(path=path, reason="debug only", sha256=ev.digest(result))]),
        )
        self.assertEqual(inventory(self.p)["status"], "pass")
        self.lines(path, [dict(status="completed", accuracy=0.2)])
        self.assertEqual(inventory(self.p)["status"], "fail")
        self.write("outputs/trial.json", dict(metrics=dict(accuracy=0.3)))
        self.assertEqual(inventory(self.p)["unaccounted_count"], 2)

    def test_inventory_large_or_unknown_coverage(self):
        from atlas_dl_lean.inventory import inventory
        from unittest.mock import patch

        logged = self.write("results/measured.json", dict(score=1))
        row = dict(metric_source="results/measured.json#score", artifact_sha256=ev.digest(logged))
        self.write(".atlas-autopilot/RESULTS_BOARD.json", dict(arms=[row]))
        self.write("results/trial.json", dict(score=0))
        with patch("atlas_dl_lean.inventory._MAX_JSON", 4):
            report = inventory(self.p)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["skipped"]["unreadable_or_large"], 1)
        self.assertEqual(report["board_files"], 1)
        self.write("results/trial.json", '{"score":1,"score":2}')
        self.assertEqual(inventory(self.p)["status"], "fail")

    def test_rfc6901_metric_references_do_not_split_decimal_arm_ids(self):
        from atlas_dl_lean.documents import metric_pointer, metric_parts
        from atlas_dl_lean import history

        ident = "ParamMute-Static_0.3/dev"
        file = self.write(
            "scores.json",
            {
                "arms": {ident: {"面板#%": {"~1": [{"a.b": 0.45}]}}},
                "simple": [{"x": 0.74}],
                "": {"": 3},
            },
        )

        def metric(key, score=0.45):
            return dict(
                metric_source="scores.json#" + key, artifact_sha256=ev.digest(file), score=score
            )

        pointer = metric_pointer("arms", ident, "面板#%", "~1", 0, "a.b")
        self.assertIn("0.3~1dev", pointer)
        self.assertIn("%23%25/~01/0/a.b", pointer)
        self.assertEqual(ev.metric(self.p, metric(pointer))[2], 0.45)
        self.assertEqual(metric_parts("$.simple[0].x"), metric_parts("/simple/0/x"))
        self.assertEqual(ev.metric(self.p, metric("//", 3))[2], 3)
        self.assertEqual(ev.metric(self.p, metric("simple[0].x", 0.74))[2], 0.74)
        for bad in (
            "simple[-1].x",
            "/simple/01/x",
            "/simple/-1/x",
            "/simple/0/missing",
            "/simple/-/x",
            "/simple/0/x/0",
            "/simple/%GG/x",
            "/simple/%FF/x",
            "/~2",
            "/simple/0/x~",
            "/simple/0/#x",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ev.metric(self.p, metric(bad, 0.74))
        self.write(
            ".atlas-autopilot/RESULTS_BOARD.json",
            dict(
                arms=[
                    dict(metric(pointer), arm_id="tag", role="candidate", n_samples=1),
                    dict(metric("/simple/0/x", 0.45), arm_id="other", role="rival"),
                ]
            ),
        )
        report = history.audit([self.p], repair_plan=True)["projects"][0]
        self.assertEqual(
            report["repair_plan"]["board"]["rows_one_based"], dict(unverifiable_raw_metric=[2])
        )

    def test_repair_plan_distinguishes_missing_measurements_and_intervals(self):
        from atlas_dl_lean import history

        source = self.write("m.json", dict(score=0.7))
        complete = dict(
            arm_id="main",
            role="candidate",
            metric_source="m.json#score",
            artifact_sha256=ev.digest(source),
            n_samples=30,
            score=0.7,
        )
        self.write(
            ".atlas-autopilot/RESULTS_BOARD.json",
            dict(
                arms=[
                    complete,
                    dict(arm_id="other", role="candidate", n_samples=35),
                    dict(complete, arm_id="small", n_samples=29),
                    dict(complete, arm_id="base", role="native"),
                ]
            ),
        )
        check = history.audit([self.p], repair_plan=True)["projects"][0]["repair_plan"]
        self.assertEqual(check["board"]["missing_candidate_ci"], [1, 2])
        self.assertEqual(check["board"]["rows_one_based"], dict(missing_metric_source=[2]))
        self.assertEqual(check["board"]["issue_count"], 1)

    def test_repair_plan_is_private_positional_bound_and_readonly(self):
        from atlas_dl_lean import history

        p = self.write("unpublished_trial.json", dict(metric=0.8))
        arm = dict(
            metric_source=p.name + "#metric",
            artifact_sha256=ev.digest(p),
            score=0.8,
            arm_id="not_exportable",
        )
        rows = [
            arm,
            {},
            dict(arm, score=0.1),
            dict(arm, artifact_sha256="0" * 64),
            dict(arm, metric_source="gone#k"),
            dict(arm, artifact_sha256=None),
            dict(arm, metric_source=p.name),
        ]
        by_reason = dict(
            missing_metric_source=[2],
            unverifiable_raw_metric=[3],
            sha256_mismatch=[4],
            unavailable_or_indirect_source=[5],
            missing_sha256=[6],
            invalid_metric_source=[7],
        )
        for inputs in (rows, {str(i): row for i, row in enumerate(rows)}):
            board = self.write(".atlas-autopilot/RESULTS_BOARD.json", dict(arms=inputs))
            before = ev.digest(board)
            self.assertNotIn("repair_plan", history.audit([self.p])["projects"][0])
            with contextlib.redirect_stdout(io.StringIO()) as output:
                code = cli.main(["audit-history", "--repair-plan", "--project", str(self.p)])
            self.assertEqual(code, 2)
            raw = output.getvalue()
            self.assertNotIn("not_exportable", raw)
            self.assertNotIn(p.name, raw)
            report = json.loads(raw)
            self.assertFalse(report["resource_grant"] or report["verified"])
            plan = report["projects"][0]["repair_plan"]
            self.assertIn("results_board", {row["check"] for row in plan["steps"]})
            self.assertEqual(
                plan["board"], dict(sha256=before, count=7, issue_count=6, rows_one_based=by_reason)
            )
            self.assertEqual(ev.digest(board), before)
        self.write(".atlas-autopilot/RESULTS_BOARD.json", '{"arms":[],"arms":[]}')
        case = history.audit([self.p], repair_plan=True)["projects"][0]
        self.assertIn("project_evidence", case["blockers"])
        self.assertIn("error", case["repair_plan"])

    def test_workspace_diagnostics_never_treat_absence_as_a_pass(self):
        from atlas_dl_lean import history

        for group in ("blank", "partial", "linked"):
            self.write(group + "/AGENTS.md", "Project")
            self.write(group + "/EXPERIMENT_INDEX.json", {})
        (self.p / "linked/.atlas-autopilot").symlink_to(self.p / "blank", target_is_directory=True)
        (self.p / "other").symlink_to(self.p / "partial", target_is_directory=True)
        sample = self.write("partial/evaluator.py", "def measure(): return 4\n")
        self.write(
            "partial/.atlas-autopilot/EVAL_LOCK.json",
            dict(files={"evaluator.py": ev.digest(sample)}),
        )
        self.write("unregistered/AGENTS.md", "unregistered")
        names = history.discover(self.p)
        self.assertEqual([p.name for p in names], ["blank", "linked", "partial"])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = cli.main(["audit-history", "--workspace", str(self.p)])
        result = json.loads(output.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(result["states"], dict(no_records=1, incomplete=1, unreadable=1))
        self.assertFalse(result["verified"] or result["resource_grant"])
        self.assertEqual(result["projects"][2]["checks"]["eval_lock"], "pass")
        self.assertNotIn(str(self.p), output.getvalue())
        self.assertFalse((self.p / "blank/.atlas-autopilot").exists())
        sample.write_text("def measure(): return 3\n")
        self.assertEqual(history.audit(names)["projects"][2]["checks"]["eval_lock"], "fail")
        with self.assertRaises(ValueError):
            history.audit([])

    def test_mr_range_endpoints_and_no_denominator(self):
        gold = self.lines(
            "segments", [dict(qid=0, duration=60, relevant_windows=[[0, 10], [10, 40], [10, 41]])]
        )
        pred = self.lines(
            "candidate", [dict(qid=0, pred_relevant_windows=[[0, 10, 0.5], [0, 70, 0.7]])]
        )
        r = temporal.score(gold, pred)
        self.assertEqual(r["queries_outside_duration"], 1)
        self.assertEqual(
            {k: t["n"] for k, t in r["ranges"].items()}, dict(short=1, middle=1, long=1)
        )
        self.assertEqual(r["ranges"]["short"]["metrics"]["R1@0.5"], 1)
        self.assertEqual(r["ranges"]["middle"]["metrics"]["R1@0.5"], 0)
        self.lines("segments", [dict(qid=0, relevant_windows=[[0, 1]])])
        self.assertIsNone(temporal.score(gold, pred)["ranges"]["long"]["metrics"])
        for windows in ([[0, 1], [0, 1]], [[0, 11]]):
            self.lines("segments", [dict(qid=0, duration=10, relevant_windows=windows)])
            with self.assertRaises(ValueError):
                temporal.score(gold, pred)

    def test_saliency_ties_padding_and_bad_votes(self):
        ref = dict(
            qid=4,
            duration=6,
            vid="x",
            relevant_clip_ids=[0, 2],
            saliency_scores=[[4, 0, 0], [2, 2, 2]],
        )
        item = dict(qid=4, vid="x", pred_saliency_scores=[-1, -1])
        gold = self.lines("clips.jsonl", [ref])
        pred = self.lines("y.jsonl", [item])
        out = self.certificate("temporal_hl", [gold, pred])
        self.assertEqual(out["padded_queries"], 1)
        self.assertEqual(out["metrics"]["HL-min-VeryGood-Hit1"], 1)
        self.assertAlmostEqual(out["metrics"]["HL-min-VeryGood-mAP"], 1 / 9)
        for patch in (
            dict(saliency_scores=[[True, 0, 0], [2, 2, 2]]),
            dict(relevant_clip_ids=[2, 2]),
            dict(relevant_clip_ids=[-1, 2]),
            dict(relevant_clip_ids=[0, 3]),
            dict(duration=0),
            dict(saliency_scores=[[4, 2], [2, 2, 2]]),
            dict(saliency_scores=[[4, 5, 2], [1, 2, 3]]),
        ):
            with self.assertRaises(ValueError):
                temporal.score(self.lines("x", [dict(ref, **patch)]), pred, saliency=True)
        for scores in ([], [-1], [1, 2, 3, 4], [1, None, 2], [0, True, 1]):
            with self.assertRaises(ValueError):
                temporal.score(
                    gold, self.lines("y", [dict(item, pred_saliency_scores=scores)]), saliency=True
                )

    def test_weighted_sign_reversal_uses_the_locked_denominator(self):
        from atlas_dl_lean import obligations as ob

        panel = {
            "verification": dict(
                panel="panel",
                predictions="new",
                scorer="exact",
                unit_key="source",
                controls={"comparison": "old"},
            ),
            "eval_panel_id": "abc",
        }
        v = panel["verification"]
        data = [dict(id=i, source=i // 2, label="T", weight=9 if i == 0 else 1) for i in range(4)]
        self.lines("panel", data)
        self.lines("new", [dict(id=i, prediction="F" if i == 0 else "T") for i in range(4)])
        self.lines("old", [dict(id=i, prediction="T" if i == 0 else "F") for i in range(4)])
        score = ev.recompute("paired_exact", [self.p / k for k in ("panel", "new", "old")])
        self.assertEqual(
            (score["counts"]["win"], score["delta"], score["denominator"]), (3, -0.5, 12)
        )
        spec = ob.pairs(self.p, panel)
        ob.verify_pairs(self.p, v, panel, spec)
        stats = l3.run_stats_check(self.write("spec", spec))["comparisons"][0]
        self.assertEqual(stats["observed_diff"], score["delta"])
        self.assertEqual((stats["denominator"], stats["n_clusters"]), (12, 2))
        self.assertAlmostEqual(stats["max_cluster_share"], 10 / 12)
        self.assertEqual(stats["cluster_ci95"], [-0.8, 1])
        self.assertEqual(stats["p_raw"], 1)
        item = spec["comparisons"][0]["items"][0]
        item.pop("weight")
        with self.assertRaises(ValueError):
            ob.verify_pairs(self.p, v, panel, spec)
        for w in (True, -1, 0, None, "1"):
            item["weight"] = w
            with self.assertRaises(ValueError):
                l3.run_stats_check(self.write("spec", spec))
        self.lines("new", [dict(id=i, prediction="T", weight=1) for i in range(4)])
        with self.assertRaises(ValueError):
            ob.pairs(self.p, panel)

    def test_gsm_answer_extraction_and_declaration(self):
        from atlas_dl_lean import reference_panels as ref, obligations as ob

        for raw, pred in [
            ("#### -3.75", "-3.75"),
            ("#### 1,234 and #### 1", "1234"),
            ("only 1234", None),
            ("#### 4.", "4."),
            ("####3", None),
            ("", None),
        ]:
            self.assertEqual(ref.gsm_answer(raw), pred)
        row = dict(id=1, raw="#### 4", prediction="7")
        path = self.lines("mismatch", [row])
        for rule in ("native", "gsm8k"):
            with self.assertRaisesRegex(ValueError, "raw output"):
                ref.verify_gsm_answers(path, rule)
        v = ob.template("evaluation", "exact", "gsm8k")
        self.assertNotIn("parser_function", v)
        with self.assertRaisesRegex(ValueError, "raw output"):
            ob._verify_answers(self.p, v, [path.name])
        self.lines(path.name, [dict(row, prediction="4")])
        ob._verify_answers(self.p, v, [path.name])

    def test_known_panels_bind_actual_annotations_and_require_native_scoring(self):
        from atlas_dl_lean import reference_panels as ref
        from unittest.mock import patch

        gsm = "gsm8k-test"
        original = [
            dict(question="q1", answer="calculation #### 1,200"),
            dict(question="q2", answer="#### -4"),
        ]
        clean = [dict(question="q2", id=1, label="-4"), dict(question="q1", id=0, label="1200")]
        pin = ref.fingerprint(gsm, original)
        with (
            patch.dict(ref.PANELS, {gsm: (2, pin)}),
            patch.object(ref, "GSM_ORDER", ref.gsm_order(["q1", "q2"])),
        ):
            self.assertEqual(ref.check(gsm, self.lines("answers", clean))["status"], "pass")
            swapped = [dict(r, id=1 - r["id"]) for r in clean]
            with self.assertRaisesRegex(ValueError, "ID mismatch"):
                ref.check(gsm, self.lines("swapped", swapped))
            out = self.p / "prepared.jsonl"
            src = self.lines("original", original)
            self.assertEqual(ref.prepare_gsm("panel", src, out)["n"], 2)
            with self.assertRaises(FileExistsError):
                ref.prepare_gsm("panel", src, out)
            self.assertEqual(
                [json.loads(line) for line in out.read_text().splitlines()], clean[::-1]
            )
            raw = self.lines(
                "responses", [dict(id=1, raw="unanswered"), dict(id=0, raw="#### 1,200")]
            )
            prepared = self.p / "items"
            result = ref.prepare_gsm("answers", raw, prepared)
            self.assertEqual(result["sha256"], ev.digest(prepared))
            ref.verify_gsm_answers(prepared, "gsm8k")
            self.assertEqual(ev.recompute("single_exact", [out, prepared])["ours"], 0.5)
            with self.assertRaises(ValueError):
                ref.prepare_gsm(
                    "answers", self.lines("partial", [dict(id=1, raw="#### 0")]), self.p / "new"
                )
            for variant in (
                dict(label="4"),
                dict(aliases=["-4", "2"]),
                dict(question="q1"),
                dict(weight=2),
                dict(label="-0,04"),
            ):
                with self.assertRaises(ValueError):
                    ref.check(gsm, self.lines("changed", [dict(clean[0], **variant), clean[1]]))
        self.assertEqual(ref.identify("GSM8K", "test", "exact"), gsm)
        self.assertEqual(
            ref.identify("QVHighlights", "validation", "temporal_hl"), "qvhighlights-val-hl"
        )
        self.assertIsNone(ref.identify("QVHighlights", "training subset", "temporal_mr"))
        with self.assertRaises(ValueError):
            ref.identify("QVHighlights", "val", "mean")

    def test_native_multi_input_contractions_and_gradients(self):
        ref = self.write("reference.py", "import numpy as np\ndef f(x,w): return np.matmul(x,w)\n")
        impl = self.write("matrix.py", "def f(x,w): return (w.T @ x.T).T\n")
        shapes = [[2, 4], [4, 3]]
        eq = self.write("eq.json", dict(shapes=shapes, reference="f", function="f"))
        grad = self.write("grad.json", dict(shapes=shapes, function="f"))
        out = self.certificate("eq_check", [eq, ref, impl])
        self.assertEqual(out["cases"][1]["shapes"], [[2, 5], [5, 3]])
        self.assertEqual(len(self.certificate("grad_check", [grad, impl])["inputs"]), 2)
        self.write("matrix.py", "def f(x,w): return x\n")
        invalid = ev.recompute("grad_check", [grad, impl])
        self.assertEqual(invalid["status"], "fail")
        self.assertIn("input 1", str(invalid["failures"]))
        self.write("matrix.py", "def f(x,w): return x.sum(axis=1,out=w)\n")
        with self.assertRaises(ValueError):
            ev.recompute("grad_check", [grad, impl])

    def test_nonfinite_diagnostics_are_json_and_complex_is_not_truncated(self):
        result = l1.run_grad_check(lambda x: x * math.inf, input_shape=[2], backend="numpy")
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False))["status"], "fail")
        with self.assertRaises(ValueError):
            l1.run_eq_check(lambda x: x, lambda x: x + 1j, shapes=[[2, 3]], backend="numpy")
