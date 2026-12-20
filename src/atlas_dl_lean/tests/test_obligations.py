"""Release-level regressions. Recompute evidence before testing what a receipt can authorize."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from atlas_dl_lean import (
    claims,
    comparison_protocol as protocol,
    evidence as ev,
    obligations as ob,
    truth_check as tc,
    checks_l1_l2 as checks,
)
from atlas_dl_lean.tests import test_published_path as published, training_case


def read(path):
    return json.loads(path.read_bytes())


def write_rows(path, rows):
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")


class PublishedEvidence(unittest.TestCase):
    def setUp(self):
        f = self.f = published.PublishedOnly()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.p, self.d = f.p, f.d
        self.panel = f.plan["panels"]["primary"]
        self.file = self.d / "DL_LEAN_CERTIFICATES.json"

    def statement(self, text, extra=""):
        lines = [text, "Ours 75.0", "A 85.0", "B 60.0"]
        (self.p / "paper/table.tex").write_text("\n".join(lines) + "\n" + extra)
        doc = copy.deepcopy(self.f.doc)
        for c in doc["claims"]:
            c["statement"]["quote"] = text
        ev.atomic(self.f.manifest, doc)
        return claims.audit(self.p, self.f.manifest)

    def test_complete_obligations_and_compatibility(self):
        self.f.bind()
        self.f.review()
        r = ev.verdict(self.p, "submission", "paper")
        self.assertTrue(r["verified"], r["hard_failures"])
        self.assertFalse(r["writing_ready"])
        q = r["checks"]["obligations"]
        self.assertEqual(q["required"], q["satisfied"])
        self.assertEqual(
            {c["check"] for c in q["obligations"]},
            {
                "eval_lock",
                "split_audit",
                "unit",
                "eval_mutate",
                "sealed_test",
                "score",
                "results",
                "protocol",
            },
        )
        self.assertEqual(self.f.cli("obligations", "--project", ".")["missing"], [])
        self.assertFalse(self.f.cli("obligations", "--project", ".")["verified"])
        self.assertEqual(
            self.f.cli(
                "obligations",
                "--template",
                "--method",
                "trainable",
                "--scorer",
                "mean",
                "--parser",
                "yesno",
                "--project",
                ".",
            ),
            ob.template("trainable", "mean", "yesno"),
        )
        self.assertTrue(
            ev.verdict(self.p, "submission", "paper", skip_static_scan=True)["hard_failures"]
        )

    def test_lone_certificate_even_with_fresh_reviewer_is_insufficient(self):
        doc = read(self.file)
        doc["certificates"] = doc["certificates"][:1]
        ev.atomic(self.file, doc)
        self.f.bind()
        self.f.review()
        for scope in ("submission", "scale"):
            verdict = ev.verdict(self.p, scope, "paper")
            self.assertFalse(verdict["verified"])
            self.assertEqual(verdict["checks"]["recomputed_checks"]["status"], "pass")
            self.assertEqual(
                verdict["checks"]["obligations"]["missing"], ["eval_mutate", "split_audit"]
            )
            if scope == "submission":
                self.assertEqual(verdict["checks"]["skeptic_audit"]["status"], "pass")
        self.assertFalse(ev.verdict(self.p, "submission", "paper", writing=True)["writing_ready"])

    def test_unwritten_or_partial_paper_cannot_authorize_submission(self):
        paper = self.p / "paper"
        (paper / "main.tex").rename(paper / "draft.tex")
        self.f.review()
        writing = ev.verdict(self.p, "submission", "paper", writing=True)
        self.assertTrue(writing["writing_ready"], writing["hard_failures"])
        self.assertFalse(writing["verified"])
        self.assertNotEqual(writing["schema"], "atlas.release-verdict@1")
        decision = ev.verdict(self.p, "submission", "paper")
        self.assertFalse(decision["verified"])
        self.assertEqual(decision["checks"]["paper_claims"]["status"], "fail")
        (paper / "main.pdf").write_bytes(b"unfinished")
        self.f.review()
        self.assertFalse(ev.verdict(self.p, "submission", "paper", writing=True)["writing_ready"])

    def test_preview_is_readonly_and_late_changes_invalidate_verdict(self):
        self.f.bind()
        self.f.review()
        before = {p: ev.digest(p) for p in self.p.rglob("*") if p.is_file()}
        self.assertFalse(ev.verdict(self.p, "submission", preflight=True)["verified"])
        after = {p: ev.digest(p) for p in self.p.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        original = ev.skeptic

        def late(*args):
            result = original(*args)
            (self.p / "observations").write_text("{}\n")
            return result

        with patch.object(ev, "skeptic", side_effect=late):
            verdict = ev.verdict(self.p, "submission", "paper")
        self.assertFalse(verdict["verified"])
        self.assertEqual(verdict["checks"]["revision_integrity"]["status"], "fail")

    def test_recorded_and_full_history_check_do_not_authorize_or_modify(self):
        from atlas_dl_lean import history

        self.f.bind()
        self.f.review()
        before = {p: ev.digest(p) for p in self.p.rglob("*") if p.is_file()}
        for full in (False, True):
            report = history.audit([self.p], full=full)
            self.assertEqual(report["status"], "warn", report)
            self.assertEqual(report["states"], {"needs_review": 1})
            self.assertFalse(report["verified"] or report["resource_grant"])
            self.assertEqual(report["projects"][0]["evidence"]["raw_scores_verified"], 1)
            self.assertIn("independent_review", report["excluded"])
        self.assertEqual(before, {p: ev.digest(p) for p in self.p.rglob("*") if p.is_file()})

    def test_last_minute_change_to_raw_metric_or_unregistered_result_blocks(self):
        for add_result in (False, True):
            with self.subTest(add_result=add_result):
                self.f.bind()
                self.f.review()
                original = ev.skeptic
                metrics = self.p / "metrics.json"
                before = metrics.read_bytes()
                results = self.p / "outputs"
                results.mkdir(exist_ok=True)

                def changes(*args):
                    result = original(*args)
                    if add_result:
                        ev.atomic(results / "report.json", dict(accuracy=0.07))
                    else:
                        ev.atomic(metrics, dict(value=20.0, calibration=0.5))
                    return result

                with patch.object(ev, "skeptic", side_effect=changes):
                    decision = ev.verdict(self.p, "submission", "paper")
                self.assertFalse(decision["verified"])
                self.assertEqual(decision["checks"]["revision_integrity"]["status"], "fail")
                metrics.write_bytes(before)

    def test_numbers_swapped_between_method_labels(self):
        (self.p / "paper/table.tex").write_text(
            "We trail A but exceed B.\nOurs 75.0\nB 85.0\nA 60.0\n"
        )
        for claim, cell in zip(self.f.doc["claims"], ("B 85.0", "A 60.0")):
            claim["rival_cell"]["quote"] = cell
        ev.atomic(self.f.manifest, self.f.doc)
        report = claims.audit(self.p, self.f.manifest)
        self.assertEqual(report["status"], "fail")
        self.assertIn("labels", report["detail"])

    def test_legacy_upgrade_preserves_all_work_and_requires_real_fields(self):
        root = self.p / "legacy"
        root.mkdir()
        plan = copy.deepcopy(self.f.plan)
        plan.pop("schema")
        plan.pop("panels")
        for row in plan["neighbors"]:
            for key in ("observed", "work_id", "panel"):
                row.pop(key)
        ev.atomic(root / "plan.json", plan)
        ev.freeze(root, root / "plan.json")
        before = ev.digest(root / ".atlas-autopilot/BENCHMARK_ANCHOR.json")
        draft = protocol.upgrade_template(root)
        self.assertEqual([r["id"] for r in draft["neighbors"]], ["A", "B"])
        self.assertEqual(draft["panels"]["primary"]["verification"]["method"], "")
        ev.atomic(root / "draft.json", draft)
        with self.assertRaises(ValueError):
            ev.freeze(root, root / "draft.json", reason="missing evidence")
        self.assertEqual(before, ev.digest(root / ".atlas-autopilot/BENCHMARK_ANCHOR.json"))

    def test_partial_profile_upgrade_keeps_original_evidence(self):
        old = copy.deepcopy(self.f.plan)
        panel = old["panels"]["primary"]
        panel.pop("anchor")
        panel["verification"] = dict(method="trainable", arena=dict(native="existing.jsonl"))
        with patch.object(ev, "_history", return_value=({"plan": old}, "r")):
            migrated = protocol.upgrade_template(self.p)["panels"]["primary"]
        self.assertEqual(migrated["verification"]["arena"]["native"], "existing.jsonl")
        self.assertEqual(migrated["verification"]["arena"]["probe"], "")
        self.assertEqual(migrated["verification"]["telemetry"], "")
        self.assertNotIn("probe", panel["verification"]["arena"])

    def test_training_and_mechanism_declarations_cannot_be_downgraded(self):
        p = self.d / "RESULTS_BOARD.json"
        for metadata in (
            {"training_free": False},
            {"training_mode": "fine_tuned"},
            {"trainable_params": 2},
            {"training_data_id": "train"},
            {"mechanism_delta": 0.0},
        ):
            with self.subTest(metadata=metadata):
                row = read(p)["arms"][0]
                ev.atomic(p, dict(arms=[dict(row, **metadata)]))
                self.assertIn("results", ob.inspect(self.p)["missing"])
                ev.atomic(p, dict(arms=[row]))
        with self.assertRaises(ValueError):
            ob.validate(dict(self.panel, train_data="not empty"), [])
        for extra in (
            dict(verification=None),
            dict(verification=dict(self.panel["verification"], requested=[])),
            dict(verification=dict(self.panel["verification"], method="trainable")),
        ):
            with self.assertRaises((ValueError, KeyError)):
                ob.validate(dict(self.panel, **extra), [])

    def test_wrong_panel_or_mismatched_lock_and_score(self):
        for name, alter, expected in [
            ("EVAL_LOCK", lambda r: r["files"].pop("panel"), "eval_lock"),
            ("RESULTS_BOARD", lambda r: r["arms"][0].update(n_samples=17), "results"),
            ("RESULTS_BOARD", lambda r: r["arms"][0].update(score=74), "results"),
            (
                "RESULTS_BOARD",
                lambda r: r["arms"][0].update(evidence_paths=["observations"]),
                "results",
            ),
            (
                "SEALED_TEST_VAULT",
                lambda r: r["splits"]["evaluation"].update(access_count=7),
                "sealed_test",
            ),
        ]:
            file = self.d / (name + ".json")
            raw = file.read_bytes()
            with self.subTest(case=expected):
                doc = read(file)
                alter(doc)
                ev.atomic(file, doc)
                self.assertIn(expected, ob.inspect(self.p)["missing"])
                file.write_bytes(raw)
        tc.certify(self.p, "split_audit", ["panel", "development"])
        self.assertEqual(ev.certificates(self.p)["status"], "pass")
        self.assertIn("split_audit", ob.inspect(self.p)["missing"])

    def test_direction_margin_language_and_scope(self):
        for text in (
            "We trail A by 10 points but exceed B by 15 pp.",
            "我们落后于 A 10 个百分点，但超过 B 15 个百分点。",
            "We trail A and outperform B.",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.statement(text)["status"], "pass", text)
        for text in (
            "We beat A and exceed B.",
            "We trail A but exceed B by 5 points.",
            "We significantly exceed B and trail A.",
            "We do not trail A but exceed B.",
            "我们超过 A 10 个百分点，但落后于 B。",
            "We trail A.",
            "We trail A but exceed B. We beat everyone.",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.statement(text)["status"], "fail", text)

    def test_unbound_prose_table_and_included_source(self):
        main = self.p / "paper/main.tex"
        main.write_text(r"\input{table}" + "\n" + r"\input{more}" + "\n")
        extra = self.p / "paper/more.tex"
        for text in (
            "We reach 99.9 on this benchmark.",
            "Additional model & 99.9 " + r"\\",
            r"本方法准确率达到 99\%。",
            "Our model\noutperforms A.",
            "Our model outperforms A.",
            "State-of-the-art.",
            "We obtained 99.1% accuracy.",
        ):
            extra.write_text(text)
            with self.subTest(text=text):
                self.assertEqual(claims.audit(self.p, self.f.manifest)["status"], "fail", text)
        extra.write_text("Our method uses three layers.\n% We reach 99.9 here.\n")
        self.f.bind()
        extra.write_text("Our method uses four layers.\n")
        self.assertEqual(claims.audit(self.p)["status"], "fail")

    def test_native_certify_reuse_failure_and_path_guards(self):
        cmd = (
            "certify",
            "--project",
            ".",
            "--name",
            "single_exact",
            "--input",
            "panel",
            "--input",
            "observations",
        )
        good = self.f.cli(*cmd)
        self.assertTrue(good["certified"])
        self.assertFalse(good["verified"])
        self.assertTrue(self.f.cli(*cmd)["reused"])
        self.assertEqual(ob.inspect(self.p)["missing"], [])
        before = self.file.read_bytes()
        output = self.p / good["evidence_file"]
        output.write_text("{}")
        self.assertEqual(self.f.cli(*cmd)["status"], "fail")
        self.assertEqual(before, self.file.read_bytes())
        self.assertEqual(ev.certificates(self.p)["status"], "fail")
        with self.assertRaises(ValueError):
            tc.certify(self.p, "single_exact", ["panel", "../missing"])

    def test_duplicate_certificate_for_an_obligation_is_ambiguous(self):
        tc.certify(self.p, "single_exact", ["panel", "observations"], "other-id")
        self.assertEqual(ev.certificates(self.p)["status"], "pass")
        self.assertEqual(ob.inspect(self.p)["missing"], ["score"])

    def test_raw_predictions_must_match_the_parser_that_passed_mutations(self):
        v = self.panel["verification"]
        v.update(parser="yesno", parser_function="answer")
        ev.atomic(self.f.source, self.f.plan)
        ev.freeze(self.p, self.f.source, reason="new parser profile")
        (self.p / "grader.py").write_text(
            'def answer(s): return {"yes":"yes","no":"no"}.get(s.strip().lower())\n'
        )
        ev.atomic(self.p / "parser.json", dict(function="answer", mode="yesno"))
        lock = read(self.d / "EVAL_LOCK.json")
        for path in ("grader.py", "parser.json"):
            lock["files"][path] = ev.digest(self.p / path)
        ev.atomic(self.d / "EVAL_LOCK.json", lock)
        tc.certify(self.p, "parser_check", ["parser.json", "grader.py"])
        tc.certify(self.p, "eval_mutate", ["grader.py"])
        self.assertIn("parser_check", ob.inspect(self.p)["missing"])
        rows = [
            dict(id=i, prediction="yes" if i < 3 else None, raw="YES " if i < 3 else "unknown")
            for i in range(4)
        ]
        write_rows(self.p / "observations", rows)
        tc.certify(self.p, "single_exact", ["panel", "observations"])
        self.assertEqual(ob.inspect(self.p)["missing"], [])
        rows[0]["raw"] = "no"
        write_rows(self.p / "observations", rows)
        tc.certify(self.p, "single_exact", ["panel", "observations"])
        self.assertEqual(ev.certificates(self.p)["status"], "pass")
        self.assertIn("parser_check", ob.inspect(self.p)["missing"])

    def test_public_panel_cannot_be_substituted_by_toy_test(self):
        plan = copy.deepcopy(self.f.plan)
        panel = plan["panels"]["primary"]
        panel.update(dataset="GSM8K", split="test")
        for row in plan["neighbors"]:
            row["observed"] = {k: panel[k] for k in protocol.PROFILE}
        ev.atomic(self.f.source, plan)
        ev.freeze(self.p, self.f.source, reason="test false official designation")
        for scope in ("scale", "submission"):
            result = ev.verdict(self.p, scope, preflight=True)
            self.assertIn("reference_panel", result["checks"]["obligations"]["missing"])
            self.assertIn("1319", result["checks"]["obligations"]["detail"])

    def test_public_dataset_count_and_actual_calibration_score(self):
        path = self.d / "HARNESS_LOCK.json"
        original = read(path)
        for benchmark, observed, required in (
            ("gsm8k_sealed_holdout_1119", 1119, 1319),
            ("QVHighlights val", 1300, 1550),
        ):
            ref = dict(original, benchmark=benchmark, n_samples=observed)
            result = tc.calibration_metadata(ref)
            self.assertIn(str(required), result["detail"])
            self.assertEqual(
                tc.calibration_metadata(dict(ref, n_samples=required))["status"], "declared"
            )
        answers = self.p / "baseline-answers.jsonl"
        write_rows(answers, [dict(id=i, prediction="no") for i in range(100)])
        tc.certify(self.p, "single_exact", ["calibration-set.jsonl", answers.name], "calibration")
        self.assertEqual(tc.release_calibration(self.p)["status"], "fail")
        with self.assertRaisesRegex(ValueError, "differs from replay"):
            tc.bind_calibration(
                self.p,
                file="reference.txt",
                line=1,
                quote="Official fixture baseline 50.0 points",
                precision=1,
                source_unit="points",
            )

    def test_controlled_statistics_do_not_confer_significance_without_holm(self):
        from atlas_dl_lean import checks_l3_l4 as l3

        records = [dict(cluster_id=i, ours=1.0, base=0.0) for i in range(6)]
        path = self.p / "pairs.json"
        ev.atomic(path, dict(comparisons=[dict(name=k, items=records) for k in ("A", "B")]))
        output = l3.run_stats_check(path)
        a, b = output["comparisons"]
        self.assertEqual((a["p_raw"], a["p_holm"]), (0.03125, 0.0625))
        self.assertTrue(a["ci95_excludes_zero"])
        self.assertFalse(a["survives_holm_005"])
        self.assertFalse(output["all_significant"])
        self.assertEqual(a["p_holm"], b["p_holm"])

    def test_official_excerpt_is_independent_and_full(self):
        self.assertEqual(tc.release_calibration(self.p)["status"], "pass")
        path = self.d / "HARNESS_LOCK.json"
        original = read(path)
        args = dict(
            file="reference.txt",
            line=1,
            quote="Official fixture baseline 50.0 points",
            precision=1,
            source_unit="points",
        )
        self.assertTrue(tc.bind_calibration(self.p, **args)["reused"])
        for fields in (
            dict(n_samples=2),
            dict(smoke_only=True),
            dict(full_official=False),
            dict(official_score=0.501),
            dict(score_unit="bad"),
        ):
            ev.atomic(path, dict(original, **fields))
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                tc.bind_calibration(self.p, **args)
        ev.atomic(path, original)
        (self.p / "reference.txt").write_text(args["quote"] + "\nLater edit\n")
        self.assertEqual(tc.release_calibration(self.p)["status"], "fail")
        self.assertEqual(tc.bind_calibration(self.p, **args)["status"], "pass")
        self.assertEqual(len(list((self.d / "calibration-history").iterdir())), 1)
        (self.d / "CALIBRATION_SOURCE.json").rename(self.d / "old-calibration-source.json")
        self.assertEqual(tc.release_calibration(self.p)["status"], "fail")

    def test_unlogged_or_malformed_vault_use_blocks(self):
        path = self.d / "SEALED_TEST_VAULT.json"
        original = read(path)
        for count, log in (
            (0, []),
            (1, [dict(at="2001-01-01", reason="test", sha256_intact=True)]),
            (1, [dict(at="2099-12-31", reason="test", sha256_intact=True)]),
            (1, [dict(at="2020-01-01", reason="", sha256_intact=True)]),
        ):
            doc = copy.deepcopy(original)
            doc["splits"]["evaluation"].update(access_count=count, access_log=log)
            ev.atomic(path, doc)
            self.assertIn("sealed_test", ob.inspect(self.p)["missing"])

    def test_historical_alias_and_protected_sources(self):
        path = self.p / "example_single_token"
        path.mkdir()
        (path / "script.py").write_text("x=1\n")
        self.assertEqual(checks.scan_scripts_static(path)["files_scanned"], 1)
        self.assertTrue(ev.local(self.p, "example_single_token/script.py").is_file())
        for name in ("private_key.py", "auth.py", "single_token", "secrets/foo.sh"):
            self.assertTrue(ev.PRIVATE.search(name))
        (path / "alias.py").symlink_to(path / "script.py")
        self.assertEqual(checks.scan_scripts_static(files=[path / "alias.py"])["status"], "fail")
        with patch("atlas_dl_lean.checks_l1_l2.subprocess.run", side_effect=OSError("unavailable")):
            (path / "test.sh").write_text("exit 0\n")
            self.assertEqual(checks.scan_scripts_static(path)["status"], "fail")


class TrainingEvidence(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = p = Path(temp.name)
        self.d = p / ".atlas-autopilot"
        base = dict(direction="higher", metric_name="R1", track="R1", eval_panel_id="official")
        arms = [
            dict(base, role=role, arm_id=key, score=score)
            for role, key, score in (
                ("candidate", "method", 0.84),
                ("native", "frozen", 0.70),
                ("rival", "rival", 0.80),
            )
        ]
        self.plan = training_case.prepare(p, arms)
        self.panel = self.plan["panels"]["primary"]
        self.v = self.panel["verification"]

    def test_full_trainable_obligations_then_missing_telemetry(self):
        result = ob.inspect(self.p)
        self.assertEqual(result["status"], "pass", result)
        self.assertEqual(result["required"], result["satisfied"])
        self.assertEqual(result["required"], 16)
        self.assertTrue(any(row["check"] == "ceiling_probe" for row in result["obligations"]))
        doc = read(self.d / "DL_LEAN_CERTIFICATES.json")
        doc["certificates"] = [r for r in doc["certificates"] if r["name"] != "traincheck"]
        ev.atomic(self.d / "DL_LEAN_CERTIFICATES.json", doc)
        self.assertEqual(ob.inspect(self.p)["missing"], ["traincheck"])

    def test_recomputed_success_does_not_excuse_unrelated_trace_or_kernel(self):
        path = self.p / "trace.json"
        ev.atomic(path, dict(read(path), predictions_sha256="0" * 64))
        tc.certify(self.p, "traincheck", ["trace.json"])
        self.assertEqual(ev.certificates(self.p)["status"], "pass")
        self.assertEqual(ob.inspect(self.p)["missing"], ["traincheck"])
        doc = read(self.d / "EVAL_LOCK.json")
        doc["files"].pop("eq.json")
        ev.atomic(self.d / "EVAL_LOCK.json", doc)
        self.assertIn("eq_check", ob.inspect(self.p)["missing"])

    def test_unindexed_or_wrong_revision_trace_is_diagnostic_only(self):
        path = self.p / "trace.json"
        data = read(path)
        for case in ("no-index", "wrong-revision"):
            log = copy.deepcopy(data)
            if case == "no-index":
                for key in ("schema", "collector", "trainable_names"):
                    log.pop(key)
                for step in log["steps"]:
                    step.pop("nonzero_grad_indices")
                    step.pop("updated_indices")
            else:
                log["benchmark_revision"] = "0" * 64
            ev.atomic(path, log)
            self.assertTrue(tc.certify(self.p, "traincheck", ["trace.json"])["certified"])
            self.assertIn("traincheck", ob.inspect(self.p)["missing"])

    def test_stats_from_wrong_items_or_clusters_cannot_substitute(self):
        expected = ob.pairs(self.p, ob.profile(self.p, "primary"))
        path = self.p / "pairs.json"
        self.assertEqual(expected, read(path))
        for change in (dict(ours=0.9), dict(base=0.01), dict(cluster_id=1)):
            with self.subTest(change=change):
                doc = copy.deepcopy(expected)
                doc["comparisons"][0]["items"][0].update(change)
                ev.atomic(path, doc)
                tc.certify(self.p, "stats_check", ["pairs.json"])
                self.assertEqual(ev.certificates(self.p)["status"], "pass")
                self.assertEqual(ob.inspect(self.p)["missing"], ["stats_check"])

    def test_controls_replayed_instead_of_trusting_a_zero_summary(self):
        for key in ("batch", "native", "off", "placebo"):
            path = self.p / key
            raw = path.read_bytes()
            with self.subTest(key=key):
                write_rows(path, [dict(id=i, value=0.98) for i in range(4)])
                self.assertEqual(ev.certificates(self.p)["status"], "pass")
                self.assertEqual(ob.inspect(self.p)["missing"], ["metamorphic"])
                path.write_bytes(raw)
        p = self.p / "interventions.json"
        doc = read(p)
        doc.pop("runs")
        ev.atomic(p, doc)
        tc.certify(self.p, "metamorphic", ["interventions.json"])
        self.assertEqual(ob.inspect(self.p)["missing"], ["metamorphic"])

    def test_failure_does_not_create_green_certificate(self):
        before = (self.d / "DL_LEAN_CERTIFICATES.json").read_bytes()
        p = self.p / "trace.json"
        doc = read(p)
        doc["steps"][2].update(grad_norm=0.0)
        ev.atomic(p, doc)
        verdict = tc.certify(self.p, "traincheck", ["trace.json"])
        self.assertFalse(verdict["certified"])
        self.assertIn("step 3", str(verdict["failures"]))
        self.assertEqual((self.d / "DL_LEAN_CERTIFICATES.json").read_bytes(), before)
        self.assertEqual(ev.certificates(self.p)["status"], "fail")


class PairedTemporal(unittest.TestCase):
    scorer = "temporal_mr"

    def setUp(self):
        f = self.f = published.PublishedOnly()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.p, self.d = p, d = f.p, f.d
        plan = f.plan
        panel = plan["panels"]["primary"]
        panel.update(
            statistical_unit="video",
            metric_name="HL-min-VeryGood-Hit1" if self.scorer == "temporal_hl" else "R1@0.5",
            eval_panel_id="moments",
            protocol_fingerprint="mr-v1",
        )
        panel["verification"].update(
            scorer=self.scorer,
            unit_key="vid",
            development="dev.jsonl",
            panel="moments.jsonl",
            predictions="top.jsonl",
            controls={"A": "other.jsonl"},
        )
        for row in plan["neighbors"]:
            row.update(observed={k: panel[k] for k in protocol.PROFILE})
        first = plan["neighbors"][0]
        for key in ("reported_value", "source_precision", "excerpt"):
            first.pop(key)
        first.update(
            track="controlled",
            cross_architecture=False,
            budget=panel["budget"],
            implementation="grader.py",
            control_reason="item delta",
            fidelity_id="A",
        )
        ev.atomic(f.source, plan)
        ev.freeze(p, f.source, reason="Controlled synthetic moment comparison")
        write_rows(
            p / "dev.jsonl", [dict(qid=100, vid="dev00000001_0_25", relevant_windows=[[0, 1]])]
        )
        gold = [
            dict(
                qid=i,
                vid=f"clip{i // 2:07d}_{i % 2 * 150}_{(i % 2 + 1) * 150}",
                relevant_windows=[[2, 4]],
                duration=6,
                relevant_clip_ids=[1],
                saliency_scores=[[3, 4, 2]],
            )
            for i in range(16)
        ]
        write_rows(p / "moments.jsonl", gold)
        for path, hit in (("top.jsonl", True), ("other.jsonl", False)):
            write_rows(
                p / path,
                [
                    dict(
                        qid=r["qid"],
                        vid=r["vid"],
                        pred_relevant_windows=[[2, 4, 0.9] if hit else [4, 6, 0.8]],
                        pred_saliency_scores=[0.0, 1.0, 0.2] if hit else [0.0, 0.1, 0.8],
                    )
                    for r in reversed(gold)
                ],
            )
        from atlas_dl_lean import checks_l3_l4 as vault

        vault.sealed_test_register(p, "moments", p / "moments.jsonl")
        vault.sealed_test_access(p, "moments", "held-out synthetic interval replay")
        lock = read(d / "EVAL_LOCK.json")
        lock["files"].update({x: ev.digest(p / x) for x in ("dev.jsonl", "moments.jsonl")})
        ev.atomic(d / "EVAL_LOCK.json", lock)
        tc.certify(p, "split_audit", ["dev.jsonl", "moments.jsonl"], "split-mr")
        tc.certify(p, self.scorer, ["moments.jsonl", "top.jsonl"], "top-mr")
        tc.certify(p, self.scorer, ["moments.jsonl", "other.jsonl"], "other-mr")
        pairs = f.cli("pairs", "--project", ".")
        self.assertEqual(len({r["cluster_id"] for r in pairs["comparisons"][0]["items"]}), 8)
        ev.atomic(p / "stats.json", pairs)
        tc.certify(p, "stats_check", ["stats.json"])
        ev.atomic(
            d / "BASELINE_FIDELITY.json",
            dict(
                baselines=[
                    dict(
                        name="A",
                        paper_ref="Fixture A",
                        official_source="test fixture A",
                        fidelity_tier="exact_official",
                        optimizer_coord_exact=True,
                        hyperparam_budget_equal=True,
                        impl_files=["grader.py"],
                        deviations=[],
                    )
                ]
            ),
        )
        arms = []
        for key, role, value, path in (
            ("ours", "candidate", 100.0, "top.jsonl"),
            ("A", "rival", 0.0, "other.jsonl"),
        ):
            source = key + ".json"
            ev.atomic(p / source, dict(score=value))
            arms.append(
                dict(
                    arm_id=key,
                    track="temporal",
                    metric_name=panel["metric_name"],
                    eval_panel_id="moments",
                    protocol_fingerprint="mr-v1",
                    backbone_id=panel["backbone"],
                    role=role,
                    score=value,
                    n_samples=16,
                    direction="higher",
                    evidence_paths=["moments.jsonl", path],
                    metric_source=source + "#score",
                    artifact_sha256=ev.digest(p / source),
                )
            )
        ev.atomic(d / "RESULTS_BOARD.json", dict(arms=arms))
        target = p / "paper/table.tex"
        rows = ["We significantly beat A.", "We exceed B.", "Ours 100.0", "A 0.0", "B 60.0"]
        target.write_text("\n".join(rows) + "\n")
        self.doc = claims.template(p)

        def loc(line):
            return dict(file="paper/table.tex", line=line, quote=rows[line - 1])

        def ref(row):
            return {k: row[k] for k in ("arm_id", "track", "metric_name", "eval_panel_id")}

        for i, c in enumerate(self.doc["claims"]):
            c.update(
                ours=ref(arms[0]),
                ours_cell=loc(3),
                rival_cell=loc(4 + i),
                statement=loc(i + 1),
                relation="win",
                multiplier=100,
                precision=1,
                check_id="top-mr",
                counter=dict(plan["neighbors"][1]["excerpt"]),
                boundary="synthetic benchmark only",
                falsifier="new source videos",
            )
        self.doc["claims"][0].update(
            rival=ref(arms[1]), rival_check_id="other-mr", stats_check_id="stats_check"
        )

    def bind(self, doc):
        ev.atomic(self.f.manifest, doc)
        return claims.audit(self.p, self.f.manifest)

    def test_closed_loop_video_statistics_and_paper(self):
        result = self.bind(self.doc)
        self.assertEqual(result["status"], "pass", result)
        test = result["trace"][0]["paired_statistics"]
        self.assertEqual((test["n_items"], test["n_clusters"], test["sign_flip"]), (16, 8, "exact"))
        self.assertAlmostEqual(test["p_raw"], 2 / 256, places=6)
        self.f.review()
        result = ev.verdict(self.p, "submission", "paper")
        self.assertTrue(result["verified"], result["hard_failures"])
        self.assertIn("16 items / 8", str(result["checks"]["obligations"]))
        changed = read(self.p / "stats.json")
        changed["comparisons"][0]["items"][0]["cluster_id"] = "clip-other"
        ev.atomic(self.p / "stats.json", changed)
        tc.certify(self.p, "stats_check", ["stats.json"])
        self.assertIn("stats_check", ob.inspect(self.p)["missing"])
        self.assertEqual(self.bind(self.doc)["status"], "fail")

    def test_statistical_claim_needs_the_correct_full_family(self):
        for index, change in (
            (0, dict(stats_check_id="top-mr")),
            (0, dict(stats_check_id=None)),
            (1, dict(p_holm=0.01)),
            (1, dict(stats_check_id="stats_check")),
            (0, dict(rival_check_id="top-mr")),
            (0, dict(paired_ci95=[1, 2])),
        ):
            doc = copy.deepcopy(self.doc)
            doc["claims"][index].update(change)
            with self.subTest(change=change):
                self.assertEqual(self.bind(doc)["status"], "fail")
        self.doc["claims"][0].pop("stats_check_id")
        self.assertEqual(self.bind(self.doc)["status"], "fail")

    def test_moment_mean_substitution_and_test_order_protection(self):
        panel = self.f.plan["panels"]["primary"]
        for scorer in ("mean",):
            panel["verification"]["scorer"] = scorer
            with self.assertRaises(ValueError):
                ob.validate(panel, ["A"])
        panel["verification"].update(scorer=self.scorer, unit_key="qid")
        with self.assertRaises(ValueError):
            ob._independent([dict(qid=1, vid="a")], "qid", panel)


class PairedHighlights(PairedTemporal):
    """Exercise the same released-paper path with highlight predictions."""

    scorer = "temporal_hl"

    def test_reject_same_n_and_score_under_different_video_metric(self):
        tc.certify(self.p, "temporal_mr", ["moments.jsonl", "other.jsonl"], "wrong_metric")
        self.doc["claims"][0]["rival_check_id"] = "wrong_metric"
        self.assertEqual(self.bind(self.doc)["status"], "fail")
