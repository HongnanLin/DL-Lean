"""Two published controls, one real set of predictions, no rival predictions.

The examples are deliberately synthetic. Real CLI validation and a temporary
receipt transport check the entire path, including negative controls.
"""

from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_dl_lean import comparison_protocol as protocol, evidence as ev, claims, truth_check as tc
from atlas_dl_lean import checks_l3_l4 as vault


BASE = Path(__file__).resolve().parents[2]


class PublishedOnly(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = p = Path(temp.name) / "project"
        self.d = d = p / ".atlas-autopilot"
        self.tasks = p.parent / "agents/tasks"
        for path in (p / "paper", d, self.tasks, p.parent / "bridge/dispatches"):
            path.mkdir(parents=True)
        env = patch.dict(
            os.environ,
            ATLAS_AGENTS_DIR=str(self.tasks.parent),
            CODEX_BRIDGE_DIR=str(p.parent / "bridge"),
        )
        env.start()
        self.addCleanup(env.stop)
        self.plan = plan = protocol.template()
        plan.update(
            task="Toy classification",
            protocol="Fixed validation, four items",
            task_type="deterministic",
            cutoff="2026-12-05",
            search="Toy fixture papers",
        )
        panel = plan["panels"]["primary"]
        panel.update(
            dataset="test-v1",
            split="val",
            backbone="base-1",
            train_data="none",
            budget="one call",
            prompt_decode="greedy",
            statistical_unit="case",
            evaluator="official-1",
            metric_name="accuracy",
            unit="percent",
            direction="higher",
            eval_panel_id="p1",
            protocol_fingerprint="toy-panel",
        )
        (p / "table-source.txt").write_text("Table 2. Fixture comparison\n")
        panel["anchor"].update(
            publication="Fixture paper A",
            table="Table 2",
            checkpoint_id="base-1",
            excerpt=dict(file="table-source.txt", line=1, quote="Table 2. Fixture comparison"),
        )
        panel["verification"].update(
            method="evaluation",
            scorer="exact",
            parser="native",
            mechanism=False,
            development="development",
            panel="panel",
            evaluator="grader.py",
            predictions="observations",
            unit_key="id",
        )
        for row, key, n in zip(plan["neighbors"], "AB", (85, 60)):
            ref = dict(file=key + ".txt", line=1, quote=f"External {key} {n}.0")
            (p / ref["file"]).write_text(ref["quote"] + "\n")
            row.update(
                id=key,
                work_id="original-" + key,
                reason="same evaluation",
                publication="Fixture paper A",
                location="Table 2, p.3, row " + key,
                citation="Paper " + key + ", Table 2",
                source_precision=1,
                reported_value=n,
                excerpt=ref,
                observed={k: panel[k] for k in protocol.PROFILE},
                matched=True,
            )
        self.source = p / "plan.json"
        ev.atomic(self.source, plan)
        ev.freeze(p, self.source)
        (p / "panel").write_text("\n".join(json.dumps(dict(id=i, label="yes")) for i in range(4)))
        (p / "observations").write_text(
            "\n".join(json.dumps(dict(id=i, prediction="yes" if i < 3 else None)) for i in range(4))
        )
        vault.sealed_test_register(p, "evaluation", p / "panel")
        vault.sealed_test_access(p, "evaluation", "fixed fixture measurement")
        files = ["panel", "observations"]
        self.proof = ev.recompute("single_exact", [p / x for x in files])
        self.assertEqual((self.proof["n"], self.proof["invalid"], self.proof["ours"]), (4, 1, 0.75))
        ev.atomic(p / "score.json", self.proof)
        tc.record_certificate(p, "single_exact", "L2", "pass", "", "score.json", files)
        ev.atomic(p / "metrics.json", dict(value=75.0, calibration=0.5))
        digest = ev.digest(p / "metrics.json")
        ref = dict(arm_id="ours", metric_name="accuracy", track="primary", eval_panel_id="p1")
        obs = dict(
            **ref,
            role="candidate",
            backbone_id=panel["backbone"],
            direction="higher",
            score=75.0,
            metric_source="metrics.json#value",
            artifact_sha256=digest,
            n_samples=4,
            protocol_fingerprint="toy-panel",
            evidence_paths=["panel", "observations"],
        )
        ev.atomic(d / "RESULTS_BOARD.json", dict(arms=[obs]))
        ev.atomic(
            d / "HARNESS_LOCK.json",
            dict(
                official_score=0.5,
                measured_score=0.5,
                official_citation="Official scorer fixture",
                model_id="base-1",
                anchor_model_id="base-1",
                status="passed",
                score_unit="fraction",
                metric_source="metrics.json#calibration",
                artifact_sha256=digest,
                n_samples=100,
                full_official=True,
                smoke_only=False,
            ),
        )
        (p / "reference.txt").write_text("Official fixture baseline 50.0 points\n")
        (p / "development").write_text(json.dumps(dict(id=10, label="no")))
        (p / "grader.py").write_text("def grade(label, prediction): return label == prediction\n")
        for name, layer, files in (
            ("split_audit", "L3", ["development", "panel"]),
            ("eval_mutate", "L2", ["grader.py"]),
        ):
            report = name + ".json"
            ev.atomic(p / report, ev.recompute(name, [p / k for k in files]))
            tc.record_certificate(p, name, layer, "pass", "", report, files)
        ev.atomic(
            d / "EVAL_LOCK.json",
            dict(files={k: ev.digest(p / k) for k in ("panel", "development", "grader.py")}),
        )
        from atlas_dl_lean.tests.training_case import calibration

        calibration(p, 50)
        tc.bind_calibration(
            p,
            file="reference.txt",
            line=1,
            quote="Official fixture baseline 50.0 points",
            precision=1,
            source_unit="points",
        )
        text = ["We trail A but exceed B.", "Ours 75.0", "A 85.0", "B 60.0"]
        (p / "paper/main.tex").write_text("\\input{table}\n")
        (p / "paper/table.tex").write_text("\n".join(text) + "\n")

        def loc(i):
            return dict(file="paper/table.tex", line=i, quote=text[i - 1])

        self.manifest = p / "claims-source.json"
        self.doc = claims.template(p)
        for c, i, rel in zip(self.doc["claims"], (3, 4), ("loss", "win")):
            c.update(
                ours=ref,
                check_id="single_exact",
                statement=loc(1),
                ours_cell=loc(2),
                rival_cell=loc(i),
                counter=dict(plan["neighbors"][0]["excerpt"]),
                boundary="Toy set only",
                falsifier="held-out shift",
                relation=rel,
                multiplier=100,
                precision=1,
            )
        ev.atomic(self.manifest, self.doc)

    def bind(self):
        result = claims.audit(self.p, self.manifest)
        self.assertEqual(result["status"], "pass", result)
        self.assertTrue(all(len(row["evidence"]) == 2 for row in result["trace"]))

    def review(self, scope="submission", paths=None):
        src = paths or ["panel", "observations", "metrics.json"]
        rev = ev.review_id(self.p, src)
        rid = "agt-a112233445"
        worker = self.tasks / (rid + ".json")
        ev.atomic(
            worker,
            dict(
                schema="atlas.agent-task@1",
                task_id=rid,
                worker_sid="reviewer",
                parent_sid="lead",
                parent_model="gpt-fixture",
                model_used="gemini-fixture",
                status="completed",
                created_at=100,
                finished_at=120,
                specialist_id="red-team-skeptic",
                cross_model_verified=True,
                worker_reused=False,
                pre_row_count=0,
                cwd=str(self.p),
                brief=f"target=paper scope={scope} revision={rev}",
                receipt=dict(summary="VERDICT=PASS\nSynthetic fixture only."),
            ),
        )
        keys = "claim_code_match confounder_free global_board_verified mechanism_consistent prior_art_clean".split()
        row = dict(
            target_id="paper",
            scope=scope,
            updated_at=121,
            verdict="pass",
            auditor_verified=True,
            checks=dict.fromkeys(keys, "pass"),
            receipt_path=str(worker),
            auditor_ref=rid,
            receipt_sha256=ev.digest(worker),
            review_paths=src,
            reviewed=ev.snapshot(self.p, src),
        )
        ev.atomic(self.d / "SKEPTIC_AUDIT.json", dict(audits=dict(paper=row)))
        return worker

    def cli(self, *cmd):
        proc = subprocess.run(
            (sys.executable, "-B", "-m", "atlas_dl_lean.cli", *cmd),
            text=True,
            capture_output=True,
            timeout=20,
            env=dict(os.environ, PYTHONPATH=str(BASE)),
            cwd=self.p,
        )
        self.assertIn(proc.returncode, (0, 2), proc.stderr[:300])
        return json.loads(proc.stdout)

    def test_excerpt_cannot_cut_a_number_or_supply_invisible_digits(self):
        p = self.p / "A.txt"
        for tail in ("1", "e-3", ",000", "E+5"):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                p.write_text("External A 85.0" + tail + "\n")
                protocol.sources(self.p, self.plan)
        p.write_text("External A 85.0.\n")
        self.assertTrue(protocol.sources(self.p, self.plan))
        self.plan["neighbors"][0]["reported_value"] = 85.04
        with self.assertRaises(ValueError):
            protocol.validate_basics(self.plan)

    def test_cell_must_be_unambiguous_in_manuscript(self):
        path = self.p / "paper/table.tex"
        text = path.read_text()
        for wrong in ("A 85.0e-9", "A 85.01", "A 85.0 and A 85.0"):
            path.write_text(text.replace("A 85.0", wrong))
            with self.subTest(wrong=wrong):
                self.assertEqual(claims.audit(self.p, self.manifest)["status"], "fail")
        path.write_text(text.replace("A 85.0", "A 85.0."))
        self.bind()

    def test_parser_never_silently_changes_the_sample_unit(self):
        from atlas_dl_lean import paired

        for raw in ('{"id":1,"id":2}', '{"id":1}\n{"id":"1"}', '{"id":" 1"}', '{"id":false}'):
            (self.p / "malformed").write_text(raw)
            with self.subTest(data=raw), self.assertRaises(ValueError):
                paired.read(self.p / "malformed")

    def test_publication_alias_cannot_cover_both_roles(self):
        second = self.plan["neighbors"][1]
        second["publication"] = "  Fixture   PAPER A   "
        second["location"] = self.plan["neighbors"][0]["location"]
        with self.assertRaises(ValueError):
            protocol.validate_basics(self.plan)
        # A paper may report two genuine baselines on separate rows.
        second["location"] = "Table 2, p.3, row 2"
        protocol.validate_basics(self.plan)

    def test_same_size_equal_score_different_run_is_not_evidence(self):
        self.bind()
        file = self.d / "RESULTS_BOARD.json"
        board = json.loads(file.read_bytes())
        (self.p / "other").write_bytes((self.p / "observations").read_bytes())
        board["arms"][0]["evidence_paths"] = ["panel", "other"]
        ev.atomic(file, board)
        self.assertEqual(claims.audit(self.p, self.manifest)["status"], "fail")
        board["arms"][0]["evidence_paths"] = ["panel", "observations"]
        ev.atomic(file, board)
        ev.atomic(
            self.d / "EVAL_LOCK.json",
            dict(files=dict(observations=ev.digest(self.p / "observations"))),
        )
        self.assertEqual(claims.audit(self.p, self.manifest)["status"], "fail")

    def test_submission_rechecks_inventory_and_vault_revisions(self):
        self.bind()
        self.review()

        def review():
            return ev.skeptic(self.p, "paper", "submission")["status"]

        self.assertEqual(review(), "pass")
        ev.atomic(self.d / "OMISSION_MANIFEST.json", {"exclusions": []})
        self.assertEqual(review(), "fail")
        self.review()
        self.assertEqual(review(), "pass")
        vault.sealed_test_access(self.p, "evaluation", "fixture")
        self.assertEqual(review(), "fail")

    def test_calibration_uses_measured_unit_and_original_metric(self):
        path = self.d / "HARNESS_LOCK.json"
        original = json.loads(path.read_bytes())
        for change in (
            dict(score=0.5, measured_score=0.9, official_score=0.9),
            dict(score_unit="percentish"),
            dict(score_unit=None, official_score=0.6),
            dict(official_citation="self replay"),
            dict(score_unit="fraction", official_score=1.1),
        ):
            with self.subTest(change=change):
                ev.atomic(path, dict(original, **change))
                self.assertEqual(tc._check_harness_lock(self.p)["status"], "fail")
        ev.atomic(path, original)
        self.assertEqual(tc._check_harness_lock(self.p)["status"], "pass")

    def test_vault_does_not_follow_indirect_paths(self):
        from unittest.mock import patch

        split = self.p.parent / "other-project"
        split.write_text("different project")
        path = self.d / "SEALED_TEST_VAULT.json"
        doc = json.loads(path.read_bytes())
        doc["splits"]["evaluation"]["path"] = str(split)
        ev.atomic(path, doc)
        with patch.object(
            vault, "_sha256_file", side_effect=AssertionError("out-of-project file was opened")
        ):
            self.assertEqual(vault.sealed_test_status(self.p)["status"], "fail")
            with self.assertRaises(ValueError):
                vault.sealed_test_access(self.p, "evaluation", "temporary fixture")
        fresh = self.p.parent / "empty"
        fresh.mkdir()
        vault.sealed_test_status(fresh)
        self.assertFalse((fresh / ".atlas-autopilot").exists())

    def test_cli_full_submission_without_rival_data(self):
        self.assertEqual(
            self.cli("single-exact", "--plan", "panel", "--ours", "observations"), self.proof
        )
        self.assertEqual(self.cli("benchmark", "--project", ".")["protocol_evidence"], "structured")
        self.assertEqual(
            self.cli("benchmark", "--project", ".", "--template")["schema"], protocol.SCHEMA
        )
        self.assertFalse((self.d / "BASELINE_FIDELITY.json").exists())
        self.bind()
        self.review()
        result = self.cli(
            "truth-check",
            "--scope",
            "submission",
            "--target-id",
            "paper",
            "--project",
            ".",
            "--out-bundle",
            "-",
        )
        self.assertTrue(result["verified"], result["hard_failures"])
        self.assertEqual(result["checks"]["results_board"]["rivals"], 0)
        self.assertEqual(
            [x["signed_advantage"] for x in result["checks"]["paper_claims"]["trace"]], [-10, 15]
        )
        (self.p / "A.txt").write_text("External A 74.0\n")
        self.assertEqual(ev.benchmark(self.p)["status"], "fail")
        self.assertEqual(ev.verdict(self.p, "submission", "paper")["status"], "fail")

    def test_protocol_mismatches_never_inherit_matching_status(self):
        for field in protocol.PROFILE:
            with self.subTest(field=field):
                plan = copy.deepcopy(self.plan)
                plan["neighbors"][0]["observed"][field] = "changed"
                with self.assertRaises(ValueError):
                    ev.validate_plan(plan)
        plan = copy.deepcopy(self.plan)
        plan["neighbors"][0]["work_id"] = plan["neighbors"][1]["work_id"]
        with self.assertRaises(ValueError):
            ev.validate_plan(plan)
        p = self.p
        ev.atomic(
            p / "bad.json", {k: v for k, v in self.plan.items() if k not in ("schema", "panels")}
        )
        with self.assertRaises(ValueError):
            ev.freeze(p, p / "bad.json", "retrospective downgrade")
        for update in (
            dict(reported_value=86),
            dict(relation="win"),
            dict(rival_precision=2),
            dict(excerpt=dict(file="paper/main.tex", line=1, quote="fake")),
        ):
            data = copy.deepcopy(self.doc)
            data["claims"][0].update(update)
            ev.atomic(self.manifest, data)
            self.assertEqual(claims.audit(p, self.manifest)["status"], "fail")

    def test_controlled_shadow_cannot_erase_published_baseline(self):
        mixed = copy.deepcopy(self.plan)
        pub = mixed["neighbors"][0]
        rerun = dict(
            pub,
            id="A2",
            track="controlled",
            budget="one call",
            implementation="Official v2",
            fidelity_id="official",
            control_reason="same runtime",
        )
        pub["main"] = False
        mixed["neighbors"].append(rerun)
        with self.assertRaisesRegex(ValueError, "cannot omit"):
            ev.validate_plan(mixed)
        pub["main"] = True
        ev.validate_plan(mixed)

    def test_replay_missing_duplicate_or_weight_injection(self):
        path = self.p / "observations"
        old = [json.loads(line) for line in path.read_text().splitlines()]
        for rows in (
            old[:-1],
            old + [old[1]],
            [dict(v, weight=1) for v in old],
            [dict(v, prediction=1) for v in old],
        ):
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(ValueError):
                ev.recompute("single_exact", [self.p / "panel", path])

    def test_no_self_reference_preflight_or_probe_release(self):
        self.bind()
        src = ["panel", "observations", "metrics.json"]
        args = ["--project", ".", "--scope", "submission", "--target-id", "paper"]
        brief = self.cli("bounty-brief", *args, *sum((["--input", item] for item in src), []))
        self.assertTrue(brief["revision_bound"])
        self.assertTrue(
            brief["bounty_brief"].startswith(
                "target=paper scope=submission revision=" + ev.review_id(self.p, src)
            )
        )
        self.assertIn("--preflight", brief["bounty_brief"])
        self.assertTrue(ev.release_checks(self.p, "submission", "paper"))
        with patch.object(
            ev, "skeptic", side_effect=AssertionError("auditor may not read own decision")
        ):
            proof = tc.run_truth_check(self.p, scope="submission", preflight=True)
        self.assertFalse(proof["verified"])
        self.assertFalse(proof["hard_failures"])
        self.assertNotIn("skeptic_audit", proof["checks"])
        self.assertFalse((self.d / "LEGIBILITY_PROOF_BUNDLE.md").exists())
        scoped = self.cli("truth-check", "--project", ".", "--scope", "probe_only")
        self.assertEqual(scoped["schema"], "atlas.review-preflight@1")
        self.assertFalse(scoped["verified"])
        self.assertTrue(ev.release_checks(self.p, "probe_only"))
        self.review()
        self.assertFalse(ev.release_checks(self.p, "submission", "paper"))
