"""Local regression controls. No model jobs, network, or writes to research projects."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_dl_lean import field_eval as fe, evidence as ev, claims, truth_check, checks_l3_l4


class Field(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = r = Path(tmp.name)
        self.ap = r / ".atlas-autopilot"
        self.ap.mkdir()
        self.paper = r / "paper"
        self.paper.mkdir()
        self.src = r / "input.json"
        self.tex = self.paper / "main.tex"
        self.tex.write_text("We beat A but trail B.\nOurs 80.0\nA 79.0\nB 83.0\n")
        (r / "excerpt.txt").write_text("Published B 83.0")
        self.paths = ["gold", "ours", "base"]
        for k, x in zip(self.paths, [{}, dict(value=0.8), dict(value=0.79)]):
            (r / k).write_text(json.dumps(dict(id=1, **x)))
        self.proof = ev.recompute("paired_mean", [r / k for k in self.paths])
        ev.atomic(r / "replay.json", self.proof)
        truth_check.record_certificate(
            r, "paired_mean", "L2", "pass", "", "replay.json", self.paths
        )
        plan = dict(
            task="test",
            task_type="deterministic",
            protocol="same",
            search="prior",
            cutoff="2026-12-01",
            neighbors=[
                dict(
                    id=k,
                    track=track,
                    role=role,
                    main=True,
                    matched=True,
                    citation="Table 2",
                    relation="same_task",
                    reason="eligible",
                    budget="same",
                    implementation="public",
                )
                for k, track, role in [
                    ("A", "controlled", "minimal"),
                    ("B", "reported", "published_strong"),
                ]
            ],
        )
        ev.atomic(self.src, plan)
        ev.freeze(r, self.src)
        ev.atomic(r / "raw.json", dict(ours=80.0, other=79.0))
        refs = [
            dict(arm_id=k, metric_name="accuracy", track="primary", eval_panel_id="panel")
            for k in ("ours", "other")
        ]
        rows = [
            dict(
                **ref,
                role=role,
                n_samples=1,
                direction="higher",
                score=v,
                metric_source="raw.json#" + ref["arm_id"],
                protocol_fingerprint="v1",
                artifact_sha256=ev.digest(r / "raw.json"),
            )
            for ref, role, v in zip(refs, ("candidate", "rival"), (80.0, 79.0))
        ]
        ev.atomic(self.ap / "RESULTS_BOARD.json", dict(arms=rows))

        def loc(n):
            return dict(
                file="paper/main.tex", line=n, quote=self.tex.read_text().splitlines()[n - 1]
            )

        excerpt = dict(file="excerpt.txt", line=1, quote="Published B 83.0")
        common = dict(
            ours=refs[0],
            multiplier=100,
            precision=1,
            statement=loc(1),
            ours_cell=loc(2),
            counter=excerpt,
            boundary="on test",
            falsifier="no effect at fixed budget",
            check_id="paired_mean",
        )
        self.doc = dict(
            claims=[
                dict(
                    common,
                    id="a",
                    neighbor="A",
                    track="controlled",
                    rival=refs[1],
                    rival_cell=loc(3),
                    relation="win",
                ),
                dict(
                    common,
                    id="b",
                    neighbor="B",
                    track="reported",
                    citation="Table 2",
                    reported_value=83.0,
                    excerpt=excerpt,
                    rival_cell=loc(4),
                    relation="loss",
                ),
            ]
        )
        ev.atomic(self.src, self.doc)

    def test_link_current_paper(self):
        res = claims.audit(self.root, self.src)
        self.assertEqual(res["status"], "pass", res)
        self.assertEqual(claims.audit(self.root)["trace"][1]["signed_advantage"], -3)
        before = ev.review_id(self.root, self.paths)
        self.tex.write_text(self.tex.read_text() + "changed\n")
        self.assertNotEqual(before, ev.review_id(self.root, self.paths))
        self.assertEqual(claims.audit(self.root)["status"], "fail")

    def test_claim_errors(self):
        for change in (
            dict(paired=True),
            dict(track="controlled"),
            dict(relation="win"),
            dict(multiplier=1),
            dict(reported_value=82),
        ):
            doc = copy.deepcopy(self.doc)
            doc["claims"][1].update(change)
            ev.atomic(self.src, doc)
            self.assertEqual(claims.audit(self.root, self.src)["status"], "fail", change)
        ev.atomic(self.src, dict(claims=self.doc["claims"][:1]))
        self.assertEqual(claims.audit(self.root, self.src)["status"], "fail")

    def test_certificate_forgery(self):
        for name in ("fixture_only", "paired_mean"):
            fake = dict(self.proof, check=name, ours=1.0)
            ev.atomic(self.root / "replay.json", fake)
            row = dict(
                name=name,
                status="pass",
                layer="L2",
                inputs=ev.input_hashes(self.root, self.paths),
                evidence_file="replay.json",
                sha256=ev.digest(self.root / "replay.json"),
            )
            ev.atomic(self.ap / "DL_LEAN_CERTIFICATES.json", dict(certificates=[row]))
            self.assertEqual(ev.certificates(self.root)["status"], "fail")

    def test_stats(self):
        for rows in ([], [dict(cluster_id=1, ours=1, base=0)], [dict(ours=1, base=0)] * 2):
            ev.atomic(self.src, dict(comparisons=[dict(name="signal", items=rows)]))
            with self.assertRaises(ValueError):
                checks_l3_l4.run_stats_check(self.src)
        ev.atomic(
            self.src,
            dict(
                comparisons=[
                    dict(name="null", items=[dict(cluster_id=i, ours=1, base=1) for i in (0, 1)])
                ]
            ),
        )
        result = checks_l3_l4.run_stats_check(self.src)
        self.assertFalse(result["comparisons"][0]["survives_holm_005"])
        ev.atomic(self.root / "stats.json", result)
        truth_check.record_certificate(
            self.root, "stats_check", "L3", "pass", "", "stats.json", [self.src.name]
        )
        self.assertEqual(ev.certificates(self.root)["status"], "pass")

    def test_auditor(self):
        r = dict(
            worker_sid="worker",
            parent_sid="parent",
            parent_model="gpt-fixture",
            model_used="gemini-fixture",
            cross_model_verified=True,
            receipt=dict(summary="VERDICT=PASS\nmeasured"),
        )
        ev.check_auditor(r)
        for change in [
            dict(worker_reused=True),
            dict(cross_model_verified=False),
            dict(parent_sid="worker"),
            dict(parent_model=None),
            dict(model_used="undocumented"),
            dict(model_used="gpt-alt"),
            dict(turn_count=2),
            dict(pre_row_count=1),
            dict(final_message="VERDICT=FAIL"),
            dict(agent_id="ag-ff", role_name="red-team-skeptic", sandbox="general"),
            dict(receipt=dict(summary="VERDICT=PASS\nVERDICT=FAIL")),
            dict(receipt=dict(summary="VERDICT=UNVERIFIED")),
        ]:
            with self.assertRaises(ValueError):
                ev.check_auditor(dict(r, **change))

    def test_blind(self):
        def run(key, verdict):
            path = self.root / (key + ".txt")
            path.write_text("response " + key)
            return dict(
                artifact=path.name,
                conditions=dict(model="M", effort="high", tools=["read"], budget=1),
                fresh=True,
                session=key,
                version=key,
                verdict=verdict,
                seconds=1,
                cost=None,
                retries=0,
            )

        pairs = [
            dict(old=run("p" + str(i), "FAIL"), new=run("q" + str(i), v))
            for i, v in enumerate(("PASS", "FAIL"))
        ]
        case = dict(
            id="case1",
            family="review",
            inputs=["raw.json"],
            question="Is the evidence sufficient?",
            expected="FAIL",
            reference="known fatal mismatch",
            trials=pairs,
        )
        ev.atomic(
            self.src,
            dict(split="development", changed_factor="skill", custodian="lead", cases=[case]),
        )
        out = self.root / "out"
        self.assertEqual(fe.prepare(self.src, out)["status"], "pass")
        form = fe.read(out / "reader/form.json")
        p = self.root / "judge.json"
        for row in form["rows"]:
            self.assertNotIn("variant", row)
            row.update(
                ratings=dict.fromkeys(fe.AXES, 2),
                decision="narrow",
                confidence="high",
                rationale="evidence insufficient",
            )
        ev.atomic(p, dict(form, grader="human"))
        res = fe.score(self.src, out, [p])
        self.assertEqual(res["decision"], "hold")
        self.assertEqual(res["calibration"]["new"]["false_pass"], 0.5)
        self.assertEqual(res["reliability"]["new"][2]["all_correct"], 0)
        self.assertIsNone(res["case_mean_delta"]["cost"])
        self.assertEqual(fe.score(self.src, out, [p, p])["status"], "fail")
        (out / "reader" / form["rows"][0]["artifact"]).write_text("changed")
        self.assertEqual(fe.score(self.src, out, [p])["status"], "fail")

    def test_diagnostics(self):
        from atlas_dl_lean import checks_l1_l2 as c

        ev.atomic(self.src, {})
        self.assertEqual(c.run_metamorphic_check(self.src)["status"], "fail")
        ev.atomic(self.src, dict(off_switch_max_diff=0))
        self.assertEqual(c.run_metamorphic_check(self.src)["status"], "pass")
        ev.atomic(self.src, dict(grad_norm=1))
        self.assertEqual(c.run_traincheck(self.src)["status"], "warn")
        ev.atomic(self.src, dict(grad_norm=1, trainable_params_changed_count=1))
        self.assertEqual(c.run_traincheck(self.src)["status"], "warn")
        ev.atomic(
            self.src,
            dict(
                steps=[
                    dict(
                        step=i,
                        grad_norm=1,
                        main_loss=1 / i,
                        frozen_params_max_delta=0,
                        trainable_params_changed_count=1,
                    )
                    for i in (1, 2, 3)
                ]
            ),
        )
        self.assertEqual(c.run_traincheck(self.src)["status"], "pass")
        with self.assertRaises(ValueError):
            c.run_eq_check("", "", shapes=[[1]], n_trials=0)

    def test_native_roundtrip(self):
        r = self.root
        for i in (0, 1):
            (r / f"{i}.jsonl").write_text(
                json.dumps(dict(id=i, prompt="independent example " + str(i)))
            )
        (r / "metric.py").write_text("def metric(x): return sum(x)")

        def add(name, layer, paths, report):
            return truth_check.record_certificate(r, name, layer, "pass", "", report, paths)

        for name, layer, paths in (
            ("split_audit", "L3", ["0.jsonl", "1.jsonl"]),
            ("eval_mutate", "L2", ["metric.py"]),
        ):
            report = name + ".json"
            ev.atomic(r / report, ev.recompute(name, [r / k for k in paths]))
            with self.assertRaisesRegex(ValueError, "requires --layer"):
                add(name, "L1", paths, report)
            add(name.replace("_", "-"), layer, paths, report)
            rev = ev.review_id(r, paths)
            self.assertTrue(add(name, layer, [str(r / k) for k in paths], report)["reused"])
            self.assertEqual(rev, ev.review_id(r, paths))
        self.assertEqual(ev.certificates(r)["static_only"], ["eval_mutate"])
        (r / "1.jsonl").write_text(json.dumps(dict(id=0)))
        self.assertEqual(ev.certificates(r)["status"], "fail")
        self.assertEqual(
            ev.recompute("split_audit", [r / "0.jsonl", r / "1.jsonl"])["status"], "fail"
        )

    def test_reject_spoofed_mutations(self):
        (self.root / "metric.py").write_text("print(0)")
        proof = ev.recompute("eval_mutate", [self.root / "metric.py"])
        ev.atomic(self.src, dict(proof, parser_details=dict(pass_count=8)))
        with self.assertRaisesRegex(ValueError, "only file scan"):
            truth_check.record_certificate(
                self.root, "eval_mutate", "L2", "pass", "", self.src.name, ["metric.py"]
            )
