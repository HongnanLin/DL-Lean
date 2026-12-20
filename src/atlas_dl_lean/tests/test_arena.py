"""Checks for single-source controls, development ceilings, transfer and literal agreement."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from atlas_dl_lean import arena, evidence as ev, obligations as ob, truth_check as tc, statements
from atlas_dl_lean.tests import training_case, test_published_path as published


def lines(path, items):
    path.write_text("".join(json.dumps(row) + "\n" for row in items))
    return path


class Anchors(unittest.TestCase):
    def setUp(self):
        self.f = f = published.PublishedOnly()
        self.addCleanup(f.doCleanups)
        f.setUp()

    def test_cannot_mix_papers_tables_or_checkpoints(self):
        f = self.f
        frozen = f.d / "BENCHMARK_ANCHOR.json"
        first = ev.digest(frozen)
        for key, wrong in (
            ("publication", "Other paper"),
            ("location", "Table 20"),
            ("location", "Table 2a"),
            ("checkpoint_id", "base-1.1"),
            ("table", "Table 20"),
        ):
            with self.subTest(key=key):
                plan = copy.deepcopy(f.plan)
                target = (
                    plan["neighbors"][0]
                    if key in ("publication", "location")
                    else plan["panels"]["primary"]["anchor"]
                )
                target[key] = wrong
                ev.atomic(f.source, plan)
                with self.assertRaises(ValueError):
                    ev.freeze(f.p, f.source, reason="alternate source")
                self.assertEqual(ev.digest(frozen), first)
        (f.p / "table-source.txt").write_text("Table 2. Other comparison\n")
        self.assertEqual(ev.benchmark(f.p)["status"], "fail")

    def test_single_arm_interval_uses_observations_and_same_percent_unit(self):
        f = self.f
        path = f.d / "RESULTS_BOARD.json"
        doc = json.loads(path.read_bytes())
        ci = ob.board_ci(f.p, ob.profile(f.p, "primary"))
        self.assertFalse(ci["verified"])
        self.assertEqual(ci["fields"], dict(ci_type="self", ci95_low=25.0, ci95_high=100.0))
        doc["arms"][0].update(ci["fields"])
        ev.atomic(path, doc)
        self.assertEqual(ob.inspect(f.p)["status"], "pass")
        for changes in (dict(ci95_low=74.5), dict(ci95_high=1.0), dict(ci_against="published")):
            with self.subTest(changes=changes):
                ev.atomic(path, dict(arms=[dict(doc["arms"][0], **changes)]))
                self.assertIn("results", ob.inspect(f.p)["missing"])

    def test_reported_only_cannot_invent_pairs_or_swap_backbones(self):
        f = self.f
        path = f.d / "RESULTS_BOARD.json"
        doc = json.loads(path.read_bytes())
        for metadata in (
            dict(backbone_id="variant"),
            dict(ci_type="paired", ci95_low=0.1, ci95_high=0.2),
        ):
            with self.subTest(metadata=metadata):
                ev.atomic(path, dict(arms=[dict(doc["arms"][0], **metadata)]))
                self.assertIn("results", ob.inspect(f.p)["missing"])

    def test_known_official_panel_cannot_hide_behind_generic_citation(self):
        f = self.f
        plan = copy.deepcopy(f.plan)
        plan["panels"]["primary"].update(dataset="GSM8K", split="test")
        for neighbor in plan["neighbors"]:
            neighbor["observed"].update(dataset="GSM8K", split="test")
        ev.atomic(f.source, plan)
        ev.freeze(f.p, f.source, reason="exercise explicit test panel identity")
        self.assertEqual(tc.release_calibration(f.p)["status"], "fail")

    def test_each_backbone_requires_its_own_calibration(self):
        f = self.f
        plan = copy.deepcopy(f.plan)
        first = plan["panels"]["primary"]
        second = plan["panels"]["second"] = copy.deepcopy(first)
        second.update(backbone="base-2", eval_panel_id="p2", protocol_fingerprint="toy-2")
        second["anchor"].update(checkpoint_id="base-2")
        second["verification"].update(predictions="outputs-2")
        for neighbor in copy.deepcopy(plan["neighbors"]):
            neighbor.update(id=neighbor["id"] + "-two", panel="second")
            neighbor["observed"].update(backbone="base-2")
            plan["neighbors"].append(neighbor)
        ev.atomic(f.source, plan)
        ev.freeze(f.p, f.source, reason="test two independently calibrated backbones")
        params = dict(file="reference.txt", line=1, quote="Official fixture baseline 50.0 points")
        path = f.d / "HARNESS_LOCK.json"
        doc = json.loads(path.read_bytes())
        doc.update(protocol_fingerprint="toy-panel", eval_panel_id="p1")
        ev.atomic(path, doc)

        def bind():
            tc.bind_calibration(f.p, **params, precision=1, source_unit="points")

        with self.assertRaisesRegex(ValueError, "per frozen panel"):
            bind()
        extra = dict(
            doc,
            model_id="base-2",
            anchor_model_id="base-2",
            eval_panel_id="p2",
            protocol_fingerprint="toy-2",
        )
        entry = dict(
            harness=extra, excerpt=params, source_unit="points", precision=1, check_id="calibration"
        )
        doc.update(additional_calibrations=dict(second=entry))
        ev.atomic(path, doc)
        with self.assertRaisesRegex(ValueError, "predictions reused"):
            bind()
        lines(
            f.p / "other-answers",
            [dict(id=i, prediction="yes" if i >= 50 else "no") for i in range(100)],
        )
        tc.certify(f.p, "single_exact", ["calibration-set.jsonl", "other-answers"], "second-run")
        entry["check_id"] = "second-run"
        ev.atomic(path, doc)
        bind()
        self.assertEqual(tc.release_calibration(f.p)["status"], "pass")
        extra["protocol_fingerprint"] = "other-protocol"
        ev.atomic(path, doc)
        self.assertEqual(tc.release_calibration(f.p)["status"], "fail")

    def test_release_requires_same_checkpoint(self):
        f = self.f
        path = f.d / "HARNESS_LOCK.json"
        doc = json.loads(path.read_bytes())
        for key, wrong in (("anchor_model_id", "base-2"), ("model_id", "base-2")):
            ev.atomic(path, dict(doc, **{key: wrong}))
            with self.assertRaisesRegex(ValueError, "anchor_model_id"):
                tc.bind_calibration(
                    f.p,
                    file="reference.txt",
                    line=1,
                    quote="Official fixture baseline 50.0 points",
                    source_unit="points",
                    precision=1,
                )

    def test_historical_two_point_threshold_cannot_relax_one_and_a_half(self):
        doc = json.loads((self.f.d / "HARNESS_LOCK.json").read_bytes())
        for gap, ok in ((1.49, True), (1.5, True), (1.51, False), (1.999, False)):
            checked = tc.calibration_metadata(
                dict(doc, max_gap_pp=2, measured_score=0.5 + gap / 100)
            )
            self.assertEqual(checked["status"] == "declared", ok, checked)
        self.assertEqual(
            tc.calibration_metadata(dict(doc, max_gap_pp=0.5, measured_score=0.51))["status"],
            "fail",
        )

    def test_unbound_zero_degradation_claim_blocked(self):
        f = self.f
        paper = f.p / "paper/table.tex"
        original = paper.read_text()
        for text in ("We claim zero degradation.", "输出完全一致。", "零退化。"):
            paper.write_text(original + text + "\n")
            self.assertEqual(self._audit()["status"], "fail")

    def _audit(self):
        from atlas_dl_lean import claims

        return claims.audit(self.f.p, self.f.manifest)


class Arena(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.panel = lines(self.p / "dev", [dict(id=i, label="yes") for i in range(100)])
        self.base = self.pred("base", 60)
        self.upper = self.pred("upper", 62)
        self.header = dict(
            checkpoint_id="base-v2",
            eval_panel_id="panel",
            protocol_fingerprint="p",
            metric_name="accuracy",
            direction="higher",
            scorer="exact",
            mode="gated",
        )
        self.probe = dict(
            self.header,
            schema=arena.SPECS["ceiling_probe"],
            probe_kind="always_on",
            elapsed_seconds=899,
        )
        self.shift = dict(
            self.header,
            schema=arena.SPECS["template_shift"],
            seen_templates=["seen {input}"],
            unseen=[
                dict(template=f"{k} {{input}}", name=k, source="Benchmark appendix")
                for k in ("A", "B")
            ],
        )

    def pred(self, name, correct, fire=90, trunc=2, format_errors=0):
        return lines(
            self.p / name,
            [
                dict(
                    id=i,
                    prediction="yes" if i < correct else "no",
                    truncated=i < trunc,
                    format_or_neither_error=i < format_errors,
                    fired=i < fire,
                )
                for i in range(100)
            ],
        )

    def probe_check(self, **patch):
        ev.atomic(self.p / "probe", dict(self.probe, **patch))
        return ev.recompute("ceiling_probe", [self.p / "probe", self.panel, self.base, self.upper])

    def test_two_points_headroom_and_direction(self):
        value = self.probe_check()
        self.assertEqual((value["status"], value["headroom_pp"]), ("pass", 2))
        self.pred("upper", 61)
        self.assertEqual(self.probe_check()["status"], "fail")
        for name, val in (("base", 0.6), ("upper", 0.55)):
            lines(self.p / name, [dict(id=i, value=val) for i in range(100)])
        value = self.probe_check(
            direction="lower", scorer="mean", mode="fixed", metric_name="normalized_error"
        )
        self.assertEqual(value["status"], "pass")
        self.assertAlmostEqual(value["headroom_pp"], 5)

    def test_limit_format_and_truncation(self):
        self.pred("base", 60, trunc=31, format_errors=51)
        self.assertEqual(self.probe_check()["status"], "fail")
        self.pred("base", 60, trunc=30, format_errors=51)
        self.assertTrue(self.probe_check(elapsed_seconds=900)["high_truncation"])
        for value in (True, -1, 0, 901):
            with self.assertRaises(ValueError):
                self.probe_check(elapsed_seconds=value)

    def shift_check(self, **patch):
        ev.atomic(self.p / "shift", dict(self.shift, **patch))
        return ev.recompute("template_shift", [self.p / "shift", self.panel, self.base, self.upper])

    def test_unique_unseen_templates_and_denominator(self):
        for text in ("b {input}", "seen    {input}", "", "TBD"):
            rows = copy.deepcopy(self.shift["unseen"])
            rows[0]["template"] = text
            with self.assertRaises(ValueError):
                self.shift_check(unseen=rows)
        with self.assertRaises(ValueError):
            self.shift_check(unseen=self.shift["unseen"][:1])
        lines(self.upper, [dict(id=0, prediction="yes", fired=True)])
        with self.assertRaises(ValueError):
            self.shift_check()

    def test_worst_unseen_score_and_activation(self):
        self.pred("upper", 72, fire=70)
        decision = self.shift_check()
        self.assertEqual(
            (decision["status"], decision["unseen_count"], decision["worst_score_pp"]),
            ("pass", 2, 60),
        )
        self.assertTrue(decision["low_activation"])
        self.pred("upper", 100, fire=69)
        self.assertEqual(self.shift_check()["status"], "fail")
        self.assertEqual(self.shift_check(mode="prompted")["status"], "pass")
        result = tc.certify(self.p, "template_shift", ["shift", "dev", "base", "upper"])
        self.assertTrue(result["certified"])
        self.pred("upper", 99)
        self.assertEqual(ev.certificates(self.p)["status"], "fail")

    def test_same_accuracy_is_not_zero_degradation(self):
        ours = lines(
            self.p / "our",
            [dict(id=i, prediction="yes" if i < 50 else "no", raw=str(i)) for i in range(100)],
        )
        rival = lines(
            self.p / "rival",
            [
                dict(id=i, prediction="yes" if i >= 50 else "no", raw=str(i) + " ")
                for i in range(100)
            ],
        )
        proof = ev.recompute("paired_exact", [self.panel, ours, rival])
        self.assertEqual(proof["delta"], 0)
        agreement = proof["zero_degradation_audit"]
        self.assertEqual(
            (agreement["decision_flips"], agreement["raw_text_identical_rate"]), (100, 0)
        )
        self.assertFalse(agreement["exact_text_zero_diff"])
        entry = dict(neighbor="A", relation="tie", direction="higher", shown=0, agreement=agreement)
        statements._statement(
            "We match A (100/100 decision flips, 0/100 identical raw outputs).", [entry], "test"
        )
        with self.assertRaises(ValueError):
            statements._statement(
                "We match A (0/100 decision flips, 0/100 identical raw outputs).", [entry], "test"
            )
        proof = ev.recompute("paired_exact", [self.panel, self.base, self.upper])
        self.assertIsNone(proof["zero_degradation_audit"]["raw_text_identical_rate"])

    def training_arms(self):
        return [
            dict(
                track="R1",
                metric_name="R1",
                direction="higher",
                eval_panel_id="official",
                role=r,
                arm_id=k,
                score=s,
            )
            for r, k, s in (
                ("candidate", "method", 0.84),
                ("native", "frozen", 0.70),
                ("rival", "rival", 0.80),
            )
        ]

    def test_intervals_and_backbones_bound_to_measured_controls(self):
        training_case.prepare(self.p, self.training_arms())
        path = self.p / ".atlas-autopilot/RESULTS_BOARD.json"
        doc = json.loads(path.read_bytes())
        valid = dict(ci_type="paired_clustered", ci_against="rival", ci95_low=0.04, ci95_high=0.04)
        calculated = ob.board_ci(self.p, ob.profile(self.p, "primary"))
        self.assertEqual(calculated["fields"], dict(valid, paired_vs_rival=valid))
        doc["arms"][0].update(calculated["fields"])
        ev.atomic(path, doc)
        self.assertEqual(ob.inspect(self.p)["status"], "pass")
        for index, damage, missing in (
            (0, dict(ci95_high=0.05), "stats_check"),
            (0, dict(ci95_low=-0.01), "stats_check"),
            (0, dict(ci_type="self"), "stats_check"),
            (0, dict(ci_against="other"), "stats_check"),
            (0, dict(paired_vs_rival=dict(valid, ci95_low=0.03)), "stats_check"),
            (0, dict(paired_vs_unknown=valid), "stats_check"),
            (0, dict(backbone_id="other-base"), "results"),
            (2, dict(backbone_id="base-new"), "results"),
            (1, dict(backbone_id="different"), "metamorphic"),
        ):
            with self.subTest(index=index, damage=damage):
                bad = copy.deepcopy(doc)
                bad["arms"][index].update(damage)
                ev.atomic(path, bad)
                self.assertIn(missing, ob.inspect(self.p)["missing"])
        for index, score, missing in ((0, 0.840001, "results"), (1, 0.1, "metamorphic")):
            with self.subTest(score=score):
                bad = copy.deepcopy(doc)
                row = bad["arms"][index]
                file = self.p / (row["arm_id"] + ".json")
                old = file.read_bytes()
                ev.atomic(file, dict(metric=score))
                row.update(score=score, artifact_sha256=ev.digest(file))
                ev.atomic(path, bad)
                self.assertIn(missing, ob.inspect(self.p)["missing"])
                file.write_bytes(old)

    def test_ci_units_direction_and_correlated_samples(self):
        grouped = dict(
            name="A", n_clusters=2, n_items=4, observed_diff=-0.1, cluster_ci95=[-0.15, 0]
        )
        single = dict(
            name="B", n_clusters=4, n_items=4, observed_diff=-0.2, cluster_ci95=[-0.25, -0.05]
        )
        results = dict(comparisons=[single, grouped])
        arm = dict(ci_type="paired_clustered", ci_against="A", ci95_low=-15, ci95_high=0)
        panel = dict(unit="percent", direction="lower")
        ob._paired_intervals(arm, panel, results)
        for fields in (
            dict(ci_type="paired"),
            dict(ci95_high=-1e-9),
            dict(ci95_low=-0.15),
            dict(ci_against="B"),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ob._paired_intervals(dict(arm, **fields), panel, results)
        ob._paired_intervals(
            dict(ci_type="paired", ci_against="B", ci95_low=-25, ci95_high=-5),
            dict(panel, direction="higher"),
            results,
        )

    def test_prompted_panel_requires_replayed_unseen_variants(self):
        training_case.prepare(self.p, self.training_arms(), prompted=True)
        self.assertEqual(ob.inspect(self.p)["status"], "pass")
        proof = tc.certify(
            self.p, "template_shift", ["shift.json", "development", "variant-1", "variant-0"]
        )
        self.assertTrue(proof["certified"])
        self.assertIn("template_shift", ob.inspect(self.p)["missing"])

    def test_f6_controlled_port_sites_and_hashes(self):
        from atlas_dl_lean import inventory

        plan = training_case.prepare(self.p, self.training_arms())
        card = self.p / ".atlas-autopilot" / "BASELINE_FIDELITY.json"
        lock_file = card.parent / "EVAL_LOCK.json"
        lock = json.loads(lock_file.read_bytes())["files"]
        spec = json.loads(card.read_bytes())
        row = spec["baselines"][0]
        row.update(source_architecture="pre-ln", target_architecture="post-ffn-ln")
        plan["neighbors"][0]["cross_architecture"] = True
        ev.atomic(card, spec)
        with self.assertRaises((ValueError, KeyError)):
            inventory.controlled(self.p, plan, "primary", lock)
        model = self.p / "modeling_new.py"
        code = ["hidden = self.mlp(x)", "normed = self.norm(hidden)", "return normed + residual"]
        model.write_text("def block(self, x, residual):\n    " + "\n    ".join(code) + "\n")
        lock[model.name] = ev.digest(model)
        audit = dict(
            file=model.name,
            placement="before_norm",
            rationale="bind source order in a small fixture",
        )
        for i, name in enumerate(("hook", "normalization", "residual")):
            audit[name] = dict(line=i + 2, quote=code[i])
        row["hook_norm_audit"] = audit
        ev.atomic(card, spec)
        inventory.controlled(self.p, plan, "primary", lock)
        audit["placement"] = "after_norm"
        ev.atomic(card, spec)
        with self.assertRaisesRegex(ValueError, "order"):
            inventory.controlled(self.p, plan, "primary", lock)
        audit["placement"] = "before_norm"
        ev.atomic(card, spec)
        model.write_text(model.read_text() + "\n# changed\n")
        with self.assertRaisesRegex(ValueError, "locked target"):
            inventory.controlled(self.p, plan, "primary", lock)
        self.assertIn("control_fidelity", ob.inspect(self.p)["missing"])

    def test_probe_binds_to_identity_and_development(self):
        plan = training_case.prepare(self.p, self.training_arms())
        panel = plan["panels"]["primary"]
        self.assertEqual(ob.inspect(self.p)["status"], "pass")
        path = self.p / "ceiling.json"
        ev.atomic(path, dict(json.loads(path.read_bytes()), checkpoint_id="other"))
        result = tc.certify(
            self.p, "ceiling_probe", ["ceiling.json", "development", "dev-base", "dev-upper"]
        )
        self.assertTrue(result["certified"])
        self.assertIn("ceiling_probe", ob.inspect(self.p)["missing"])
        with self.assertRaisesRegex(ValueError, "prompt protocol"):
            ob.validate(dict(panel, prompt_decode="greedy"), ["rival"])
