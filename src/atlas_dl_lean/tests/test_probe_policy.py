"""A recorded promising exploratory result is distinct from scale or submission."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_dl_lean import probe_policy as policy


class PanelComparison(unittest.TestCase):
    def test_probe_files_match_the_same_digest_without_file_digest(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        compat = SimpleNamespace(sha256=hashlib.sha256)
        data = b"a" * (1 << 20) + b"final chunk"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "sample.bin"
            path.write_bytes(data)
            expected = {path.name: hashlib.sha256(data).hexdigest()}
            self.assertEqual(policy.file_digests(root, [path.name]), expected)
            with (
                patch.object(policy, "hashlib", compat),
                patch.object(policy.evidence, "hashlib", compat),
            ):
                self.assertEqual(policy.file_digests(root, [path.name]), expected)
                self.assertEqual(policy.evidence.digest(path), expected[path.name])

    def setUp(self):
        self.native = dict(
            track="dev",
            metric_name="score",
            direction="higher",
            role="native",
            arm_id="base",
            eval_panel_id="valid",
            score=4,
            protocol_fingerprint="p",
            n_samples=40,
        )
        self.candidate = dict(self.native, role="candidate", arm_id="main", idea_id="A", score=6)
        self.peer = dict(self.native, role="control", arm_id="simple", score=5)

    def choose(self, *arms, **filters):
        tracks = policy.summary(dict(arms=list(arms)))
        return policy.select(tracks, "A", "score", 6, 4, selectors=filters)

    def test_no_comparator_means_unknown_for_both_comparisons(self):
        row, errors = self.choose(self.candidate)
        self.assertTrue(errors)
        self.assertFalse(row["eligible_for_promising"])
        for key in ("beats_native", "beats_all_rivals", "ci_excludes_zero"):
            self.assertIsNone(row[key])

    def test_no_unmeasured_rivals_or_interval_described_as_success(self):
        row, errors = self.choose(self.candidate, self.native)
        self.assertEqual(errors, [])
        self.assertTrue(row["beats_native"])
        self.assertIsNone(row["beats_all_rivals"])
        self.assertIsNone(row["ci_excludes_zero"])
        self.assertTrue(row["ci_missing_real_eval"])

    def test_scope_must_match_every_field(self):
        for name, value in (
            ("track", "foreign"),
            ("direction", "lower"),
            ("eval_panel_id", "test"),
            ("protocol_fingerprint", "other"),
            ("backbone_id", "large"),
            ("score", 3),
            ("metric_name", "unrelated"),
            ("score", True),
        ):
            with self.subTest(field=name, value=value):
                self.assertTrue(self.choose(self.candidate, {**self.native, name: value})[1])

    def test_tied_scores_need_explicit_pair(self):
        other = [dict(a, eval_panel_id="extra") for a in (self.candidate, self.native)]
        tied = dict(self.native, role="rival", arm_id="tied")
        data = [self.native, self.candidate, tied, *other]
        self.assertTrue(self.choose(*data)[1])
        self.assertTrue(self.choose(*data, eval_panel_id="valid")[1])
        picked, errors = self.choose(*data, eval_panel_id="valid", baseline_arm_id="tied")
        self.assertEqual(errors, [])
        self.assertEqual(policy.binding(picked)["baseline_arm_id"], "tied")
        self.assertTrue(self.choose(*data, eval_panel_id="valid", baseline_arm_id="absent")[1])
        self.assertTrue(
            self.choose(
                *data, dict(self.peer, score=7), eval_panel_id="valid", baseline_arm_id="base"
            )[1]
        )

    def test_paired_direction_and_observed_interval(self):
        for extra in (
            dict(ci95_low=1),
            dict(ci_type="self"),
            dict(ci95_low=3, ci95_high=2),
            dict(ci95_low=0, ci95_high=3),
            dict(ci95_low=-2, ci95_high=-1),
            dict(ci95_low=False, ci95_high=1),
        ):
            with self.subTest(extra=extra):
                self.assertTrue(self.choose(dict(self.candidate, **extra), self.native)[1])
        for direction, base, lo, hi in (("lower", 8, -3, -1), ("higher", 4, 1, 3)):
            arms = [
                dict(
                    self.candidate, direction=direction, ci95_low=lo, ci95_high=hi, ci_type="paired"
                ),
                dict(self.native, direction=direction, score=base),
            ]
            row, errors = policy.select(policy.summary(dict(arms=arms)), "A", "score", 6, base)
            self.assertFalse(errors)
            self.assertTrue(row["ci_excludes_zero"])

    def test_late_edit_does_not_reuse_a_frozen_result(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        meta = root / ".atlas-autopilot"
        meta.mkdir()
        (root / "eval.txt").write_text("eval")
        (meta / "EVAL_LOCK.json").write_text(
            json.dumps(
                dict(
                    schema="atlas.autopilot-evallock@1",
                    files={"eval.txt": hashlib.sha256(b"eval").hexdigest()},
                )
            )
        )
        for arm in (self.candidate, self.native):
            p = root / (arm["arm_id"] + ".json")
            p.write_text(json.dumps(dict(metric=arm["score"], other=2)))
            arm.update(
                metric_verified=True,
                metric_source=p.name + "#metric",
                evidence_paths=[p.name],
                artifact_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
        log = root / "paired.log"
        log.write_text("paired")
        doc = dict(arms=[self.candidate, self.native])
        tracks = policy.summary(doc)
        row, errors = self.choose(*doc["arms"])
        self.assertFalse(errors)
        gate = dict(
            enforced=True,
            passed=True,
            missing=[],
            version=policy.VERSION,
            comparison=policy.binding(row),
            paired_files_sha256=policy.pair_digests(root, tracks, row),
            context=policy.context(root, tracks, row, 40),
            evidence_sha256=policy.file_digests(root, [log.name]),
        )
        probe = dict(
            gate_audit=gate,
            metric_name="score",
            evidence_paths=[log.name],
            rival_check="paired",
            method_score=6,
            baseline_score=4,
            delta=2,
            n_samples=40,
        )
        self.assertFalse(policy.confirm_pair(root, tracks, "A", probe))
        self.candidate["summary"] = "typo fixed"
        self.assertFalse(policy.confirm_pair(root, policy.summary(doc), "A", probe))
        for changes in (
            dict(n_samples=1),
            dict(delta=-2),
            dict(rival_check=""),
            dict(gate_audit=dict(gate, enforced=False)),
            dict(gate_audit=dict(gate, enforced="true")),
        ):
            self.assertTrue(policy.confirm_pair(root, tracks, "A", dict(probe, **changes)))
        self.candidate["metric_source"] = "main.json#other"
        with self.assertRaises(ValueError):
            policy.pair_digests(root, tracks, row)
        self.candidate["metric_source"] = "main.json#metric"
        log.write_text("new")
        self.assertTrue(policy.confirm_pair(root, tracks, "A", probe))
        log.write_text("paired")
        self.assertFalse(policy.confirm_pair(root, tracks, "A", probe))
        (root / "base.json").write_text('{"metric":4}')
        self.assertTrue(policy.confirm_pair(root, tracks, "A", probe))
