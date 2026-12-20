"""Public CLI smoke tests. These use a fresh working directory and no user profile."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from atlas_dl_lean import demo, evidence


class DemoTests(unittest.TestCase):
    def test_replay_and_incomplete_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = [sys.executable, "-m", "atlas_dl_lean"]

            def invoke(*args, code=0):
                proc = subprocess.run(
                    [*cli, *args],
                    cwd=root,
                    text=True,
                    capture_output=True,
                    timeout=15,
                    env={
                        "HOME": tmp,
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                    },
                )
                self.assertEqual(proc.returncode, code, proc.stderr)
                return json.loads(proc.stdout)

            result = invoke("demo", "--write-to", "inputs")
            self.assertEqual(result, demo.run())
            self.assertEqual(
                result,
                dict(
                    synthetic=True,
                    n=4,
                    accuracy_a=0.5,
                    accuracy_b=0.5,
                    wins_b=2,
                    losses_b=2,
                    decision_flips=4,
                    missing_row_blocked=True,
                ),
            )
            args = [
                "paired-exact",
                "--plan",
                "inputs/gold.jsonl",
                "--rival",
                "inputs/a.jsonl",
                "--ours",
            ]
            replay = invoke(*args, "inputs/b.jsonl")
            self.assertEqual(replay["zero_degradation_audit"]["decision_flips"], 4)
            self.assertIsNone(replay["zero_degradation_audit"]["raw_text_identical_rate"])
            bad = invoke(*args, "inputs/incomplete.jsonl", code=2)
            self.assertEqual(bad["status"], "fail")
            self.assertIn("missing", bad["detail"])
            with self.assertRaises(FileExistsError):
                demo.run(root / "inputs")

    def test_no_legacy_transcript_lookup(self):
        receipt = dict(
            parent_sid="first",
            worker_sid="second",
            parent_model="gpt-test",
            model_used="gemini-test",
            dispatch_id="fixture",
        )
        with self.assertRaises(ValueError):
            evidence.check_reviewer_identity(receipt)

    def test_video_example(self):
        from atlas_dl_lean import temporal, checks_l3_l4

        root = Path(__file__).resolve().parents[3] / "examples" / "video"
        scores = temporal.score(root / "gold.jsonl", root / "predictions.jsonl")
        self.assertEqual(scores["n"], 4)
        self.assertEqual(scores["metrics"]["R1@0.5"], 0.50)
        self.assertEqual(scores["metrics"]["mAP"], 0.625)
        family = checks_l3_l4.run_stats_check(root / "paired.json")
        self.assertFalse(family["all_significant"])
        result = family["comparisons"][0]
        self.assertEqual((result["n_items"], result["n_clusters"]), (4, 3))
        self.assertAlmostEqual(result["observed_diff"], 0.25)
        self.assertFalse(result["ci95_excludes_zero"])

    def test_trial_count_in_the_figure_matches_the_calculation(self):
        from runpy import run_path
        import xml.etree.ElementTree as ET

        home = Path(__file__).resolve().parents[3]
        run = run_path(str(home / "examples/trial_budget.py"))["run"]
        with tempfile.TemporaryDirectory() as temp:
            report = run(Path(temp).resolve())
        rows = report["results"]
        self.assertEqual([r["attempts"] for r in rows], [1, 20])
        self.assertEqual([r["significant"] for r in rows], [True, False])
        for name in ("trials.svg", "trials.zh-CN.svg"):
            drawing = ET.parse(home / "docs/assets" / name)
            values = {node.text for node in drawing.iter("{http://www.w3.org/2000/svg}text")}
            for row in rows:
                self.assertEqual(row["raw_p"], 2 / 256)
                self.assertIn(str(row["holm_p"]), values)

    def test_both_readmes_match_the_cli(self):
        import re

        home = Path(__file__).resolve().parents[3]
        for name in ("README.md", "README.zh-CN.md"):
            text = (home / name).read_text(encoding="utf-8")
            self.assertIn(f"@v{__import__('atlas_dl_lean').__version__}", text)
            sample = re.search(r"```json\n(.*?)\n```", text, re.DOTALL)
            self.assertEqual(json.loads(sample.group(1)), demo.run())
