"""Regression tests for numerical, evaluation and statistical checks."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "cli.py"


def _run(*args: str) -> tuple[int, dict]:
    if args[0] in {"eq-check", "grad-check"}:
        args = (*args, "--backend", "numpy")
    p = subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True)
    return p.returncode, json.loads(p.stdout)


class TestAtlasDLLean(unittest.TestCase):
    def test_l1_eq_check_catches_parentheses_bug(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "formulas.py"
            f.write_text(
                "import numpy as np\n"
                "def ref_shield(lam):\n"
                "    # Correct ((1 + g0*lam)/beta)^(-1)\n"
                "    g0, tau = 10.0, 0.5\n"
                "    beta = 1.0 + g0 * tau\n"
                "    return beta / (1.0 + g0 * np.abs(lam))\n"
                "def buggy_paper_formula(lam):\n"
                "    # Wrong (1 + g0*lam/beta)^(-1)\n"
                "    g0, tau = 10.0, 0.5\n"
                "    beta = 1.0 + g0 * tau\n"
                "    return 1.0 / (1.0 + (g0 * np.abs(lam)) / beta)\n"
                "def exact_impl(lam):\n"
                "    g0, tau = 10.0, 0.5\n"
                "    beta = 1.0 + g0 * tau\n"
                "    return 1.0 / ((1.0 + g0 * np.abs(lam)) / beta)\n",
                encoding="utf-8",
            )
            rc_bad, res_bad = _run(
                "eq-check",
                "--ref",
                f"{f}:ref_shield",
                "--impl",
                f"{f}:buggy_paper_formula",
                "--shapes",
                "4,8",
            )
            self.assertEqual(rc_bad, 2)
            self.assertEqual(res_bad["status"], "fail")

            rc_ok, res_ok = _run(
                "eq-check",
                "--ref",
                f"{f}:ref_shield",
                "--impl",
                f"{f}:exact_impl",
                "--shapes",
                "4,8",
            )
            self.assertEqual(rc_ok, 0)
            self.assertEqual(res_ok["status"], "pass")

    def test_l1_grad_check_catches_mask_leak_severed_backprop_and_negative_coords(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "ops.py"
            f.write_text(
                "import numpy as np\n"
                "def leaky_lmask(x):\n"
                "    # Leaks index 0 (timestamp token!) into output\n"
                "    return x[:, 0, :] * 0.2 + x[:, 2:, :].sum(axis=1)\n"
                "def clean_lmask(x):\n"
                "    # Strictly zero gradient on masked indices 0, 1\n"
                "    return x[:, 2:, :].sum(axis=1)\n"
                "def severed_ircan(x):\n"
                "    return np.ones((x.shape[0], x.shape[2])) * 2.0\n"
                "def neg_mrope(x):\n"
                "    return np.abs(x) - 5.0\n",
                encoding="utf-8",
            )
            rc1, r1 = _run(
                "grad-check",
                "--fn",
                f"{f}:leaky_lmask",
                "--shape",
                "2,5,4",
                "--masked-indices",
                "0,1",
            )
            self.assertEqual(rc1, 2)
            self.assertTrue(any("MASK_INFORMATION_LEAK" in x for x in r1["failures"]))

            rc2, r2 = _run(
                "grad-check",
                "--fn",
                f"{f}:clean_lmask",
                "--shape",
                "2,5,4",
                "--masked-indices",
                "0,1",
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(r2["masked_grad_leak_max"], 0.0)

            rc3, r3 = _run("grad-check", "--fn", f"{f}:severed_ircan", "--shape", "2,5,4")
            self.assertEqual(rc3, 2)
            self.assertTrue(any("SEVERED_BACKPROP" in x for x in r3["failures"]))

            rc4, r4 = _run(
                "grad-check", "--fn", f"{f}:neg_mrope", "--shape", "2,5,4", "--nonnegative-output"
            )
            self.assertEqual(rc4, 2)
            self.assertTrue(any("NEGATIVE_COORDINATE" in x for x in r4["failures"]))

    def test_l1_traincheck_catches_ewc_dilution_rudder_noop_and_inflora_scale(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tc.json"
            p.write_text(
                json.dumps(
                    {
                        "trainable_params_changed_count": 12,
                        "frozen_params_max_delta": 0.0,
                        "grad_norm": 1.2,
                        "main_loss": 0.4075,
                        "reg_loss": 0.002,
                        "intervention_trigger_rate": 0.03,
                        "adapter_activation_norm_ratio": 18.5,
                    }
                ),
                encoding="utf-8",
            )
            rc, res = _run("traincheck", "--input", str(p))
            self.assertEqual(rc, 2)
            joined = " ".join(res["failures"])
            self.assertIn("REGULARIZER_DILUTED_NOOP", joined)
            self.assertIn("SILENT_NOOP_INTERVENTION", joined)
            self.assertIn("ADAPTER_SCALE_INFLATION", joined)

    def test_l2_metamorphic_catches_placebo_confounder_and_controller_swap(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mm.json"
            p.write_text(
                json.dumps(
                    {
                        "off_switch_max_diff": 0.0,
                        "batch_invariance_max_diff_pp": 1.0,
                        "table1_controller": "Boundary-Only",
                        "table2_controller": "SUB-DecodeOnly",
                        # Odd/even frame-blending confounder: 79.5% of gain remains when history is shuffled!
                        "placebo": {"ours_gain": 14.4, "placebo_gain": 11.4},
                    }
                ),
                encoding="utf-8",
            )
            rc, res = _run("metamorphic", "--input", str(p))
            self.assertEqual(rc, 2)
            joined = " ".join(res["failures"])
            self.assertIn("BATCH_SIZE_SENSITIVITY", joined)
            self.assertIn("CROSS_TABLE_CONTROLLER_SWAP", joined)
            self.assertIn("CONFOUNDER_PROVEN_BY_PLACEBO", joined)

    def test_l2_eval_mutate_catches_case_sensitive_mme_empty_alias_and_ssh_deadlock(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pf = d / "parsers.py"
            pf.write_text(
                "def bad_yesno(txt):\n"
                "    if txt.startswith('Yes'): return 'yes'\n"
                "    if txt.startswith('No') or txt.startswith('no'): return 'no'\n"
                "    if txt == 'yes': return 'unparsed'\n"
                "    return 'yes'  # empty string silently defaults to yes!\n"
                "def bad_alias(pred, aliases):\n"
                "    return any(a in pred for a in aliases)\n",
                encoding="utf-8",
            )
            (d / "run.sh").write_text("(tail -f out.log | sed 's/a/b/') &\n", encoding="utf-8")
            (d / "gen.py").write_text(
                "model.generate(x, eos_token_id=int(tok.eos_token_id))\n", encoding="utf-8"
            )

            rc1, r1 = _run(
                "eval-mutate",
                "--parser",
                f"{pf}:bad_yesno",
                "--mode",
                "yesno",
                "--scan-dir",
                str(d),
            )
            self.assertEqual(rc1, 2)
            joined = " ".join(r1["failures"])
            self.assertIn("CASE_SENSITIVE_YES_PARSER", joined)
            self.assertIn("PREFIX_WORD_BOUNDARY_BUG", joined)
            self.assertIn("EMPTY_INPUT_FALSE_POSITIVE", joined)
            self.assertIn("STATIC_SCAN_FAIL", joined)

            rc2, r2 = _run("eval-mutate", "--parser", f"{pf}:bad_alias", "--mode", "alias_match")
            self.assertEqual(rc2, 2)
            self.assertIn("EMPTY_ALIAS_SUBSTRING_BUG", " ".join(r2["failures"]))

    def test_l3_split_audit_sealed_vault_and_clustered_stats(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tr = d / "train.jsonl"
            te = d / "test.jsonl"
            tr.write_text(
                json.dumps({"id": "1", "context": "CREATE TABLE orders (id INT)", "video_id": "v1"})
                + "\n",
                encoding="utf-8",
            )
            te.write_text(
                json.dumps({"id": "2", "context": "CREATE TABLE orders (id INT)", "video_id": "v1"})
                + "\n",
                encoding="utf-8",
            )

            rc_sa, r_sa = _run("split-audit", "--split-a", str(tr), "--split-b", str(te))
            self.assertEqual(rc_sa, 2)
            self.assertIn("SQL_SCHEMA_LEAKAGE", " ".join(r_sa["failures"]))
            self.assertIn("SPLIT_GROUP_LEAKAGE", " ".join(r_sa["failures"]))

            # Sealed test vault: 1st access PASS, 2nd access FAIL (REPEATED_TEST_PEEK)
            rc_reg, _ = _run(
                "sealed-test",
                "--project",
                str(d),
                "--action",
                "register",
                "--name",
                "holdout",
                "--path",
                str(te),
            )
            self.assertEqual(rc_reg, 0)
            rc_a1, r_a1 = _run(
                "sealed-test",
                "--project",
                str(d),
                "--action",
                "access",
                "--name",
                "holdout",
                "--reason",
                "final eval",
            )
            self.assertEqual(rc_a1, 0)
            self.assertEqual(r_a1["access_count"], 1)
            rc_a2, r_a2 = _run(
                "sealed-test",
                "--project",
                str(d),
                "--action",
                "access",
                "--name",
                "holdout",
                "--reason",
                "second peek",
            )
            self.assertEqual(rc_a2, 2)
            self.assertIn("REPEATED_TEST_PEEK", " ".join(r_a2["failures"]))

            # Clustered bootstrap + Holm-Bonferroni
            sp = d / "stats.json"
            items = [{"cluster_id": f"c{i // 2}", "ours": 1.0, "base": 0.0} for i in range(40)]
            sp.write_text(
                json.dumps(
                    {
                        "comparisons": [
                            {"name": "strong", "items": items},
                            {
                                "name": "null",
                                "items": [
                                    {"cluster_id": f"c{i}", "ours": 0.5, "base": 0.5}
                                    for i in range(20)
                                ],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rc_st, r_st = _run("stats-check", "--input", str(sp), "--n-boot", "500")
            self.assertEqual(rc_st, 0)
            self.assertTrue(r_st["comparisons"][0]["survives_holm_005"])
            self.assertFalse(r_st["comparisons"][1]["survives_holm_005"])

    def test_truth_check_and_bounty_brief_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            ap = proj / ".atlas-autopilot"
            ap.mkdir()
            (proj / "eval.py").write_text("print('ok')\n", encoding="utf-8")
            # Missing everything -> FAIL + emits LEGIBILITY_PROOF_BUNDLE.md
            rc_fail, res_fail = _run(
                "truth-check", "--project", str(proj), "--task-type", "stochastic"
            )
            self.assertEqual(rc_fail, 2)
            self.assertTrue(Path(res_fail["bundle_path"]).is_file())
            self.assertGreaterEqual(len(res_fail["hard_failures"]), 4)

            # Record valid certificate & generate bounty brief
            rc_c, _ = _run(
                "cert-record",
                "--project",
                str(proj),
                "--name",
                "eq_check",
                "--layer",
                "L1",
                "--status",
                "pass",
                "--evidence",
                "max_err=1e-12",
            )
            self.assertEqual(rc_c, 0)
            rc_b, res_b = _run("bounty-brief", "--project", str(proj), "--task-type", "stochastic")
            self.assertEqual(rc_b, 0)
            self.assertIn("atlas-dl-lean truth-check", res_b["bounty_brief"])


if __name__ == "__main__":
    unittest.main()
