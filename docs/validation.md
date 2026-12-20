# What was validated

[简体中文](validation.zh-CN.md) · [Project home](../README.md) · [Guide](guide.md)

The reference checks below compare **evaluators** using existing or synthetic predictions. They do not establish model quality, novelty or general error-detection rates. The reports contain aggregates and input digests. Public datasets, third-party code and model weights are separate.

## Tested environments for 1.0.1

| Linux, CPU | NumPy | Tests passed |
| --- | --- | --- |
| Python 3.10.21 | 1.24.0 | 218 tests |
| Python 3.12.3 | 1.26.4 | 218 tests |
| Python 3.13.2 | 2.2.6 | 238 tests and 358 subtests with PyTorch 2.8.0+cpu |

The first two environments ran without PyTorch. In each, `unittest` started 232 tests. It recorded 218 passes and 14 individual skips. It also skipped the entire `OptimizerTests` class at setup, before its six tests started. That accounts for the 15 skip records in the log. The third environment ran all 238 tests with pytest and CPU PyTorch.

The [trial example](../examples/trial_budget.py) and both README outputs are checked against code. The 1.0.1 runs also reproduced the development, gradient and statistical reports below. The external dataset comparisons are retained from earlier validation and identified by input digest.

## Reference comparisons

| Check | Inputs | Result |
| --- | --- | --- |
| [QVHighlights](validation/qvhighlights.json) | 1,550 validation queries from 474 source videos | All 84 moment retrieval and 6 highlight metrics match the published sample report at its displayed precision |
| [GSM8K](validation/gsm8k.json) | 1,319 official answers + 4,096 generated strings | Reference answer extraction agrees on all inputs |
| [Gradients](validation/gradients.json) | Six small float64 CPU kernels | 72 forward comparisons, 24 PyTorch gradchecks and 132 vector–Jacobian products passed |
| [Paired tests](validation/statistics.json) | 48 sign-flip comparisons and 8 weighted cluster settings | Checked against SciPy and an independent calculation, with absolute tolerance 5.1 × 10⁻⁷ |
| [Development cases](validation/development.json) | 9 valid and 30 deliberately invalid fixtures | All valid fixtures accepted and all invalid fixtures rejected |

### Video scores

With the [Moment-DETR sample predictions](https://github.com/jayleicn/moment_detr/tree/b7e553ac3b0c898ee6b85e03ee507c064eab89ca/standalone_eval), full validation R1@0.5 is 53.94%, R1@0.7 is 34.84% and mAP is 32.20%. For Very Good highlights, Hit@1 is 55.55% and mAP is 35.65%. Query counts in the length ranges can overlap. Only the full-panel denominator is used for headline results.

The fixture contains 13 short saliency sequences and two queries with out-of-duration predictions. Matching the reference includes its treatment of these cases. The [reference panel checks](validation/panels.json) also exercise reordered rows and corrupted inputs.

### What a pass means

The [four-item demo](../src/atlas_dl_lean/demo.py) catches an omitted ID. The [registered example](validation/example.json) shows a different failure. All panel checks pass, but calibration is missing. Separate [regression cases](../src/atlas_dl_lean/tests/test_release_scopes.py) cover unopened panels, duplicate access, stale reviews, weighted batch drift, offsetting changes and method-off mismatches.

## Reproduce the checks

In a fresh checkout, run from the repository root. Install a CPU build of PyTorch appropriate to your machine for the gradient and GSM8K reference checks. The ordinary demo needs neither PyTorch nor third-party datasets.

```bash
python -m pip install -e '.[test,validation,torch]'
python -m pytest -q
python examples/panel_check.py
python scripts/regression_cases.py --require-clean
python scripts/verify_gradients.py
python scripts/verify_statistics.py
```

For the external comparisons, prepare trusted copies of [grade-school-math](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) and [Moment-DETR](https://github.com/jayleicn/moment_detr/tree/b7e553ac3b0c898ee6b85e03ee507c064eab89ca). Set `GSM` to the former checkout and `MR` to the latter. Set `QV` to the path of the official [QVHighlights](https://qvhighlights.com/) validation annotation file `highlight_val_release.jsonl`. The two reference scripts execute code from the specified, digest-checked revisions.

```bash
GOLD="$GSM/grade_school_math/data/test.jsonl"
EVAL="$MR/standalone_eval"
python scripts/verify_references.py "$GOLD" "$QV"
python scripts/verify_gsm8k.py "$GSM/grade_school_math/dataset.py" "$GOLD"
python scripts/verify_qvhighlights.py "$EVAL" "$QV" "$EVAL/sample_val_preds.jsonl"
```

Check file digests and library versions in the linked JSON reports before comparing results. `scripts/check_wheel.py` separately builds and tests an isolated wheel using installed build tools. See [contributing](../CONTRIBUTING.md).
