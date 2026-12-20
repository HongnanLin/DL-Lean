<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

# ![DL-Lean — A and B both score 50%. B fixes two answers and breaks two others.](docs/assets/dl-lean.svg)

<p align="center">
  <a href="#quick-start">Start</a> ·
  <a href="docs/guide.md">Guide</a> ·
  <a href="docs/validation.md">Validation</a> ·
  <a href="https://github.com/HongnanLin/DL-Lean/releases/tag/v1.0.1">v1.0.1</a> ·
  <a href="LICENSE">MITNC-1.0</a>
</p>

**DL-Lean checks the evidence behind a deep learning result.** Give it an answer key and two prediction files. It matches examples by ID, recomputes scores and counts gains and losses on the same examples. You can also check training traces, record evaluation attempts and link paper claims to their inputs.

The core runs locally with Python 3.10+ and NumPy on Linux or WSL. The examples below use synthetic data and run on CPU.

## Quick start

Install the [release wheel](https://github.com/HongnanLin/DL-Lean/releases/download/v1.0.1/atlas_dl_lean-1.0.1-py3-none-any.whl) or run these commands with Git installed.

```bash
python -m venv .venv
source .venv/bin/activate
repo=https://github.com/HongnanLin
python -m pip install \
  "git+$repo/DL-Lean.git@v1.0.1"
atlas-dl-lean demo
```

Look for **`decision_flips: 4`**. Both models get two questions right, but they get different questions right. The demo also removes one prediction. DL-Lean rejects that file to keep the denominator fixed.

<details>
<summary>See the complete output</summary>

```json
{
  "synthetic": true,
  "n": 4,
  "accuracy_a": 0.5,
  "accuracy_b": 0.5,
  "wins_b": 2,
  "losses_b": 2,
  "decision_flips": 4,
  "missing_row_blocked": true
}
```

</details>

## Compare your own runs

Write the four-example dataset to a **new** directory, then run the same comparison on disk.

```bash
atlas-dl-lean demo --write-to demo-data
atlas-dl-lean paired-exact \
  --plan demo-data/gold.jsonl \
  --ours demo-data/b.jsonl \
  --rival demo-data/a.jsonl
```

Replace these files with your own JSON Lines records. Keep one row per ID in each file.

| File | First row | Role |
| --- | --- | --- |
| `gold.jsonl` | `{"id":1,"label":"yes"}` | Answer key |
| `a.jsonl` | `{"id":1,"prediction":"yes"}` | Baseline |
| `b.jsonl` | `{"id":1,"prediction":"no"}` | Candidate |

An unanswered item stays in the file as `"prediction": null`. Missing or duplicate IDs fail the comparison. Include `raw` on both sides to compare text verbatim. Without it, text agreement is unknown.

Only have one set of predictions? Use [`single-exact`](docs/guide.md#compare-answers). For video retrieval or highlights, try the [four-query video example](docs/guide.md#video-evaluation).

## What changes when you count every attempt?

Suppose a selected run wins on all eight independent clusters. Under the two-sided sign-flip test, only two of 256 sign patterns are this extreme. That gives a raw p-value of **0.0078125**.

Now suppose you tried 20 configurations on the same data and reported one. The paired predictions stay the same. DL-Lean uses the recorded attempts to adjust for selection.

![Holm-adjusted p is 0.007812 after one attempt and 0.15625 after twenty. Only the first is below 0.05.](docs/assets/trials.svg)

At a 0.05 threshold, the win no longer clears the test. Run [`python examples/trial_budget.py`](examples/trial_budget.py) from a checkout to reproduce both rows. [How attempts are counted](docs/guide.md#record-evaluations)

## Choose a check

| Question | Where to start |
| --- | --- |
| Did a development result enter the main table? | [Panel rules](docs/guide.md#record-evaluations) · `greenhouse-guard` |
| Did the implementation change the math? | [Numerical checks](docs/guide.md#numerical-checks) · `eq-check`, `grad-check`, `property-check` |
| Which parameters actually updated? | [Training traces](docs/guide.md#training-traces) · `traincheck` |
| Could overlap or a shortcut explain the score? | [Data checks](docs/guide.md#split-audit) · `split-audit`, `shortcut-audit` |
| Do multiple queries share a source video? | [Grouped statistics](docs/guide.md#paired-statistics) · `stats-check` |
| Can a reader trace a paper claim to its inputs? | [Evidence and review](docs/guide.md#independent-review) · `claims`, `cold-audit-pack`, `truth-check` |

`atlas-dl-lean registry` lists 18 replay checks and their ordered inputs. [The panel example](examples/panel_check.py) shows why eight successful checks can still leave an official baseline unverified.

## What has been validated?

- [QVHighlights](docs/validation/qvhighlights.json) · 1,550 validation queries. All 84 retrieval and 6 highlight metrics agreed with the reference report at its displayed precision.
- [GSM8K](docs/validation/gsm8k.json) · The answer extractor matched the reference on 1,319 official answers and 4,096 generated strings.
- [Development cases](docs/validation/development.json) · 9 valid inputs accepted and 30 deliberately broken inputs rejected.

These checks test evaluators and specific failure modes. [Validation methods and limitations](docs/validation.md) describe each comparison and how to rerun it.

DL-Lean checks recorded evidence. It cannot observe unlogged trials, prove correctness for every input or decide whether an idea is novel. Literature overlap is advisory. Formal decisions require an independent reviewer and a trusted record of the review. The package runs in Python without the Lean proof assistant.

## License and feedback

Starting with v1.0.1, the source is available under [MIT + NO CLAUDE 1.0](LICENSE) (`LicenseRef-MITNC-1.0`). It excludes Anthropic and the parties defined in Section 2. Section 2 also covers redistribution and independent use. Earlier tagged releases keep their original terms.

[Report a discrepancy](https://github.com/HongnanLin/DL-Lean/issues/new?template=01-check.yml) · [Suggest a check](https://github.com/HongnanLin/DL-Lean/issues/new?template=02-idea.yml) · [Ask a question](https://github.com/HongnanLin/DL-Lean/issues/new?template=03-question.md) · [Contribute](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

English and Chinese are welcome. Please share only minimal synthetic examples.
