<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

# ![DL-Lean. Run A gets the first two questions right. Run B gets the last two right. Both score 50%.](docs/assets/dl-lean.svg)

<p align="center"><strong>See what the average hides.</strong></p>
<p align="center">
  <a href="docs/guide.md">Guide</a> ·
  <a href="docs/validation.md">Validation</a> ·
  <a href="https://github.com/HongnanLin/DL-Lean/releases">Releases</a> ·
  <a href="https://github.com/HongnanLin/DL-Lean/issues/new/choose">Feedback</a>
</p>

Two runs both score **50%**. Did the model stay the same? In the example above it fixed two mistakes and introduced two new ones. The average hides all four changes.

DL-Lean is a Python toolkit for checking deep learning experiments. It matches predictions by ID, recomputes scores, checks splits and training traces, and traces paper claims back to recorded evidence. The core runs locally with NumPy, without a GPU, account or model download.

## Try it on four examples

Use Python 3.10+ on Linux or WSL. In a fresh environment, install the [release wheel](https://github.com/HongnanLin/DL-Lean/releases/latest) or run the following commands with Git installed.

```bash
python -m venv .venv
source .venv/bin/activate
repo=https://github.com/HongnanLin
python -m pip install \
  "git+$repo/DL-Lean.git@v0.2.2"
atlas-dl-lean demo
```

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

The demo also drops a prediction on purpose. DL-Lean rejects the incomplete comparison instead of silently changing the denominator.

## Bring your own predictions

Export the demo to a **new** directory. Replace the labels and predictions with your own JSON Lines files, keeping the IDs aligned.

```bash
atlas-dl-lean demo --write-to demo-data
atlas-dl-lean paired-exact \
  --plan demo-data/gold.jsonl \
  --ours demo-data/b.jsonl \
  --rival demo-data/a.jsonl
```

| File | One record | Meaning |
| --- | --- | --- |
| `gold.jsonl` | `{"id":1,"label":"yes"}` | Fixed answer key |
| `a.jsonl` | `{"id":1,"prediction":"yes"}` | Baseline |
| `b.jsonl` | `{"id":1,"prediction":"no"}` | Candidate |

Keep unanswered items as `"prediction": null`. A missing or duplicate ID fails the comparison. To check verbatim agreement, include `raw` on both sides. Without it, agreement is reported as `null`.

## Pick a check

| Research question | Start with |
| --- | --- |
| Did a formula or gradient change? | [Numerical checks](docs/guide.md#numerical-checks) · `eq-check`, `grad-check` |
| Did a training step update the right parameters? | [Training traces](docs/guide.md#training-traces) · `traincheck` |
| Are train and test independent? | [Split audit](docs/guide.md#split-audit) · `split-audit` |
| Does the gain survive grouping by source video? | [Paired statistics](docs/guide.md#paired-statistics) · `stats-check` |
| Can I reproduce a video retrieval or highlight score? | [Video evaluation](docs/guide.md#video-evaluation) · `temporal-mr`, `temporal-hl` |
| Can I trace a paper result back to its inputs? | [Evidence workflow](docs/guide.md#evidence-workflow) · `certify`, `claims`, `truth-check` |

Use `atlas-dl-lean registry` for all 16 replay checks. The [end-to-end example](examples/panel_check.py) shows how a calculation can pass while missing calibration still blocks a larger run.

## What we checked

- **QVHighlights** · Replayed 1,550 validation queries from the official sample predictions. All 90 reported retrieval and highlight metrics matched at published precision.
- **GSM8K** · Matched the reference answer extractor on all 1,319 official answers and 4,096 generated strings.
- **Development tests** · Accepted 9 valid cases and rejected 30 deliberately broken ones. These fixtures measure known failure modes only.

See [validation inputs, results and commands](docs/validation.md). These comparisons evaluate the scoring code. They make no claim about a new model’s performance.

## Scope and feedback

DL-Lean runs finite checks. It cannot prove correctness for all inputs or establish scientific novelty. The name reflects an interest in small, replayable checks. The package is written in Python and has no dependency on the Lean proof assistant. Formal review decisions require a separate trusted review system.

[Ask a question](https://github.com/HongnanLin/DL-Lean/issues/new?template=03-question.md), [report a wrong result](https://github.com/HongnanLin/DL-Lean/issues/new?template=01-check.yml) or [suggest a check](https://github.com/HongnanLin/DL-Lean/issues/new?template=02-idea.yml). English and Chinese are welcome. Please use synthetic data.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
