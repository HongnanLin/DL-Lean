# From a prediction file to a checked claim

[简体中文](guide.zh-CN.md) · [Project home](../README.md) · [Validation](validation.md)

The standalone CLI works without a service. Start with a single score, add a comparison if you have matched predictions, and use the project workflow only when you need a persistent record.

## Install from source

Use Linux or WSL with Python 3.10 or later. The evidence writer uses POSIX file locking. If you downloaded the source archive, enter the extracted folder and start at the third command.

```bash
git clone https://github.com/HongnanLin/DL-Lean.git
cd DL-Lean
python -m venv .venv
source .venv/bin/activate
python -m pip install .
atlas-dl-lean --version
atlas-dl-lean demo
```

You can use `python -m atlas_dl_lean` in place of `atlas-dl-lean`. To install the wheel from [Releases](https://github.com/HongnanLin/DL-Lean/releases), use `python -m pip install ./atlas_dl_lean-0.2.2-py3-none-any.whl`. NumPy is the only runtime dependency for the examples. From a checkout, install `'.[images]'` for image hashing or `'.[torch]'` for PyTorch diagnostics.

## Compare answers

Run this in a directory where `demo-data` does not yet exist.

```bash
atlas-dl-lean demo --write-to demo-data
atlas-dl-lean single-exact --plan demo-data/gold.jsonl --ours demo-data/a.jsonl
atlas-dl-lean paired-exact --plan demo-data/gold.jsonl \
  --ours demo-data/b.jsonl --rival demo-data/a.jsonl
```

The plan is a JSONL file with unique string or integer IDs. A reference can contain a string `label` or a nonempty list of accepted `aliases`. Only the reference can set a positive `weight`. Predictions must use matching IDs and types. An unanswered item uses `null` and stays in the denominator. An absent ID is an error. Try it deliberately with this command, which should exit with code 2.

```bash
atlas-dl-lean paired-exact --plan demo-data/gold.jsonl \
  --ours demo-data/incomplete.jsonl --rival demo-data/a.jsonl
```

- `ours`, `rival` and `delta` are weighted scores and their difference. Win and loss counts are per item. A tie can mean that both models were wrong.
- `zero_degradation_audit.decision_flips` counts changes in binary correctness. Different wrong predictions can change the text without changing correctness. Include string `raw` on every prediction for a verbatim comparison.
- Use `single-mean` and `paired-mean` with a numeric `value` field for precomputed per-item quantities. This checks the aggregation only. Keep original outputs to check the metric itself.

## Video evaluation

From the repository root, try four queries on three synthetic videos.

```bash
atlas-dl-lean temporal-mr --plan examples/video/gold.jsonl \
  --ours examples/video/predictions.jsonl
```

The third query ranks a wrong interval first and the exact match second. Recall at rank one uses the first interval. Average precision also credits the second. The fixture gives **R1@0.5 = 0.50** and **mAP = 0.625**. Inspect the [inputs](../examples/video/gold.jsonl) and [ranked predictions](../examples/video/predictions.jsonl).

Match by `qid` and `vid`. Labels use `relevant_windows` with start and end in seconds. Predictions use `pred_relevant_windows` in ranked order, each with start, end and score. For highlight detection, use `temporal-hl` with `relevant_clip_ids`, `saliency_scores` and `pred_saliency_scores`. Keep the official query set intact. Use `reference-panel --help` for the supported reference files.

## Paired statistics

```bash
atlas-dl-lean stats-check --input examples/video/paired.json
```

The [synthetic comparison](../examples/video/paired.json) supplies a second set of scores. Queries 1 and 2 come from the same video, so they must stay together during resampling. There are four items but only three independent clusters. The observed difference is +0.25 and the 95% interval includes zero. This tiny example illustrates the format, not a reliable effect estimate.

For real comparisons, give every item a stable ID, a source-level `cluster_id`, and paired `ours` and `base` values. Include the complete family of named comparisons. DL-Lean uses 4,000 bootstrap draws by default, a two-sided cluster sign-flip test and Holm and Benjamini–Hochberg adjustments. A successful calculation does not imply a significant gain. In a registered project, `pairs` generates inputs from the frozen panel.

## Split audit

```bash
atlas-dl-lean split-audit --split-a dev.jsonl --split-b test.jsonl --group-keys video_id
```

Replace the paths and grouping key with your own. Check the underlying video, patient, document or other source as well as example IDs. Splitting clips from the same video across sets can leak content with no repeated query ID. The optional `--dhash` flag checks image similarity using Pillow. A clean audit only covers the supplied identifiers and representations.

## Numerical checks

For trusted local files, `eq-check` imports two functions and compares outputs. `grad-check` checks gradient behavior. Inspect the files first. These diagnostics and `eval-mutate --parser` execute Python code.

```bash
atlas-dl-lean eq-check --ref ref.py:reference --impl model.py:method --shapes '2,4'
atlas-dl-lean grad-check --fn model.py:method --shape '2,4'
```

For recorded checks, `replay --name eq_check` instead uses the bounded expression evaluator. Give it three ordered `--input` arguments for the JSON specification, reference file and implementation. An example specification is `{"function":"method","reference":"reference","shapes":[[2,4]]}`. Replay exercises more than one shape and checks directional derivatives. A finite test of a small extracted kernel cannot prove equivalence of an entire model.

## Training traces

`OptimizerTrace` records dense parameters in a registered trainable project. Construct the trace before the first forward pass. Wrap the existing optimizer update, without adding another step. For mixed precision, unscale gradients before recording.

```python
from pathlib import Path
from atlas_dl_lean.training import OptimizerTrace

trace = OptimizerTrace(model, project=Path("."), panel_key="primary")
for step, batch in enumerate(batches, 1):
    optimizer.zero_grad(set_to_none=True)
    loss = compute_loss(model, batch)
    loss.backward()
    if step <= 3:
        with trace.step(loss):
            optimizer.step()
    else:
        optimizer.step()
write_predictions(model)
trace.save()
```

Here `model`, `batches`, `compute_loss`, `optimizer` and `write_predictions` belong to your application. The trace temporarily makes CPU copies of parameters. Set `max_snapshot_bytes` for large models. Save after the final prediction file exists. See the [SGD tests](../src/atlas_dl_lean/tests/test_training.py) for disconnected parameters, frozen weights and missing updates.

## Evidence workflow

Run the complete [synthetic example](../examples/panel_check.py) from a checkout. It uses a temporary project and neither starts training nor fabricates a positive review.

```bash
python examples/panel_check.py
```

Three correct answers and one abstention give 0.75. All eight panel obligations pass. A missing official calibration still prevents verification. Dropping the unanswered row fails the score check.

### Before running a new evaluation

The commands below describe stages in a real project. Run them from its root after preparing the corresponding files.

1. Print `atlas-dl-lean benchmark --project . --template`. Fill in the dataset, split, exact checkpoint, budget, prompt, evaluator, scoring unit and source table. List predictions for controlled baselines separately from published values. Freeze with `benchmark --project . --freeze plan.json`. Keep development examples separate from official test data from the start.
2. Use the frozen panel’s `verification` profile to declare its method, scorer and parser. Pin development data, official panel, evaluator and required code/specifications in `.atlas-autopilot/EVAL_LOCK.json`. Register the held-out panel with `sealed-test --project . --action register --name heldout --path gold.jsonl`. Registration records a digest. It cannot observe direct filesystem reads.
3. Use `registry` to find the ordered input requirements. `replay` computes a check. `certify` also stores a passing result with its inputs and digests. For example, `certify --project . --name split_audit --input dev.jsonl --input gold.jsonl`. Record an evaluator scan, applicable parser and kernel checks, and development probes. Prompted methods need unseen-template evidence. Controlled comparisons need locked implementations and fidelity records.
4. Bind a separately measured official baseline to its source excerpt with `calibration-source`. Keep the calibration observations separate from the candidate predictions. Do not tune on official test items. The measured checkpoint `model_id` and published checkpoint `anchor_model_id` in `HARNESS_LOCK.json` must both match the frozen panel’s `backbone`. Use the full official denominator, retain the measured artifact and record both score units.

```bash
atlas-dl-lean obligations --project . --scope scale
atlas-dl-lean truth-check --project . --scope scale --preflight --out-bundle -
```

For a registered, unopened panel with no final prediction files, the first command lists later checks under `deferred`. They have not passed yet. Once the panel has been accessed, the full panel replay applies even at the scale gate. Missing registrations, altered files or repeated access block verification.

### After evaluation

Log the actual evaluation access exactly once with `sealed-test --action access` and a reason. Never reset access history. Register the scores, link measured board rows to raw evidence, and record any applicable training, intervention and paired checks. Batch drift is the absolute difference in locked weighted mean scores, in percentage points. One answer flipping out of 4,000 equal-weight items moves accuracy by 0.025 percentage points. The `batch_changes` counts expose gains and losses even if they cancel. The method-off comparison still uses the largest per-item difference.

```bash
atlas-dl-lean obligations --project . --scope submission
atlas-dl-lean claims --project . --template
atlas-dl-lean truth-check --project . --scope submission --preflight --out-bundle -
```

Use `claims --bind` after linking each claim to its manuscript location, score, comparator and limitations. Only locally paired predictions support paired significance claims. `audit-history --project . --repair-plan` inventories missing evidence read-only. Old projects follow the same requirements.

### Interpreting results

A CLI failure normally returns code 2. Check `detail`, `hard_failures` and the failed obligation’s `remedy`. A preflight is read-only and cannot set `verified=true`. Formal review requires trusted, independent, revision-bound records for the exact scope and target. The standalone distribution does not supply a reviewer, issue computing permissions or read local chat transcripts.
