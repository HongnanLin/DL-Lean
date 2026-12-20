"""Mandatory, panel-specific obligations for both historical and new releases.

No project can choose its own list of required certificates. The immutable
benchmark describes what was measured. The verifier derives the checks, joins
them on the actual files and reports why every missing obligation is blocking.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from ... import arena, comparison_protocol as protocol, evidence as ev, checks_l3_l4 as split
from ...documents import loads
from ...single import read
from ...core.obligations import derive, unique_evidence

SCHEMA = "atlas.verification@1"
METHODS = ("evaluation", "inference", "trainable")
SCORERS = ("exact", "mean", *ev.TEMPORAL)
PARSERS = ("native", "yesno", "mc", "alias_match", "gsm8k")
BASE = ("development", "panel", "evaluator", "predictions", "unit_key")
PATHS = ("implementation", "reference", "telemetry", "interventions")
NO_TRAIN = {"none", "no", "frozen", "training-free", "zero-shot", "无", "免训练"}
NEXT = {
    "protocol": "benchmark --upgrade-template (new projects: --template), fill panels.*.verification and --freeze PLAN --reason REASON",
    "eval_lock": "lock the development set, evaluation panel, evaluator and any kernels/specs",
    "split_audit": "replay split_audit on development and the locked evaluation panel, in order",
    "reference_panel": "check the original questions, annotations and denominator with reference-panel",
    "sealed_test": "register the actual evaluation panel and disclose historic use",
    "control_fidelity": "bind each controlled method to its fidelity card, locked code and any cross-architecture hook sites",
    "eval_mutate": "static scan of all declared evaluator and method sources",
    "parser_check": "replay parser_check on the locked parser function and spec",
    "eq_check": "compare the reference and independently implemented kernels on both parities",
    "grad_check": "exercise the implementation's input gradient, including declared masks",
    "traincheck": "record steps 1..3 or longer with optimizer parameter IDs, implementation, panel and prediction digests",
    "metamorphic": "run controls on off-switch and batch predictions, plus placebo for a mechanism claim",
    "ceiling_probe": "measure development headroom on a locked panel using native and ceiling outputs",
    "template_shift": "test at least two unseen official templates and keep their separate predictions",
    "stats_check": "run pairs to create one family of named paired tests over the measured observations",
    "score": "recompute the registered metric from these panel and prediction files",
    "results": "link the certified prediction files, sample count and score to the measured board arm",
    "unit": "declare the independent source in the evaluation panel",
}


def template(method="", scorer="", parser=""):
    v = dict(
        schema=SCHEMA,
        method=method,
        scorer=scorer,
        parser=parser,
        mechanism=None,
        development="",
        panel="",
        evaluator="",
        predictions="",
        unit_key="",
        controls={},
    )
    if method in ("inference", "trainable"):
        v.update(implementation="", reference="", kernel="", interventions="", arena=arena.template())
    if method == "trainable":
        v["telemetry"] = ""
    if parser and parser not in ("native", "gsm8k"):
        v["parser_function"] = ""
    return v


def _names(plan, key):
    return [
        row["id"]
        for row in plan["neighbors"]
        if row["main"] and row["panel"] == key and row["track"] == "controlled"
    ]


def validate(panel, controls):
    v = panel.get("verification")
    ev.require(isinstance(v, dict) and v.get("schema") == SCHEMA, "missing frozen verification profile")
    ev.require(
        v["method"] in METHODS
        and v["scorer"] in SCORERS
        and v["parser"] in PARSERS
        and type(v["mechanism"]) is bool,
        "invalid verifier method, scorer, parser or mechanism",
    )
    ev.require(
        isinstance(v.get("controls"), dict) and set(v["controls"]) == set(controls),
        "list predictions for every locally controlled comparison only",
    )
    task = v["method"]
    training = panel["train_data"].strip().casefold() not in NO_TRAIN
    ev.require(task == "trainable" or not training, "declared training data requires trainable obligations")
    ev.require(task != "evaluation" or not v["mechanism"], "mechanism claims need an intervention")
    fields = list(BASE)
    if task != "evaluation":
        fields += ["implementation", "reference", "interventions", "kernel"]
    if task == "trainable":
        fields.append("telemetry")
    if v["parser"] != "native":
        expected_scorer = "mean" if v["parser"] == "alias_match" else "exact"
        ev.require(v["scorer"] == expected_scorer, f"parser {v['parser']} requires {expected_scorer}")
        if v["parser"] != "gsm8k":
            fields.append("parser_function")
    ev.require(
        all(protocol.filled(v.get(k)) for k in fields), "required profile fields: " + ", ".join(fields)
    )
    allowed = set(fields) | {"schema", "controls", "method", "scorer", "parser", "mechanism"}
    if task != "evaluation":
        allowed.add("arena")
    ev.require(
        set(v) <= allowed, "unrecognized/inapplicable verification fields: " + str(sorted(set(v) - allowed))
    )
    paths = [v[k] for k in (*BASE[:-1], *PATHS) if k in v] + list(v["controls"].values())
    if task != "evaluation":
        paths.extend(arena.paths(v, panel))
    ev.require(
        all(
            protocol.filled(s)
            and not Path(s).is_absolute()
            and ".." not in Path(s).parts
            and str(Path(s)) == s
            and not ev.PRIVATE.search(s)
            for s in paths
        ),
        "use canonical project-local verification paths",
    )
    ev.require(len(set(paths)) == len(paths), "verification artifacts need distinct paths")
    if v["scorer"] == "temporal_mr":
        from ...temporal import THRESHOLDS

        ev.require(
            panel["metric_name"]
            in {"mAP", "mIoU", *(f"{k}@{t}" for k in ("mAP", "R1") for t in THRESHOLDS)}
            and panel["direction"] == "higher",
            "unsupported temporal metric or direction",
        )
    if v["scorer"] == "temporal_hl":
        from ...temporal import HL_METRICS

        ev.require(
            panel["metric_name"] in HL_METRICS and panel["direction"] == "higher",
            "unsupported highlight metric or direction",
        )
    if v["scorer"] == "exact":
        ev.require(panel["direction"] == "higher", "exact match must use higher-is-better")
    if v["scorer"] != "mean":
        ev.require(panel["unit"] in ("fraction", "percent"), "declare fraction or percent")
    if v["scorer"] == "mean":
        ev.require(
            not re.search(
                r"(?i)(?:mAP|mIoU|R(?:@)?1@|tIoU|accuracy|exact.match|Hit@?1)", panel["metric_name"]
            ),
            "raw interval or exact match scores cannot be replaced by precomputed means",
        )
    return v


def _binding(project, paths):
    return tuple(str(ev.local(project, name).relative_to(project)) for name in paths)


def _run_paths(row):
    return row.get("input_order") or list(row["inputs"])


def _unit(row, key):
    value = row[key]
    ev.require(
        type(value) in (str, int) and str(value).strip() and str(value).strip() == str(value),
        f"missing statistical unit {key}",
    )
    if key in split.SOURCE_GROUPS["video"] and isinstance(value, str):
        # Several QVHighlights clips from a single YouTube video are one cluster.
        match = re.fullmatch(r"([a-zA-Z0-9_-]{11})_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)", value)
        if match and float(match[3]) > float(match[2]):
            return match[1]
    return value


def _independent(rows, unit_key, panel):
    declared = panel["statistical_unit"].strip().casefold()
    identifiers = {}
    for family, aliases in split.SOURCE_GROUPS.items():
        if family in declared or family == "video" and panel["verification"]["scorer"] in ev.TEMPORAL:
            ev.require(unit_key in aliases or unit_key == declared, "wrong source for the statistical unit")
    for item in rows:
        value = _unit(item, unit_key)
        ev.require(
            identifiers.setdefault(str(value), type(value)) is type(value), "ambiguous unit identifiers"
        )
    groups = {}
    for row in rows:
        for family in split.SOURCE_GROUPS:
            for key in split._source_values(row, family):
                ev.require(
                    groups.setdefault((family, key), _unit(row, unit_key)) == _unit(row, unit_key),
                    "one original source counted as independent units",
                )
    return len(identifiers)


def _verify_answers(root, v, files):
    """Check real decoded answers, in addition to the parser's mutation cases."""
    if v["parser"] == "native":
        return
    if v["parser"] == "gsm8k":
        from ...reference_panels import verify_gsm_answers

        for path in files:
            verify_gsm_answers(ev.local(root, path), "gsm8k")
        return
    from ... import native_cases

    parse = native_cases.kernel(ev.local(root, v["evaluator"]), v["parser_function"])
    gold = read(ev.local(root, v["panel"]))
    for path in files:
        rows = read(ev.local(root, path))
        ev.require(gold.keys() == rows.keys(), "parser observations use a different panel")
        for idx, row in rows.items():
            raw = row.get("raw")
            ev.require(
                isinstance(raw, str) and len(raw) <= 16384, "provide raw decoded text on each prediction"
            )
            if v["parser"] == "alias_match":
                labels = gold[idx].get("aliases")
                ev.require(
                    isinstance(labels, list)
                    and labels
                    and all(isinstance(s, str) and s.strip() for s in labels),
                    "need nonempty reference aliases",
                )
                value = parse(raw, labels)
                ev.require(
                    type(value) in (bool, int)
                    and value in (0, 1)
                    and ev.typed(row["value"])
                    and row["value"] == int(value),
                    "alias value differs from raw answer",
                )
                continue
            value = parse(raw)
            if v["parser"] == "yesno" and type(value) in (int, bool) and value in (0, 1):
                value = "yes" if value else "no"
            if value is None or value in ("", "unparsed", "invalid", -1):
                value = None
            ev.require(value == row["prediction"], f"answer at {idx} differs from locked parser")


def _values(root, v, other, panel):
    """Extract paired values from the same prediction files used to print scores."""
    if v["scorer"] in ev.TEMPORAL:
        from ...temporal import observations

        data = {}
        for name in dict.fromkeys((v["predictions"], other)):
            data[name] = {
                str(row["qid"]): (row, scores[panel["metric_name"]])
                for row, scores, _ in observations(
                    ev.local(root, v["panel"]), ev.local(root, name), saliency=v["scorer"] == "temporal_hl"
                )
            }
        return {
            k: (_unit(r, v["unit_key"]), a, data[other][k][1], 1)
            for k, (r, a) in data[v["predictions"]].items()
        }
    gold, ours, rival = [read(ev.local(root, p)) for p in (v["panel"], v["predictions"], other)]
    ev.require(gold.keys() == ours.keys() == rival.keys(), "paired denominators differ")

    def value(ref, row):
        if v["scorer"] == "mean":
            return row["value"]
        return int(row["prediction"] in ref.get("aliases", [ref.get("label")]))

    values = {}
    for k, row in gold.items():
        weight = row.get("weight", 1)
        ev.require(
            ev.typed(weight) and weight > 0 and "weight" not in ours[k] and "weight" not in rival[k],
            "only the locked reference panel may supply positive weights",
        )
        values[str(k)] = (_unit(row, v["unit_key"]), value(row, ours[k]), value(row, rival[k]), weight)
    return values


def profile(project, key):
    plan = ev._history(project)[0]["plan"]
    panel = plan["panels"][key]
    v = validate(panel, _names(plan, key))
    _independent(split._load_rows(ev.local(project, v["panel"])), v["unit_key"], panel)
    return panel


def pairs(project, panel):
    """Generate rather than transcribe the entire per-panel family and cluster IDs."""
    v = panel["verification"]
    ev.require(v["controls"], "no matched local comparison on this panel")
    comparisons = []
    for name, other in v["controls"].items():
        values = _values(project, v, other, panel)
        items = [
            dict(id=k, cluster_id=unit, ours=own, base=base, weight=w)
            for k, (unit, own, base, w) in values.items()
        ]
        comparisons.append(dict(name=name, items=items))
    doc = dict(eval_panel_id=panel["eval_panel_id"], comparisons=comparisons)
    from ...core import ledger
    if "arena_class" in panel or (project/ledger.FILE).exists():
        sha = ev.digest(ev.local(project,v["panel"]))
        count = ledger.summary(project,sha)["k_ledger"]
        doc.update(panel_sha256=sha,k_claimed=max(count,len(comparisons)))
    return doc


def interventions(project, panel, runs):
    """Replay the control files at the measured metric, not the user's aggregate."""
    v = panel["verification"]
    required = {"native", "off", "batch"}
    if v["mechanism"]:
        required.add("placebo")
    ev.require(
        v["method"] != "evaluation" and set(runs) == required,
        "supply native, method-off, different batch and (for a mechanism) placebo predictions",
    )
    # These two tolerances have a defined meaning for fractional observations only.
    ev.require(
        panel["unit"] in ("fraction", "percent"), "a metric-specific intervention profile is required"
    )
    files = [ev.local(project, p) for p in [v["panel"], v["predictions"], *runs.values()]]
    ev.require(
        len({(p.stat().st_dev, p.stat().st_ino) for p in files}) == len(files),
        "control runs must use distinct files",
    )
    before = {k: ev.digest(ev.local(project, path)) for k, path in runs.items()}
    _verify_answers(project, v, runs.values())
    measured = {}
    for k, other in runs.items():
        if v["scorer"] not in ev.TEMPORAL:
            ev.recompute("single_" + v["scorer"], [files[0], ev.local(project, other)])
        observations = _values(project, v, other, panel)
        ev.require(
            all(0 <= a <= 1 and 0 <= b <= 1 for _, a, b, _ in observations.values()),
            "intervention scores must be fractions",
        )
        measured[k] = {idx: b for idx, (_, a, b, _) in observations.items()}
    own = {idx: a for idx, (_, a, b, _) in observations.items()}

    def difference(a, b):
        return max(abs(a[i] - b[i]) for i in own)

    # One wrong answer in 4,000 moves equal-weight accuracy by 0.025 pp.
    # Subtract per item before summing to avoid cancellation between two large totals.
    batch = measured["batch"]
    weight_sum = math.fsum(row[3] for row in observations.values())
    ev.require(math.isfinite(weight_sum) and weight_sum > 0, "invalid intervention weight sum")
    delta = math.fsum((batch[i] - own[i]) * observations[i][3] for i in own)
    result = dict(
        schema="atlas.interventions@1",
        runs=runs,
        run_sha256=before,
        n=len(own),
        off_switch_max_diff=difference(measured["native"], measured["off"]),
        # Retain the v1 key for consumers of this single bs=1 vs bs=N comparison.
        batch_invariance_max_diff_pp=100 * abs(delta / weight_sum),
        batch_changes=dict(
            increased=sum(batch[i] > own[i] for i in own),
            decreased=sum(batch[i] < own[i] for i in own),
            max_item_diff=difference(own, batch),
        ),
    )
    if v["mechanism"]:
        sign = 1 if panel["direction"] == "higher" else -1

        def gain(values):
            change = math.fsum((values[i] - measured["native"][i]) * observations[i][3] for i in own)
            return sign * change / math.fsum(x[3] for x in observations.values())

        result["placebo"] = dict(ours_gain=gain(own), placebo_gain=gain(measured["placebo"]))
    for field in ("implementation", "panel", "predictions"):
        result[field + "_sha256"] = ev.digest(ev.local(project, v[field]))
    ev.require(
        before == {k: ev.digest(ev.local(project, p)) for k, p in runs.items()},
        "intervention inputs changed during replay",
    )
    return result


def verify_pairs(project, v, panel, spec):
    ev.require(spec.get("eval_panel_id") == panel["eval_panel_id"], "wrong panel for paired tests")
    from ...core import ledger
    if "arena_class" in panel or (project/ledger.FILE).exists():
        sha = ev.digest(ev.local(project,v["panel"]))
        ev.require(spec.get("panel_sha256")==sha and ledger.summary(project,sha)["k_ledger"]>0,
                   "use an independently verified panel and ledger")
    tests = spec["comparisons"]
    ev.require(len(tests)==len(v["controls"]) and {r["name"] for r in tests} == set(v["controls"]), "use one complete correction family")
    for comparison in tests:
        expected = _values(project, v, v["controls"][comparison["name"]], panel)
        actual = {
            str(it["id"]): (it["cluster_id"], it["ours"], it["base"], it.get("weight", 1))
            for it in comparison["items"]
        }
        ev.require(
            expected == actual and len(actual) == len(comparison["items"]),
            "test pairs, units or scores differ from the evaluated predictions",
        )


def _strongest(tests, panel):
    # Same order for tied scores irrespective of input JSON key order.
    direction = 1 if panel["direction"] == "higher" else -1
    return min(tests, key=lambda name: (direction * tests[name]["observed_diff"], name))


def _single_interval(project, panel):
    v = panel["verification"]
    observations = _values(project, v, v["predictions"], panel)
    # Bootstrap scores themselves, without attributing any result to the published method.
    items = [
        dict(id=i, cluster_id=unit, ours=value, base=0, weight=w)
        for i, (unit, value, _, w) in observations.items()
    ]
    return split.score_interval(items)["cluster_ci95"]


def board_ci(project, panel):
    """Propose board fields in the displayed units. This does not register an artifact."""
    v = panel["verification"]
    scorer = v["scorer"]
    scale = 100 if panel["unit"] == "percent" else 1
    files = [v["predictions"], *v["controls"].values()]
    _verify_answers(project, v, files)
    for file in files:
        result = ev.recompute(
            scorer if scorer in ev.TEMPORAL else "single_" + scorer,
            [ev.local(project, v["panel"]), ev.local(project, file)],
        )
        ev.require(result["status"] == "pass", "invalid score observations")
    if v["controls"]:
        tests = {c["name"]: split.score_interval(c["items"]) for c in pairs(project, panel)["comparisons"]}
        fields = {}
        for name, measurement in tests.items():
            lo, hi = measurement["cluster_ci95"]
            fields["paired_vs_" + name] = dict(
                ci_against=name, ci_type="paired_clustered", ci95_low=lo * scale, ci95_high=hi * scale
            )
        fields.update(fields["paired_vs_" + _strongest(tests, panel)])
    else:
        lo, hi = _single_interval(project, panel)
        fields = dict(ci_type="self", ci95_low=lo * scale, ci95_high=hi * scale)
    return dict(
        status="pass",
        verified=False,
        eval_panel_id=panel["eval_panel_id"],
        unit=panel["unit"],
        n_boot=4000,
        seed=2026,
        fields=fields,
    )


def _match_bounds(row, bounds, scale, label):
    for key, expected in zip(("ci95_low", "ci95_high"), bounds):
        value = row.get(key)
        ev.require(
            ev.typed(value)
            and (value == 0 if expected == 0 else value * expected > 0)
            and math.isclose(value, expected * scale, rel_tol=0, abs_tol=scale * 5e-7 + 1e-10),
            f"{key} differs from {label}",
        )


def _boards(project, panel, v, proof, other=None, *, native=False):
    doc = loads(ev.local(project, ".atlas-autopilot/RESULTS_BOARD.json").read_bytes())
    rows = doc.get("arms") or doc.get("entries") or []
    if isinstance(rows, dict):
        rows = list(rows.values())
    expected = proof["metrics"][panel["metric_name"]] if proof["check"] in ev.TEMPORAL else proof["ours"]
    role = "native" if native else ("rival" if other else "candidate")
    if native and not any(
        r.get("role") == role
        and r.get("eval_panel_id") == panel["eval_panel_id"]
        and r.get("metric_name") == panel["metric_name"]
        for r in rows
    ):
        return None
    if other and not native and proof["check"] not in ev.TEMPORAL:
        expected = proof["rival"]
    expected *= 100 if panel["unit"] == "percent" else 1
    links = {v["panel"], other or v["predictions"]}
    matches = [
        r
        for r in rows
        if r.get("role") == role
        and all(
            panel[k] == r.get(k)
            for k in ("direction", "eval_panel_id", "metric_name", "protocol_fingerprint")
        )
        and isinstance(r.get("evidence_paths"), list)
        and links
        <= {
            str(Path(x).absolute().relative_to(project)) if Path(x).is_absolute() else x
            for x in r["evidence_paths"]
        }
    ]
    ev.require(len(matches) == 1, f"missing/ambiguous {role} with matching evidence_paths")
    arm = matches[0]
    ev.require(
        arm.get("backbone_id") == panel["backbone"], f"{role} backbone_id differs from frozen checkpoint"
    )
    ev.metric(project, arm)
    ev.require(
        type(arm["n_samples"]) is int
        and arm["n_samples"] == proof["n"]
        and math.isclose(arm["score"], expected, abs_tol=1e-9, rel_tol=0),
        "board denominator or score mismatch",
    )
    if not other and v["method"] != "trainable":
        ev.require(
            arm.get("training_free") is not False
            and not arm.get("trainable_params")
            and not arm.get("training_data_id")
            and arm.get("training_mode", "").lower()
            not in {"fine_tuned", "finetune", "trained", "trainable", "lora"},
            "measured arm contradicts non-training profile",
        )
    if not other:
        ev.require(
            not (arm.get("mechanism_metric") or arm.get("mechanism_delta") is not None) or v["mechanism"],
            "declared mechanism needs a placebo control",
        )
    if not other and arm["n_samples"] >= 30:
        ev.require(
            arm.get("ci95_low") is not None and arm.get("ci95_high") is not None,
            "use board-ci to report the candidate interval",
        )
    if not other and not v["controls"]:
        supplied = any(arm.get(field) is not None for field in ("ci95_low", "ci95_high", "ci_type"))
        ev.require(
            (not supplied or arm.get("ci_type") == "self")
            and arm.get("ci_against") is None
            and not any(k.startswith("paired_vs_") for k in arm),
            "reported-only comparisons cannot supply paired confidence intervals",
        )
        if supplied:
            _match_bounds(
                arm,
                _single_interval(project, panel),
                100 if panel["unit"] == "percent" else 1,
                "single-arm replay",
            )
    return arm


def _paired_intervals(arm, panel, replayed):
    """A board must not get more confidence than the frozen paired replay."""
    tests = {row["name"]: row for row in replayed["comparisons"]}
    strongest = _strongest(tests, panel)
    scale = 100 if panel["unit"] == "percent" else 1

    def check(row, name):
        ev.require(
            name in tests and row.get("ci_against", name) == name, "CI comparator differs from replay"
        )
        test = tests[name]
        kind = row.get("ci_type", arm.get("ci_type"))
        ev.require(
            kind == "paired_clustered" or (kind == "paired" and test["n_items"] == test["n_clusters"]),
            "need paired_clustered CI for grouped observations, never self CI",
        )
        _match_bounds(row, test["cluster_ci95"], scale, "paired replay for " + name)

    if any(arm.get(field) is not None for field in ("ci95_low", "ci95_high", "ci_type", "ci_against")):
        check(arm, strongest)
    for key, value in arm.items():
        if key.startswith("paired_vs_"):
            check(value, key.removeprefix("paired_vs_"))


_FAILURES = (ValueError, OSError, KeyError, TypeError, AttributeError, ArithmeticError, IndexError)


def _registered_accesses(root, v):
    status = split.sealed_test_status(root)
    ev.require(status["status"] != "fail", "invalid sealed-test registry or repeated access")
    registry = loads(ev.local(root, ".atlas-autopilot/SEALED_TEST_VAULT.json").read_bytes())
    panel = ev.local(root, v["panel"])
    matching = [
        r for r in registry["splits"].values()
        if ev.local(root, r["path"]) == panel and r["sha256"] == ev.digest(panel)
    ]
    ev.require(len(matching) == 1, "register the exact locked evaluation panel")
    count = matching[0]["access_count"]
    ev.require(type(count) is int and count in (0, 1), "invalid evaluation history")
    return count


def _unopened_outputs(root, v):
    """An existing final prediction cannot be represented as a prospective run."""
    from ...observations import watch

    for rel in (v["predictions"], *v["controls"].values()):
        path = root / rel
        ev.require(path.resolve() == path, "indirect prediction path")
        parent = path.parent
        while not parent.exists():
            parent = parent.parent
        ev.require(parent.is_dir(), "invalid prediction directory")
        watch(parent)
        ev.require(not path.exists() and not path.is_symlink(),
                   "final predictions exist without a recorded panel access")


def _panel(root, plan, key, records, add, scope, deferred):
    panel = plan["panels"][key]
    try:
        protocol.validate_anchor(plan, key)
        v = validate(panel, _names(plan, key))
    except _FAILURES as exc:
        add(key, "protocol", False, str(exc))
        return
    add(key, "protocol", True, SCHEMA)
    from ... import reference_panels

    # An already used panel still owes the full replay, even at a scale gate.
    # Missing or inconsistent history must never grant a pre-run exemption.
    prospective = False
    try:
        accesses = _registered_accesses(root, v)
        if scope == "scale" and accesses == 0:
            _unopened_outputs(root, v)
            prospective = True
            add(key, "sealed_test", True, "registered, unopened; one access required at submission")
        else:
            ev.require(accesses == 1, "expect exactly one documented evaluation on the locked panel")
            add(key, "sealed_test", True, "one recorded access; direct file access not observable")
    except _FAILURES as exc:
        add(key, "sealed_test", False, str(exc))

    try:
        known = reference_panels.identify(panel["dataset"], panel["split"], v["scorer"])
        if known:
            pin = reference_panels.check(known, ev.local(root, v["panel"]))
            if known == "gsm8k-test":
                ev.require(v["parser"] in ("native", "gsm8k"), "unsupported GSM8K parser")
                if v["parser"] == "native" and not prospective:
                    for path in (v["predictions"], *v["controls"].values()):
                        reference_panels.verify_gsm_answers(ev.local(root, path), "native")
            add(key, "reference_panel", True, known + " " + pin["content_sha256"])
    except _FAILURES as exc:
        add(key, "reference_panel", False, str(exc))
    lock = {}
    needed = {v[k] for k in derive(ev.BUILTINS, ("evaluation", v["method"]))}
    static = {v["evaluator"]}
    if v["method"] != "evaluation":
        needed.add(v["arena"]["probe"])
        if v["arena"]["mode"] != "fixed":
            needed.add(v["arena"]["shift"])
        static.add(v["implementation"])
    try:
        entries = loads(ev.local(root, ".atlas-autopilot/EVAL_LOCK.json").read_bytes())["files"]
        lock = {
            _binding(root, [path])[0]: raw["sha256"] if isinstance(raw, dict) else raw
            for path, raw in entries.items()
        }
        ev.require(needed <= lock.keys(), "not locked: " + ", ".join(sorted(needed - lock.keys())))
        ev.require(all(ev.digest(ev.local(root, k)) == lock[k] for k in needed), "evaluation lock drift")
        add(key, "eval_lock", True, f"{len(needed)} inputs bound")
    except _FAILURES as exc:
        add(key, "eval_lock", False, str(exc))

    if v["controls"]:
        from ... import inventory

        try:
            inventory.controlled(root, plan, key, lock)
            add(key, "control_fidelity", True, "locked controlled comparisons")
        except _FAILURES as exc:
            add(key, "control_fidelity", False, str(exc))

    def find(name, predicate, label=None):
        kind = label or name
        try:
            ident, paths, proof = unique_evidence(records, name, predicate)
            add(key, kind, True, ident)
            return paths, proof
        except _FAILURES as exc:
            add(key, kind, False, str(exc))
            return None

    find("split_audit", lambda paths, _: paths == (v["development"], v["panel"]))
    find("eval_mutate", lambda paths, _: static <= set(paths))
    try:
        rows = split._load_rows(ev.local(root, v["panel"]))
        ev.require(rows, "empty measurement panel")
        count = _independent(rows, v["unit_key"], panel)
        add(key, "unit", True, f"{len(rows)} items / {count} independent groups")
    except _FAILURES as exc:
        rows = []
        add(key, "unit", False, str(exc))

    def valid_spec(path, symbol, **fields):
        file = ev.local(root, path)
        spec = loads(file.read_bytes())
        return (
            lock.get(path) == ev.digest(file)
            and spec["function"] == symbol
            and all(spec.get(k) == val for k, val in fields.items())
        )

    if v["parser"] == "gsm8k" and not prospective:
        try:
            _verify_answers(root, v, [v["predictions"], *v["controls"].values()])
            add(key, "parser_check", True, "GSM8K marked answers replayed from raw completions")
        except _FAILURES as exc:
            add(key, "parser_check", False, str(exc))
    elif v["parser"] not in ("native", "gsm8k"):

        def parser(p, r):
            if (
                p[-1] != v["evaluator"]
                or r["mode"] != v["parser"]
                or not valid_spec(p[0], v["parser_function"])
            ):
                return False
            if not prospective:
                _verify_answers(root, v, [v["predictions"], *v["controls"].values()])
            return True

        find("parser_check", parser)
    if v["method"] != "evaluation":
        a = v["arena"]

        def linked_assay(paths, result, filenames):
            if paths != tuple(filenames) or result["identity"] != arena.identity(panel):
                return False
            if result.get("policy", {}) != a.get("policy", {}):
                return False
            _verify_answers(root, dict(v, panel=v["development"]), paths[2:])
            return True

        find(
            "ceiling_probe",
            lambda p, r: linked_assay(p, r, [a["probe"], v["development"], a["native"], a["ceiling"]]),
        )
        if a["mode"] != "fixed":
            find(
                "template_shift",
                lambda p, r: linked_assay(p, r, [a["shift"], v["development"], *a["templates"]]),
            )
        kernel = v["kernel"]
        eq = find(
            "eq_check",
            lambda p, r: p[1:] == (v["reference"], v["implementation"])
            and valid_spec(p[0], kernel)
            and r["gradient_pairs"] > 0
            and len(r["cases"]) >= 2,
        )

        def controls(paths, _):
            if paths != (v["interventions"],):
                return False
            data = loads(ev.local(root, paths[0]).read_bytes())
            replayed = interventions(root, panel, data["runs"])
            # A pre-0.2.1 summary is equivalent only if no per-item score changed.
            if "batch_changes" not in data and replayed["batch_changes"]["max_item_diff"] == 0:
                replayed.pop("batch_changes")
            ev.require(data == replayed, "intervention summaries differ from measurements")
            path = data["runs"]["native"]
            scorer = v["scorer"]
            native = ev.recompute(
                scorer if scorer in ev.TEMPORAL else "single_" + scorer,
                [ev.local(root, v["panel"]), ev.local(root, path)],
            )
            _boards(root, panel, v, native, path, native=True)
            return (
                {"off_switch_max_diff", "batch_invariance_max_diff_pp"} <= data.keys()
                and data.get("off_switch_tol", 1e-5) <= 1e-5
                and data.get("batch_tol_pp", 0.3) <= 0.3
                and (
                    not v["mechanism"]
                    or bool(data.get("placebo"))
                    and data["placebo"].get("max_placebo_share", 0.25) <= 0.25
                )
                and _linked(root, v, data)
            )

        if not prospective:
            find("metamorphic", controls)
        if v["method"] == "trainable":
            find(
                "grad_check",
                lambda p, r: p[-1] == v["implementation"]
                and valid_spec(p[0], kernel)
                and eq is not None
                and loads(ev.local(root, p[0]).read_bytes())["shapes"]
                == loads(ev.local(root, eq[0][0]).read_bytes())["shapes"],
            )

            def trace(p, r):
                if p != (v["telemetry"],) or r.get("steps_checked", 0) < 3:
                    return False
                doc = loads(ev.local(root, p[0]).read_bytes())
                ev.require(
                    r.get("parameter_observations") is True,
                    "require parameter-level gradient and update observations",
                )
                ev.require(
                    doc["panel_key"] == key and doc["benchmark_revision"] == ev._history(root)[1],
                    "optimizer trace outside this panel or plan revision",
                )
                return _linked(root, v, doc)

            if not prospective:
                find("traincheck", trace)

    if prospective:
        later = ["sealed_test_access", "score", "results"]
        if v["parser"] != "native":
            later.append("decoded_answers")
        if v["method"] != "evaluation":
            later.append("metamorphic")
        if v["method"] == "trainable":
            later.append("traincheck")
        if v["controls"]:
            later.append("stats_check")
        deferred[key] = later
        return

    metric = v["scorer"]
    own = (v["panel"], v["predictions"])

    selected = {}

    def board(proof, other=None):
        try:
            arm = _boards(root, panel, v, proof, other)
            selected[other] = arm
            add(key, "results", True, arm["arm_id"])
        except _FAILURES as exc:
            add(key, "results", False, str(exc))

    if not v["controls"] or metric in ev.TEMPORAL:
        result = find(
            metric if metric in ev.TEMPORAL else "single_" + metric, lambda p, _: p == own, "score"
        )
        if result:
            board(result[1])
    if v["controls"]:
        for other in v["controls"].values():
            if metric in ev.TEMPORAL:
                pair = find(metric, lambda p, _: p == (v["panel"], other), "score")
            else:
                pair = find("paired_" + metric, lambda p, _: p == (*own, other), "score")
            if pair:
                if metric not in ev.TEMPORAL:
                    board(pair[1])
                board(pair[1], other)

        def corresponds(paths, replayed):
            spec = loads(ev.local(root, paths[0]).read_bytes())
            if spec.get("eval_panel_id") != panel["eval_panel_id"]:
                return False
            verify_pairs(root, v, panel, spec)
            if "arena_class" in panel:
                from ...core import ledger
                actual = ledger.summary(root,spec["panel_sha256"])
                ev.require(replayed.get("panel_tip_sha256")==actual["panel_tip_sha256"]
                           and replayed.get("k_ledger")==actual["k_ledger"]
                           and not replayed.get("undisclosed_trials"), "disclose and correct the full trial family")
            if None in selected:
                _paired_intervals(selected[None], panel, replayed)
            return True

        find("stats_check", corresponds)


def _linked(project, v, data):
    return all(
        data.get(field + "_sha256") == ev.digest(ev.local(project, v[field]))
        for field in ("implementation", "predictions", "panel")
    )


def inspect(project, *, proofs=None, scope="submission"):
    ev.require(scope in ("scale", "submission"), "unknown obligations scope")
    deferred = {}
    root = Path(project).resolve()
    report = []

    def add(panel, kind, passed, detail):
        item = dict(panel=panel, check=kind, status="pass" if passed else "fail", detail=detail)
        if not passed:
            item["remedy"] = NEXT[kind]
        report.append(item)

    try:
        if proofs is None:
            proofs = {}
            result = ev.certificates(root, proofs=proofs)
            if result["status"] != "pass":
                add("*", "score", False, result["detail"])
        plan = ev._history(root)[0]["plan"]
        ev.require(
            plan.get("schema") == protocol.SCHEMA, "legacy comparison plan needs a structured replacement"
        )
        from . import policy
        policy.check_receipts(root,plan)
        records = [
            (ident, row["name"], _binding(root, _run_paths(row)), proof)
            for ident, (row, proof) in proofs.items()
        ]
        for key in plan["panels"]:
            _panel(root, plan, key, records, add, scope, deferred)
    except _FAILURES as exc:
        add("*", "protocol", False, str(exc))
    failed = [r for r in report if r["status"] == "fail"]
    return ev.outcome(
        [f"{r['panel']}/{r['check']}: {r['detail']} ({r['remedy']})" for r in failed],
        profile=SCHEMA,
        scope=scope,
        deferred=deferred,
        required=len(report),
        satisfied=len(report) - len(failed),
        obligations=report,
        missing=sorted({r["check"] for r in failed}),
    )
