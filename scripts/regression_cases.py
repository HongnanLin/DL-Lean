"""Transparent offline development controls. This is not a held-out estimate of field performance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from atlas_dl_lean import checks_l1_l2 as l1, checks_l3_l4 as l3, claims, evidence as ev
from atlas_dl_lean.tests.test_published_path import PublishedOnly


def matrix(root):
    results = []

    def check(case, valid, fn, *args, **kw):
        try:
            status = fn(*args, **kw)["status"]
        except ValueError:
            status = "invalid"
        if status not in ("pass", "fail", "warn", "invalid"):
            raise ValueError(status)
        results.append(
            dict(
                case=case,
                expected="accept" if valid else "block",
                status=status,
                correct=(status == "pass") == valid,
            )
        )

    def store(name, data):
        path = root / name
        ev.atomic(path, data)
        return path

    source = root / "inputs.py"
    source.write_text("""
import numpy as np
def ref(x): return (x+1)*2
def equivalent(x): return 2*x+2
def wrong(x): return x+1*2
def odd(x): return 2*x+2+x.shape[-1]%2
def large(x): return np.array([1e9,0.])
def drift(x): return np.array([1e9,1.])
def masked(x): return x[:,1:]
def all_items(x): return x
def flat(x): return x*0
def yesno(s): return {"yes":"yes","no":"no"}.get(s.strip().lower())
def swapped(s): return {"yes":"no","no":"yes"}.get(s.strip().lower())
def default_no(s): return s.strip().lower()=="yes"
def repeated(s): return "yes" if s.startswith("sticker ") else yesno(s)
def prefix(s): return "yes" if s.lower().startswith("yes") else yesno(s)
def degenerate(s): return None
""")

    def f(k):
        return str(source) + ":" + k

    # Both revisions use NumPy on the same deterministic inputs. PyTorch
    # autograd is independently exercised by the module integration suite.
    with patch.object(l1, "_try_import_torch", return_value=None):
        for ref, impl, valid in (
            ("ref", "equivalent", True),
            ("ref", "wrong", False),
            ("ref", "odd", False),
            ("large", "drift", False),
        ):
            check(
                "formula/" + impl,
                valid,
                l1.run_eq_check,
                f(ref),
                f(impl),
                shapes=[[2, 4]],
                n_trials=6,
            )
        for method in ("masked", "all_items", "flat"):
            check(
                "gradient/" + method,
                method == "masked",
                l1.run_grad_check,
                f(method),
                input_shape=[2, 3],
                masked_slices=[0],
            )
    step = dict(
        grad_norm=1.0, main_loss=0.5, trainable_params_changed_count=1, frozen_params_max_delta=0.0
    )
    rows = [dict(step, step=i) for i in range(1, 4)]
    for tag, valid, trace in (
        ("three_updates", True, dict(steps=rows)),
        ("one_snapshot", False, step),
        ("last_grad_zero", False, dict(steps=[*rows[:2], dict(rows[2], grad_norm=0.0)])),
    ):
        check("training/" + tag, valid, l1.run_traincheck, store("trace.json", trace))
    for name in ("yesno", "swapped", "default_no", "repeated", "prefix", "degenerate"):
        check("parser/" + name, name == "yesno", l1.run_eval_mutate, f(name))
    for name, valid, files in (
        ("present", True, [str(source)]),
        ("incomplete", False, [str(source), str(root / "missing.py")]),
    ):
        check("scan/" + name, valid, l1.run_eval_mutate, scan_files=files)
    for name, valid, evidence in (
        ("small", True, dict(off_switch_max_diff=0.000001)),
        ("off", False, dict(off_switch_max_diff=1.0)),
        ("negative", False, dict(off_switch_max_diff=-1.0)),
        ("placebo", False, dict(placebo=dict(ours_gain=1, placebo_gain=0.9))),
    ):
        check("intervention/" + name, valid, l1.run_metamorphic_check, store("ctrl.json", evidence))
    a = store("dev.json", [dict(id=1, source_video="a", topic="x")])
    for tag, valid, item in (
        ("disjoint", True, dict(id=2, source_video="b")),
        ("shared_id", False, dict(id=1, source_video="b")),
        ("source", False, dict(id=2, source_video="a")),
        ("alias", False, dict(id=2, parent_video_id="a")),
        ("missing_parent", False, dict(id=2)),
    ):
        check("split/" + tag, valid, l3.run_split_audit, a, store("test.json", [item]))
    check(
        "split/replace_keys",
        False,
        l3.run_split_audit,
        a,
        store("test.json", [dict(id=1, source_video="b", topic="y")]),
        group_keys=["topic"],
    )
    samples = [dict(id=i, ours=1, base=0, cluster_id=i) for i in range(4)]
    for tag, valid, items in (
        ("independent", True, samples),
        ("one_unit", False, samples[:1]),
        ("duplicate", False, [*samples, samples[0]]),
        ("pseudo_replication", False, [dict(r, source_video="v") for r in samples]),
    ):
        check(
            "statistics/" + tag,
            valid,
            l3.run_stats_check,
            store("stats.json", dict(comparisons=[dict(name="test", items=items)])),
        )
    for tag in (
        "correct",
        "reversal",
        "unbound",
        "wrong_relation",
        "wrong_cell",
        "margin",
        "significance",
    ):
        fixture = PublishedOnly()
        try:
            fixture.setUp()
            file = fixture.p / "paper/table.tex"
            line = dict(
                reversal="We beat A and exceed B.",
                margin="We trail A by 9 points but exceed B.",
                significance="We significantly trail A but exceed B.",
            ).get(tag, "We trail A but exceed B.")
            text = file.read_text().replace("We trail A but exceed B.", line)
            for c in fixture.doc["claims"]:
                c["statement"]["quote"] = line
            if tag == "wrong_cell":
                text = text.replace("Ours 75.0", "Ours 90.0")
                for c in fixture.doc["claims"]:
                    c["ours_cell"]["quote"] = "Ours 90.0"
            if tag == "unbound":
                text += "We also achieve 99.9 on another test set.\n"
            if tag == "wrong_relation":
                fixture.doc["claims"][0]["relation"] = "win"
            file.write_text(text)
            ev.atomic(fixture.manifest, fixture.doc)
            check("claims/" + tag, tag == "correct", claims.audit, fixture.p, fixture.manifest)
        finally:
            fixture.doCleanups()
    good = [r for r in results if r["expected"] == "accept"]
    bad = [r for r in results if r["expected"] == "block"]
    return dict(
        profile="development-regressions@1",
        valid=len(good),
        invalid=len(bad),
        false_accepts=sum(not r["correct"] for r in bad),
        false_rejects=sum(not r["correct"] for r in good),
        cases=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-clean", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dl-lean-controls-") as tmp:
        report = matrix(Path(tmp))
    print(json.dumps(report, indent=2))
    if args.require_clean and (report["false_accepts"] or report["false_rejects"]):
        raise SystemExit(1)
