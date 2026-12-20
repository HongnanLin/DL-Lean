"""Cross-check public SciPy paired permutations and weighted groups."""

import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np
import scipy
import scipy.stats as stats
from atlas_dl_lean import checks_l3_l4 as l3, evidence as ev


def sign_flips(folder):
    path = folder / "sample.json"
    rng = np.random.default_rng(81791)
    count = 0
    for n in (2, 3, 5, 6, 7, 8, 10, 12):
        values = rng.integers(-40, 40, size=(6, n)) / 8
        tests = []
        for i, arr in enumerate(values):
            items = [dict(id=j, ours=float(x), base=0.0, cluster_id=j) for j, x in enumerate(arr)]
            tests.append(dict(name="m" + str(i), items=items))
        ev.atomic(path, dict(comparisons=tests))
        report = l3.run_stats_check(path, n_boot=300)
        p = np.array(
            [
                stats.permutation_test(
                    (a,),
                    np.mean,
                    permutation_type="samples",
                    n_resamples=np.inf,
                    alternative="two-sided",
                ).pvalue
                for a in values
            ]
        )
        bh = stats.false_discovery_control(p)
        sorted_holm = np.minimum(1.0, np.maximum.accumulate(np.sort(p) * np.arange(len(p), 0, -1)))
        holm = sorted_holm[np.argsort(np.argsort(p))]
        for i, row in enumerate(report["comparisons"]):
            for column, expected in [("p_raw", p), ("p_bh_fdr", bh), ("p_holm", holm)]:
                if not math.isclose(row[column], expected[i], abs_tol=5.1e-7, rel_tol=0):
                    raise ValueError((i, n, column, expected[i], row[column]))
            count += 1
    return count


def weighted_groups(folder):
    """Independent vectorized estimand and resampling check with unequal weights/cluster sizes."""
    path = folder / "weighted.json"
    rng = np.random.default_rng(9301)
    groups = [2, 3, 5, 8, 11, 17, 24, 37]
    for n in groups:
        labels = np.repeat(np.arange(n), rng.integers(1, 7, size=n))
        values = rng.integers(-60, 61, size=len(labels)) / 8
        weights = rng.integers(1, 20, size=len(labels)) / 4
        data = [
            dict(
                id=j,
                cluster_id=int(label),
                ours=float(values[j]),
                base=0.0,
                weight=float(weights[j]),
            )
            for j, label in enumerate(labels)
        ]
        ev.atomic(path, dict(comparisons=[dict(name="weighted", items=data)]))
        iters = 4000
        measured = l3.run_stats_check(path, n_boot=iters)["comparisons"][0]
        num = np.bincount(labels, weights=weights * values)
        den = np.bincount(labels, weights=weights)
        sampler = random.Random(2026)
        sampled = np.array([[sampler.randrange(n) for _ in range(n)] for _ in range(iters)])
        ratios = np.sort(np.sum(num[sampled], axis=1) / np.sum(den[sampled], axis=1))
        expected = [np.average(values, weights=weights), ratios[100], ratios[3899]]
        actual = [measured["observed_diff"], *measured["cluster_ci95"]]
        if not np.allclose(actual, expected, rtol=0, atol=5.1e-7):
            raise ValueError((n, actual, expected))
        nonzero = num[num != 0]
        if len(nonzero) <= 16:
            value = stats.permutation_test(
                (nonzero,),
                np.mean,
                permutation_type="samples",
                n_resamples=np.inf,
                alternative="two-sided",
            ).pvalue
        else:
            signs = np.where(
                np.array([sampler.random() for _ in range(iters * len(nonzero))]).reshape(iters, -1)
                < 0.5,
                1,
                -1,
            )
            exceed = np.abs(signs @ nonzero) >= abs(nonzero.sum())
            value = (exceed.sum() + 1) / (iters + 1)
        if abs(value - measured["p_raw"]) > 5.1e-7:
            raise ValueError((n, value, measured["p_raw"]))
    return groups


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="dl-lean-stats-") as tmp:
        folder = Path(tmp)
        result = dict(
            status="pass",
            scipy=scipy.__version__,
            sign_flip_comparisons=sign_flips(folder),
            weighted_cluster_counts=weighted_groups(folder),
            columns=["p_raw", "p_bh_fdr", "p_holm"],
            absolute_tolerance=0.00000051,
        )
        print(json.dumps(result, indent=2))
