"""Paired clustered inference. Always report the full declared comparison family."""
from __future__ import annotations
from collections import defaultdict
import math
from pathlib import Path
import random
import sys
from typing import Any

from .documents import loads
from .integrity import digest as _sha256_file, require, typed
from .split_audit import SOURCE_GROUPS, _source_values


def _holm_bonferroni(pvals: list[float], family_size=None) -> list[float]:
    m = len(pvals) if family_size is None else family_size
    require(type(m) is int and m >= len(pvals), "invalid Holm family")
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [1.0] * len(pvals)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 6)
    return adj


def _bh_fdr(pvals: list[float], family_size=None) -> list[float]:
    m = len(pvals) if family_size is None else family_size
    require(type(m) is int and m >= len(pvals), "invalid BH family")
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [1.0] * len(pvals)
    running_min = 1.0
    for rank_rev in range(len(pvals) - 1, -1, -1):
        idx = order[rank_rev]
        val = min(1.0, pvals[idx] * m / (rank_rev + 1))
        running_min = min(running_min, val)
        adj[idx] = round(running_min, 6)
    return adj


def _draw_indices(rng, groups, count):
    """Batch CPython's rejection draws. Preserve the exact next random value."""
    import numpy as np

    width=groups.bit_length()
    out=np.empty(count,dtype=np.uint32)
    filled=0
    while filled<count:
        # A whole number of 32-bit words preserves the order of consecutive
        # getrandbits(width) calls. Discard low bits and reject out-of-domain indices.
        size=min(262144, int((count-filled)*(1 << width)/groups)+32)
        before=rng.getstate()
        buf=rng.getrandbits(32*size).to_bytes(4*size,"little")
        words=np.frombuffer(buf,dtype="<u4") >> (32-width)
        valid=np.flatnonzero(words<groups)
        take=min(len(valid),count-filled)
        out[filled:filled+take]=words[valid[:take]]
        filled+=take
        if filled==count:
            consumed=int(valid[take-1])+1
            if consumed<size:
                # The same generator may next be used for the Monte Carlo test.
                rng.setstate(before)
                rng.getrandbits(32*consumed)
    return out


def _bootstrap(c_sums,c_weights,n_boot,rng):
    """Bounded temporary space and sequential float64 addition, including ties."""
    groups=len(c_sums)
    if (sys.implementation.name=="cpython" and type(rng) is random.Random
            and groups<=131072 and n_boot*groups>=1024):
        import numpy as np
        numerator,denominator=map(lambda a:np.asarray(a,dtype=np.float64),(c_sums,c_weights))
        boots=[]
        rows=max(1,131072//groups)
        for start in range(0,n_boot,rows):
            length=min(rows,n_boot-start)
            idx=_draw_indices(rng,groups,length*groups).reshape(length,groups)
            # np.sum can reorder additions. Accumulate in the registered draw order.
            def totals(values):
                draws=values[idx]
                np.add.accumulate(draws,axis=1,out=draws)
                return draws[:,-1].copy()
            with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
                top=totals(numerator)
                bottom=totals(denominator)
                sample=top/bottom
            require(np.isfinite(top).all() and np.isfinite(bottom).all() and np.isfinite(sample).all(),
                    "nonfinite bootstrap statistic")
            boots.extend(sample.tolist())
        return boots
    return _scalar_bootstrap(c_sums,c_weights,n_boot,rng)


def _scalar_bootstrap(c_sums,c_weights,n_boot,rng):
    n_clusters=len(c_sums)
    take_bits = rng.getrandbits
    width = n_clusters.bit_length()
    boots = []
    for _ in range(n_boot):
        tot_d = 0.0
        tot_n = 0
        for _ in range(n_clusters):
            j = take_bits(width)
            while j >= n_clusters:
                j = take_bits(width)
            tot_d += c_sums[j]
            tot_n += c_weights[j]
        require(typed(tot_d) and typed(tot_n) and typed(tot_d/tot_n), "nonfinite bootstrap statistic")
        boots.append(tot_d / tot_n)
    return boots


def _cluster_summary(items, n_boot, rng):
    """Same weights, draw order and percentile convention for single and paired estimates."""
    clusters: dict[str|int, list[float]] = defaultdict(list)
    weights: dict[str|int, list[float]] = defaultdict(list)
    seen, groups, kinds = set(), {}, {}
    for i, it in enumerate(items):
        identifiers = ("cluster_id", *SOURCE_GROUPS["video"], *SOURCE_GROUPS["image"],
                       *SOURCE_GROUPS["subject"], *SOURCE_GROUPS["document"])
        cid = next((it[k] for k in identifiers if k in it), None)
        require(type(cid) in (str,int) and str(cid).strip() == str(cid) and str(cid), "missing cluster id")
        require(kinds.setdefault(str(cid), type(cid)) is type(cid), "ambiguous cluster id")
        if "id" in it:
            require(type(it["id"]) in (str, int) and str(it["id"]).strip() and str(it["id"]) not in seen,
                    "missing/duplicate item id")
            seen.add(str(it["id"]))
        for family in SOURCE_GROUPS:
            for key in _source_values(it, family):
                require(groups.setdefault((family, key), cid) == cid,
                        "same source split across statistical clusters")
        require(typed(it["ours"]) and typed(it["base"]), "nonfinite pair")
        weight = it.get("weight",1)
        require(typed(weight) and weight>0, "each item needs a positive finite weight")
        diff = (float(it["ours"]) - float(it["base"]))*weight
        require(typed(diff), "nonfinite difference")
        clusters[cid].append(diff)
        weights[cid].append(weight)
    require(not seen or len(seen) == len(items), "incomplete item IDs")
    # Canonical numeric (rather than lexicographic) order for numeric IDs.
    cids = sorted(clusters,key=lambda x:(type(x).__name__,x))
    n_clusters = len(cids)
    require(n_clusters >= 2,"need at least two clusters")
    # Sample independent clusters uniformly, retaining all observations
    # and their locked measurement weights within each sampled cluster.
    c_sums = [math.fsum(clusters[c]) for c in cids]
    c_weights = [math.fsum(weights[c]) for c in cids]
    denominator = math.fsum(c_weights)
    obs_diff = math.fsum(c_sums) / denominator
    require(typed(obs_diff) and typed(denominator), "nonfinite paired estimate")

    boots=_bootstrap(c_sums,c_weights,n_boot,rng)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot) - 1]
    return c_sums, c_weights, denominator, obs_diff, lo, hi


def score_interval(items):
    """Descriptive interval with the registered defaults. Never asserts statistical significance."""
    _, _, _, observed, lo, hi = _cluster_summary(items, 4000, random.Random(2026))
    return {"observed_diff":round(observed,6),"cluster_ci95":[round(lo,6),round(hi,6)]}


def run_stats_check(
    spec_path: Path,
    *,
    n_boot: int = 4000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired cluster bootstrap, two-sided cluster sign flips, Holm and BH correction.

    Input JSON format:
    {
      "comparisons": [
        {
          "name": "Candidate vs baseline (validation)",
          "items": [{"cluster_id": "vid_01", "ours": 1.0, "base": 0.0}, ...]
        }
      ]
    }
    """
    from .ledger import family
    spec_path = Path(spec_path)
    before = _sha256_file(spec_path)
    doc = loads(spec_path.read_text(encoding="utf-8"))
    comps = doc.get("comparisons") or []
    require(isinstance(comps,list) and comps and type(n_boot) is int and 100 <= n_boot <= 100000,
            "empty comparisons or invalid bootstrap count")
    require(all(isinstance(row,dict) and isinstance(row.get("name"),str) and row["name"].strip()
                and row["name"]==row["name"].strip() for row in comps), "use named comparisons")
    require(len({c["name"] for c in comps})==len(comps), "duplicate comparison")
    ledger = family(spec_path,doc)
    results = []
    raw_ps = []

    for comp in comps:
        # Identically ordered clusters get the same draws across paired models.
        rng = random.Random(seed)
        name = comp["name"]
        items = comp.get("items") or []
        c_sums, c_weights, denominator, obs_diff, lo, hi = _cluster_summary(items, n_boot, rng)
        n_clusters = len(c_sums)

        # For small families enumerate the exact null. Zero differences do
        # not change any permutation, so discard their duplicate signs.
        nonzero = [cs for cs in c_sums if cs]
        threshold = abs(math.fsum(nonzero))*(1-1e-12)
        if len(nonzero) <= 16:
            import itertools
            signs = itertools.product((-1,1),repeat=len(nonzero))
            extreme = sum(abs(math.fsum(s*cs for s,cs in zip(sign,nonzero))) >= threshold
                          for sign in signs)
            flips = 2**len(nonzero)
            p_raw = extreme/flips
            method = "exact"
        else:
            extreme = sum(abs(math.fsum(cs if rng.random()<.5 else -cs for cs in nonzero)) >= threshold
                          for _ in range(n_boot))
            flips = n_boot
            p_raw = (extreme + 1)/(n_boot + 1)
            method = "monte_carlo"
        raw_ps.append(p_raw)
        results.append({
            "name": name,
            "n_items": len(items),
            "n_clusters": n_clusters,
            "denominator": denominator,
            "max_cluster_share": max(c_weights)/denominator,
            "observed_diff": round(obs_diff, 6),
            "cluster_ci95": [round(lo, 6), round(hi, 6)],
            "ci95_excludes_zero": (lo > 0.0) or (hi < 0.0),
            "sign_flip":method, "n_sign_flips":flips,
            "p_raw": round(p_raw, 6),
            "n_boot": n_boot,
        })

    if raw_ps:
        # Unreported comparisons are conservatively assigned p=1. No O(K) padding.
        k = ledger.get("k_effective",len(raw_ps))
        holm = _holm_bonferroni(raw_ps,k)
        fdr = _bh_fdr(raw_ps,k)
        for r, ph, pf, p in zip(results, holm, fdr, raw_ps):
            if ledger:
                r["p_unrounded"] = p
            r["p_holm"] = ph
            r["p_bh_fdr"] = pf
            r["survives_holm_005"] = ph < 0.05

    require(ledger == family(spec_path,doc) and before == _sha256_file(spec_path),
            "comparison family changed during statistics")
    return {
        **ledger,
        "check": "stats_check",
        "sha256": before, "seed": seed,
        "sign_flip": results[0]["sign_flip"] if len({r["sign_flip"] for r in results})==1 else "mixed",
        "scorer_sha256": _sha256_file(Path(__file__)),
        "status": "pass",
        "n_comparisons": len(results),
        "scope": "statistic_computed_only",
        "all_significant": all(r["survives_holm_005"] and r["ci95_excludes_zero"] for r in results),
        "n_boot": n_boot,
        "comparisons": results,
    }
