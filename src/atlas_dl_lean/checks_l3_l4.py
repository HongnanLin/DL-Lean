"""Layer 3 Deterministic Verifiers: Data Air-Gap, Sealed Test Vault & Clustered Eval Statistics.

Incorporates 2024-2026 statistical & reproducibility rigor:
  - `split_audit`: checks exact ID, normalized text, structural group keys (SQL schema, video_id,
    image_id, subject_qid, set_id, passage), and optional perceptual image dHash zero-overlap.
  - `sealed_vault`: SHA-256 registration + access_count tracking for sealed test splits
    (flags `REPEATED_TEST_PEEK` if access_count > 1).
  - `stats_check`: paired cluster bootstrap 95% intervals,
    exact or Monte Carlo sign-flip p-values, and Holm-Bonferroni / Benjamini-Hochberg FDR corrections.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from .documents import loads
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .evidence import serialized, local


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ID aliases describe the same independent source across dataset exports.
SOURCE_GROUPS = {
    "video": (
        "source_video",
        "source_video_id",
        "original_video_id",
        "parent_video_id",
        "raw_video_id",
        "youtube_id",
        "video_id",
        "vid",
    ),
    "image": (
        "source_image",
        "source_image_id",
        "parent_image_id",
        "original_image_id",
        "image_id",
    ),
    "document": ("source_doc_id", "parent_doc_id", "doc_id", "document_id"),
    "subject": ("patient_id", "subject_id", "participant_id"),
}
DEFAULT_GROUPS = (
    "id",
    "unique_id",
    "sample_id",
    "question_id",
    "qid",
    "subject_qid",
    "set_id",
    "group_key",
    "group_id",
    "passage",
    "schema",
    "sql_schema",
    *(k for keys in SOURCE_GROUPS.values() for k in keys),
)
TEXT_FIELDS = ("question", "prompt", "input", "text")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        rows = [loads(line) for line in raw.splitlines() if line.strip()]
    else:
        try:
            data = loads(raw)
        except json.JSONDecodeError:
            # Evidence files need not have an extension.
            data = [loads(line) for line in raw.splitlines() if line.strip()]
        if isinstance(data, dict):
            arrays = [
                data[k]
                for k in ("items", "data", "records", "samples", "rows", "examples")
                if isinstance(data.get(k), list)
            ]
            if len(arrays) > 1:
                raise ValueError("ambiguous dataset fields")
            data = arrays[0] if arrays else [data]
        rows = data
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"malformed dataset row: {path.name}")
    return rows


def _source_values(row, family):
    for key in SOURCE_GROUPS[family]:
        if key in row and _norm_text(row[key]):
            value = _norm_text(row[key])
            yield value
            if family == "video":
                # QVHighlights vid = original identifier + "_start_end" in seconds.
                match = re.fullmatch(r"(.{11})_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)", value)
                if match and float(match[3]) > float(match[2]):
                    yield match[1]


def _norm_text(val: Any) -> str:
    s = str(val if val is not None else "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _extract_sql_tables(row: dict[str, Any]) -> set[str]:
    blob = " ".join(
        str(row.get(k) or "") for k in ("context", "schema", "sql_schema", "prompt", "input")
    )
    tables = set(
        re.findall(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?([A-Za-z0-9_]+)", blob, re.I)
    )
    return {t.lower() for t in tables}


def _dhash_image(img_path: Path) -> str | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    if not img_path.is_file():
        return None
    try:
        with Image.open(img_path) as im:
            g = im.convert("L").resize((9, 8))
            px = list(g.getdata())
        bits = 0
        for row in range(8):
            off = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if px[off + col] > px[off + col + 1] else 0)
        return f"{bits:016x}"
    except Exception:
        return None


def run_split_audit(
    train_or_dev_path: Path,
    test_path: Path,
    *,
    group_keys: list[str] | None = None,
    check_sql_schema: bool = True,
    check_dhash: bool = False,
) -> dict[str, Any]:
    """Verify zero ID, text, group/schema, and optional perceptual dHash overlap across splits."""
    rows_a = _load_rows(train_or_dev_path)
    rows_b = _load_rows(test_path)
    gkeys = list(dict.fromkeys((*DEFAULT_GROUPS, *(group_keys or ()))))
    text_keys = TEXT_FIELDS

    overlaps: dict[str, int] = {}
    samples: dict[str, list[str]] = {}
    failures: list[str] = []

    if not rows_a or not rows_b:
        failures.append("EMPTY_SPLIT")

    def complete(key):
        return all(
            all(type(r.get(key)) in (str, int) and _norm_text(r[key]) for r in part)
            for part in (rows_a, rows_b)
        )

    for key in group_keys or ():
        if not complete(key):
            failures.append(f"INCOMPLETE_GROUP_KEY: {key}")
    shared_source = False
    for family, keys in SOURCE_GROUPS.items():
        sources = [[set(_source_values(row, family)) for row in rows] for rows in (rows_a, rows_b)]
        if not any(any(part) for part in sources):
            continue
        if not all(all(part) for part in sources):
            failures.append(f"INCOMPLETE_SOURCE_ID: {family}")
        else:
            shared_source = True
        # If a parent identifier is supplied, a clip ID alone cannot replace it on other rows.
        parents = tuple(
            k for k in keys if k.startswith(("parent_", "original_", "source_", "raw_"))
        )
        if any(any(k in r for k in parents) for part in (rows_a, rows_b) for r in part):
            if not all(
                any(type(r.get(k)) in (str, int) and _norm_text(r[k]) for k in parents)
                for part in (rows_a, rows_b)
                for r in part
            ):
                failures.append(f"INCOMPLETE_PARENT_ID: {family}")
        a, b = (set().union(*part) for part in sources)
        shared = sorted(a & b)
        if shared:
            key = "source:" + family
            overlaps[key], samples[key] = len(shared), shared[:5]
            failures.append(f"SPLIT_GROUP_LEAKAGE ({family} origin): {len(shared)}")
    if not shared_source and not any(complete(k) for k in gkeys + list(text_keys)):
        failures.append("NO_SHARED_SPLIT_KEYS")
    for gk in gkeys:
        set_a = {_norm_text(r[gk]) for r in rows_a if gk in r and _norm_text(r[gk])}
        set_b = {_norm_text(r[gk]) for r in rows_b if gk in r and _norm_text(r[gk])}
        inter = sorted(set_a & set_b)
        if inter:
            overlaps[f"group:{gk}"] = len(inter)
            samples[f"group:{gk}"] = inter[:5]
            failures.append(
                f"SPLIT_GROUP_LEAKAGE ({gk}): {len(inter)} overlapping values (e.g. {inter[:3]})"
            )

    for tk in text_keys:
        set_a = {_norm_text(r[tk]) for r in rows_a if tk in r and len(_norm_text(r[tk])) >= 12}
        set_b = {_norm_text(r[tk]) for r in rows_b if tk in r and len(_norm_text(r[tk])) >= 12}
        inter = sorted(set_a & set_b)
        if inter:
            overlaps[f"text:{tk}"] = len(inter)
            samples[f"text:{tk}"] = [x[:80] for x in inter[:3]]
            failures.append(
                f"SPLIT_TEXT_LEAKAGE ({tk}): {len(inter)} identical texts across splits"
            )

    if check_sql_schema:
        tbl_a = set().union(*(_extract_sql_tables(r) for r in rows_a)) if rows_a else set()
        tbl_b = set().union(*(_extract_sql_tables(r) for r in rows_b)) if rows_b else set()
        inter = sorted(tbl_a & tbl_b)
        if inter:
            leaked_rows = sum(1 for r in rows_b if _extract_sql_tables(r) & tbl_a)
            overlaps["sql_schema_tables"] = len(inter)
            overlaps["sql_leaked_test_rows"] = leaked_rows
            samples["sql_schema_tables"] = inter[:5]
            failures.append(
                f"SQL_SCHEMA_LEAKAGE: {len(inter)} shared CREATE TABLE schemas leak into "
                f"{leaked_rows}/{len(rows_b)} test rows ({leaked_rows / max(1, len(rows_b)) * 100:.1f}%)"
            )

    if check_dhash:
        fingerprints = []
        for part, source in ((rows_a, train_or_dev_path), (rows_b, test_path)):
            values = set()
            for row in part:
                ip = row.get("image_path") or row.get("image")
                digest = None
                if isinstance(ip, str) and ip:
                    try:
                        digest = _dhash_image(local(source.parent.resolve(), ip))
                    except (ValueError, OSError):
                        pass
                if digest:
                    values.add(digest)
                else:
                    failures.append("DHASH_UNVERIFIED: missing or unreadable local image")
                    break
            fingerprints.append(values)
        shared = fingerprints[0] & fingerprints[1]
        if shared:
            overlaps["image_dhash"] = len(shared)
            failures.append(f"IMAGE_DHASH_LEAKAGE: {len(shared)} repeated image signatures")

    return {
        "check": "split_audit",
        "status": "pass" if not failures else "fail",
        "split_a_rows": len(rows_a),
        "split_b_rows": len(rows_b),
        "overlaps": overlaps,
        "overlap_samples": samples,
        "failures": failures,
    }


def _vault_path(project: Path) -> Path:
    d = project.resolve() / ".atlas-autopilot"
    path = d / "SEALED_TEST_VAULT.json"
    if path.resolve() != path.absolute():
        raise ValueError("indirect sealed registry path")
    return path


def _load_vault(project: Path) -> dict[str, Any]:
    vp = _vault_path(project)
    if vp.is_file():
        doc = loads(local(project, vp).read_text(encoding="utf-8"))
        if doc.get("schema") != "atlas.sealed-test-vault@1" or not isinstance(
            doc.get("splits"), dict
        ):
            raise ValueError("invalid access registry")
        return doc
    return {"schema": "atlas.sealed-test-vault@1", "splits": {}}


def _save_vault(project: Path, doc: dict[str, Any]) -> Path:
    vp = _vault_path(project)
    from .evidence import atomic

    atomic(vp, doc)
    return vp


@serialized
def sealed_test_register(project: Path, name: str, file_path: Path) -> dict[str, Any]:
    fp = local(project, file_path.absolute() if file_path.is_file() else file_path)
    doc = _load_vault(project)
    digest = _sha256_file(fp)
    if not name.strip() or not fp.stat().st_size:
        raise ValueError("empty split or name")
    for key, old in doc["splits"].items():
        if key == name or old["path"] == str(fp) or old["sha256"] == digest:
            if (key, old["path"], old["sha256"]) != (name, str(fp), digest):
                raise ValueError("sealed name/path/hash conflict")
            return dict(sealed_test_status(project), name=name, sha256=digest, reused=True)
    doc["splits"][name] = {
        "path": str(fp),
        "sha256": _sha256_file(fp),
        "registered_at": dt.datetime.now().isoformat(timespec="seconds"),
        "access_count": 0,
        "access_log": [],
    }
    vp = _save_vault(project, doc)
    return {
        "status": "pass",
        "vault": str(vp),
        "name": name,
        "sha256": doc["splits"][name]["sha256"],
    }


@serialized
def sealed_test_access(project: Path, name: str, reason: str) -> dict[str, Any]:
    doc = _load_vault(project)
    if name not in doc["splits"]:
        raise KeyError(f"Sealed split '{name}' not registered in SEALED_TEST_VAULT.json")
    entry = doc["splits"][name]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("missing evaluation reason")
    fp = local(project, entry["path"])
    actual_sha = _sha256_file(fp)
    entry["access_count"] = int(entry.get("access_count") or 0) + 1
    entry.setdefault("access_log", []).append(
        {
            "at": dt.datetime.now().isoformat(timespec="seconds"),
            "reason": reason[:200],
            "sha256_intact": actual_sha == entry["sha256"],
        }
    )
    _save_vault(project, doc)
    failures = []
    if actual_sha != entry["sha256"]:
        failures.append(f"SEALED_TEST_TAMPERED: SHA-256 mismatch for {name}")
    if entry["access_count"] > 1:
        failures.append(
            f"REPEATED_TEST_PEEK: sealed split '{name}' accessed {entry['access_count']} times (> 1); "
            f"risk of adaptive test-set overfitting"
        )
    return {
        "status": "fail" if failures else "pass",
        "name": name,
        "access_count": entry["access_count"],
        "sha256_intact": actual_sha == entry["sha256"],
        "failures": failures,
    }


def sealed_test_status(project: Path) -> dict[str, Any]:
    vp = _vault_path(project)
    if not vp.is_file():
        return {
            "check": "sealed_test",
            "present": False,
            "status": "warn",
            "failures": [],
            "splits": {},
        }
    doc = _load_vault(project)
    failures = []
    summary = {}
    seen = set()
    if not doc.get("splits"):
        failures.append("EMPTY_VAULT")
    for name, entry in (doc.get("splits") or {}).items():
        try:
            fp = local(project, entry["path"])
            intact = _sha256_file(fp) == entry.get("sha256")
        except (OSError, ValueError, KeyError, TypeError):
            intact = False
        cnt = int(entry.get("access_count") or 0)
        summary[name] = {"sha256_intact": intact, "access_count": cnt}
        if not intact:
            failures.append(f"SEALED_TEST_TAMPERED: {name}")
        log = entry.get("access_log")
        try:
            start = dt.datetime.fromisoformat(entry["registered_at"])
            valid = isinstance(log, list) and len(log) == cnt
            for item in log:
                stamp = dt.datetime.fromisoformat(item["at"])
                valid &= (
                    start <= stamp <= dt.datetime.now(tz=stamp.tzinfo)
                    and item.get("sha256_intact") is True
                    and isinstance(item.get("reason"), str)
                    and bool(item["reason"].strip())
                )
                start = stamp
        except (ValueError, TypeError, KeyError, AttributeError):
            valid = False
        if (
            entry.get("sha256") in seen
            or type(entry.get("access_count")) is not int
            or cnt < 0
            or not valid
        ):
            failures.append(f"INVALID_VAULT_HISTORY: {name}")
        seen.add(entry.get("sha256"))
        if cnt > 1:
            failures.append(f"REPEATED_TEST_PEEK: {name} accessed {cnt} times (> 1)")
    return {
        "check": "sealed_test",
        "present": True,
        "status": "fail" if failures else "warn",
        "detail": ", ".join(failures)
        or "Registry only. Direct filesystem access is not observable.",
        "direct_access_verified": False,
        "splits": summary,
        "failures": failures,
    }


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 6)
    return adj


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(1.0, pvals[idx] * m / (rank_rev + 1))
        running_min = min(running_min, val)
        adj[idx] = round(running_min, 6)
    return adj


def _cluster_summary(items, n_boot, rng):
    """Same weights, draw order and percentile convention for single and paired estimates."""
    from .evidence import require, typed

    clusters: dict[str | int, list[float]] = defaultdict(list)
    weights: dict[str | int, list[float]] = defaultdict(list)
    seen, groups, kinds = set(), {}, {}
    for i, it in enumerate(items):
        identifiers = (
            "cluster_id",
            *SOURCE_GROUPS["video"],
            *SOURCE_GROUPS["image"],
            *SOURCE_GROUPS["subject"],
            *SOURCE_GROUPS["document"],
        )
        cid = next((it[k] for k in identifiers if k in it), None)
        require(
            type(cid) in (str, int) and str(cid).strip() == str(cid) and str(cid),
            "missing cluster id",
        )
        require(kinds.setdefault(str(cid), type(cid)) is type(cid), "ambiguous cluster id")
        if "id" in it:
            require(
                type(it["id"]) in (str, int)
                and str(it["id"]).strip()
                and str(it["id"]) not in seen,
                "missing/duplicate item id",
            )
            seen.add(str(it["id"]))
        for family in SOURCE_GROUPS:
            for key in _source_values(it, family):
                require(
                    groups.setdefault((family, key), cid) == cid,
                    "same source split across statistical clusters",
                )
        require(typed(it["ours"]) and typed(it["base"]), "nonfinite pair")
        weight = it.get("weight", 1)
        require(typed(weight) and weight > 0, "each item needs a positive finite weight")
        diff = (float(it["ours"]) - float(it["base"])) * weight
        require(typed(diff), "nonfinite difference")
        clusters[cid].append(diff)
        weights[cid].append(weight)
    require(not seen or len(seen) == len(items), "incomplete item IDs")
    # Canonical numeric (rather than lexicographic) order for numeric IDs.
    cids = sorted(clusters, key=lambda x: (type(x).__name__, x))
    n_clusters = len(cids)
    require(n_clusters >= 2, "need at least two clusters")
    # Sample independent clusters uniformly, retaining all observations
    # and their locked measurement weights within each sampled cluster.
    c_sums = [math.fsum(clusters[c]) for c in cids]
    c_weights = [math.fsum(weights[c]) for c in cids]
    denominator = math.fsum(c_weights)
    obs_diff = math.fsum(c_sums) / denominator
    require(typed(obs_diff) and typed(denominator), "nonfinite paired estimate")

    boots = []
    for _ in range(n_boot):
        tot_d = 0.0
        tot_n = 0
        for _ in range(n_clusters):
            j = rng.randrange(n_clusters)
            tot_d += c_sums[j]
            tot_n += c_weights[j]
        require(
            typed(tot_d) and typed(tot_n) and typed(tot_d / tot_n), "nonfinite bootstrap statistic"
        )
        boots.append(tot_d / tot_n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot) - 1]
    return c_sums, c_weights, denominator, obs_diff, lo, hi


def score_interval(items):
    """Descriptive interval with the registered defaults. Never asserts statistical significance."""
    _, _, _, observed, lo, hi = _cluster_summary(items, 4000, random.Random(2026))
    return {"observed_diff": round(observed, 6), "cluster_ci95": [round(lo, 6), round(hi, 6)]}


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
          "name": "Candidate vs baseline",
          "items": [{"cluster_id": "vid_01", "ours": 1.0, "base": 0.0}, ...]
        }
      ]
    }
    """
    doc = loads(spec_path.read_text(encoding="utf-8"))
    comps = doc.get("comparisons") or []
    from .evidence import require

    require(
        isinstance(comps, list) and comps and type(n_boot) is int and 100 <= n_boot <= 100000,
        "empty comparisons or invalid bootstrap count",
    )
    require(
        all(
            isinstance(row, dict)
            and isinstance(row.get("name"), str)
            and row["name"].strip()
            and row["name"] == row["name"].strip()
            for row in comps
        ),
        "use named comparisons",
    )
    require(len({c["name"] for c in comps}) == len(comps), "duplicate comparison")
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
        threshold = abs(math.fsum(nonzero)) * (1 - 1e-12)
        if len(nonzero) <= 16:
            import itertools

            signs = itertools.product((-1, 1), repeat=len(nonzero))
            extreme = sum(
                abs(math.fsum(s * cs for s, cs in zip(sign, nonzero))) >= threshold
                for sign in signs
            )
            flips = 2 ** len(nonzero)
            p_raw = extreme / flips
            method = "exact"
        else:
            extreme = sum(
                abs(math.fsum(cs if rng.random() < 0.5 else -cs for cs in nonzero)) >= threshold
                for _ in range(n_boot)
            )
            flips = n_boot
            p_raw = (extreme + 1) / (n_boot + 1)
            method = "monte_carlo"
        raw_ps.append(p_raw)
        results.append(
            {
                "name": name,
                "n_items": len(items),
                "n_clusters": n_clusters,
                "denominator": denominator,
                "max_cluster_share": max(c_weights) / denominator,
                "observed_diff": round(obs_diff, 6),
                "cluster_ci95": [round(lo, 6), round(hi, 6)],
                "ci95_excludes_zero": (lo > 0.0) or (hi < 0.0),
                "sign_flip": method,
                "n_sign_flips": flips,
                "p_raw": round(p_raw, 6),
                "n_boot": n_boot,
            }
        )

    if raw_ps:
        holm = _holm_bonferroni(raw_ps)
        fdr = _bh_fdr(raw_ps)
        for r, ph, pf in zip(results, holm, fdr):
            r["p_holm"] = ph
            r["p_bh_fdr"] = pf
            r["survives_holm_005"] = ph < 0.05

    return {
        "check": "stats_check",
        "sha256": _sha256_file(spec_path),
        "seed": seed,
        "sign_flip": results[0]["sign_flip"]
        if len({r["sign_flip"] for r in results}) == 1
        else "mixed",
        "scorer_sha256": _sha256_file(Path(__file__)),
        "status": "pass",
        "n_comparisons": len(results),
        "scope": "statistic_computed_only",
        "all_significant": all(r["survives_holm_005"] and r["ci95_excludes_zero"] for r in results),
        "n_boot": n_boot,
        "comparisons": results,
    }
