"""Group-aware split checks. No project code is evaluated."""
from __future__ import annotations

import hashlib
import json
from .documents import loads
from .integrity import local
import re
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ID aliases describe the same independent source across dataset exports.
SOURCE_GROUPS = {
    "video": ("source_video", "source_video_id", "original_video_id", "parent_video_id",
              "raw_video_id", "youtube_id", "video_id", "vid"),
    "image": ("source_image", "source_image_id", "parent_image_id", "original_image_id", "image_id"),
    "document": ("source_doc_id", "parent_doc_id", "doc_id", "document_id"),
    "subject": ("patient_id", "subject_id", "participant_id"),
}
DEFAULT_GROUPS = ("id", "unique_id", "sample_id", "question_id", "qid", "subject_qid",
                  "set_id", "group_key", "group_id", "passage", "schema", "sql_schema",
                  *(k for keys in SOURCE_GROUPS.values() for k in keys))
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
            arrays = [data[k] for k in ("items", "data", "records", "samples", "rows", "examples")
                      if isinstance(data.get(k), list)]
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
                # A segment id can encode the original 11-character identifier and second offsets.
                match = re.fullmatch(r"(.{11})_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)", value)
                if match and float(match[3]) > float(match[2]):
                    yield match[1]


def _norm_text(val: Any) -> str:
    s = str(val if val is not None else "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _extract_sql_tables(row: dict[str, Any]) -> set[str]:
    blob = " ".join(str(row.get(k) or "") for k in ("context", "schema", "sql_schema", "prompt", "input"))
    tables = set(re.findall(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?([A-Za-z0-9_]+)", blob, re.I))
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
            px = list(g.get_flattened_data() if hasattr(g,"get_flattened_data") else g.getdata())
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
        return all(all(type(r.get(key)) in (str, int) and _norm_text(r[key]) for r in part)
                   for part in (rows_a, rows_b))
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
        parents = tuple(k for k in keys if k.startswith(("parent_", "original_", "source_", "raw_")))
        if any(any(k in r for k in parents) for part in (rows_a, rows_b) for r in part):
            if not all(any(type(r.get(k)) in (str, int) and _norm_text(r[k]) for k in parents)
                       for part in (rows_a, rows_b) for r in part):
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
            failures.append(f"SPLIT_GROUP_LEAKAGE ({gk}): {len(inter)} overlapping values (e.g. {inter[:3]})")

    for tk in text_keys:
        set_a = {_norm_text(r[tk]) for r in rows_a if tk in r and len(_norm_text(r[tk])) >= 12}
        set_b = {_norm_text(r[tk]) for r in rows_b if tk in r and len(_norm_text(r[tk])) >= 12}
        inter = sorted(set_a & set_b)
        if inter:
            overlaps[f"text:{tk}"] = len(inter)
            samples[f"text:{tk}"] = [x[:80] for x in inter[:3]]
            failures.append(f"SPLIT_TEXT_LEAKAGE ({tk}): {len(inter)} identical texts across splits")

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
                f"{leaked_rows}/{len(rows_b)} test rows ({leaked_rows/max(1,len(rows_b))*100:.1f}%)"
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
