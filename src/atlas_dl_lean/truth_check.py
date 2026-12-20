"""Deterministic verification reports, certificate recording and independent review briefs.

Both scopes require a frozen plan, scope-specific checks, calibration and review.
Submission adds one recorded measurement per sealed panel, inventory and manuscript.
A preflight never authorizes use.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import json
from .documents import loads
import re
from pathlib import Path
from typing import Any

from . import evidence as ev
from .checks_l1_l2 import scan_scripts_static as scan_scripts_static
from .checks_l3_l4 import sealed_test_status as sealed_test_status
from .inventory import fidelity, inventory

_check_baseline_fidelity = fidelity
_check_disk_inventory = inventory


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@ev.checked
def _check_eval_lock(project: Path) -> dict[str, Any]:
    el_path = project / ".atlas-autopilot" / "EVAL_LOCK.json"
    if not el_path.is_file():
        return {"status": "fail", "detail": "EVAL_LOCK.json missing"}
    try:
        doc = loads(ev.local(project, el_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"status": "fail", "detail": f"EVAL_LOCK.json unreadable: {exc}"}
    files = doc.get("files") or {}
    if not isinstance(files, dict) or not files:
        return {"status": "fail", "detail": "EVAL_LOCK.json locks 0 files"}
    drifted = []
    missing = []
    for rel, expected in files.items():
        fp = Path(rel) if Path(rel).is_absolute() else (project / rel)
        exp_sha = expected.get("sha256") if isinstance(expected, dict) else str(expected)
        try:
            fp = ev.local(project, fp)
        except (OSError, ValueError):
            missing.append(rel)
            continue
        if not exp_sha or _sha256_file(fp) != exp_sha:
            drifted.append(rel)
    if missing or drifted:
        return {
            "status": "fail",
            "locked_count": len(files),
            "missing": missing[:5],
            "drifted": drifted[:5],
            "detail": f"missing={len(missing)}, drifted={len(drifted)}",
        }
    return {
        "status": "pass",
        "locked_count": len(files),
        "detail": f"{len(files)} locked files intact",
    }


@ev.checked
def _check_harness_lock(project: Path) -> dict[str, Any]:
    hl_path = project / ".atlas-autopilot" / "HARNESS_LOCK.json"
    if not hl_path.is_file():
        return {"status": "fail", "detail": "HARNESS_LOCK.json missing"}
    try:
        doc = loads(ev.local(project, hl_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"status": "fail", "detail": f"HARNESS_LOCK.json unreadable: {exc}"}
    result = calibration_metadata(doc)
    if result["status"] == "declared":
        ev.metric(project, doc)
        result.update(status="pass", evidence="current_metric_sha256")
    return result


def _calibration_replay(root, doc, check_id, plan, target):
    """Re-read the calibrated baseline using independent inputs and the locked denominator."""
    rows = [r for r in ev.cert_rows(root) if r.get("id", r["name"]) == check_id]
    ev.require(
        len(rows) == 1,
        "provide exactly one native calibration certificate (default id: calibration)",
    )
    row = rows[0]
    ev.require(
        row["name"] in ("single_exact", "single_mean", *ev.TEMPORAL),
        "use a single-arm calibration score, separate from comparison claims",
    )
    proof = ev.replay(root, row)
    ev.require(
        proof["n"] == doc["n_samples"], "official calibration sample count differs from replay"
    )
    panel, predictions = [ev.local(root, k) for k in (row.get("input_order") or row["inputs"])]
    locked = loads(ev.local(root, ".atlas-autopilot/EVAL_LOCK.json").read_bytes())["files"]
    ev.require(
        any(
            ev.local(root, k) == panel
            and ev.digest(panel) == (v.get("sha256") if isinstance(v, dict) else v)
            for k, v in locked.items()
        ),
        "calibration panel is outside EVAL_LOCK",
    )
    ev.require(
        doc.get("model_id") == target["backbone"]
        and doc.get("model_id") == doc.get("anchor_model_id"),
        "require identical model_id and anchor_model_id for a frozen checkpoint",
    )
    for profile in plan.get("panels", {}).values():
        v = profile.get("verification") or {}
        ev.require(
            v.get("predictions") and (root / v["predictions"]).resolve() != predictions,
            "the candidate cannot calibrate itself",
        )
    if row["name"] in ev.TEMPORAL:
        value = proof["metrics"][doc["metric_name"]]
    else:
        value = proof["ours"]
    if row["name"] == "single_mean":
        ev.require(
            not re.search(
                r"accuracy|exact.?match|gsm.?8k|R1@|mAP|mIoU|Hit@?1",
                doc.get("metric_name", ""),
                re.I,
            ),
            "calibration needs raw predictions for this metric",
        )
    unit = doc.get("score_unit", "points")
    ev.require(
        math.isclose(
            value * (100 if unit == "points" else 1), doc["measured_score"], abs_tol=1e-4, rel_tol=0
        ),
        "calibrated value differs from replay",
    )
    from . import reference_panels

    dataset = " ".join(str(doc.get(k) or "") for k in ("benchmark", "dataset", "official_citation"))
    known = reference_panels.identify(dataset, doc.get("split", ""), row["name"], calibration=True)
    named = reference_panels.identify(
        target["dataset"], target["split"], target["verification"]["scorer"]
    )
    if named:
        ev.require(
            not known or known == named, "official calibration contradicts the frozen benchmark"
        )
        ev.require(
            row["name"]
            == ("single_exact" if named == "gsm8k-test" else target["verification"]["scorer"]),
            "calibration does not replay the official scorer",
        )
        known = named
    result = dict(check_id=check_id, measured_sha256=row["sha256"], n_samples=proof["n"])
    if known:
        result["reference_panel"] = reference_panels.check(known, panel)["content_sha256"]
        if known == "gsm8k-test":
            reference_panels.verify_gsm_answers(predictions, doc.get("parser", "native"))
    return result, predictions


def calibration_source(root, file, line, quote, precision, source_unit, check_id="calibration"):
    """Calibrate each primary panel. A single verified backbone cannot cover other protocols."""
    lock = ev.local(root, ".atlas-autopilot/HARNESS_LOCK.json")
    raw = lock.read_bytes()
    doc = loads(raw)
    plan = ev._history(root)[0]["plan"]
    panels = plan["panels"]
    first = doc.get("panel_key", "primary" if "primary" in panels else next(iter(panels)))
    others = doc.get("additional_calibrations", {})
    ev.require(
        first in panels and type(others) is dict and set(others) == set(panels) - {first},
        "provide one calibration per frozen panel in additional_calibrations",
    )
    runs = {}
    results = {}
    for key, panel in panels.items():
        if key == first:
            harness = doc
            ref = dict(file=file, line=line, quote=quote)
            ident, digits, unit = check_id, precision, source_unit
        else:
            item = others[key]
            harness, ref = item["harness"], item["excerpt"]
            ident, digits, unit = item["check_id"], item["precision"], item["source_unit"]
        ev.require(harness.get("panel_key", key) == key, "calibration panel differs")
        for field in ("eval_panel_id", "protocol_fingerprint"):
            if len(panels) > 1 or field in harness:
                ev.require(
                    harness.get(field) == panel[field], f"calibration {field} differs for {key}"
                )
        value, predictions = _calibration_record(
            root, plan, panel, harness, ref, digits, unit, ident
        )
        identity = tuple(
            panel[f]
            for f in (
                "backbone",
                "dataset",
                "split",
                "prompt_decode",
                "budget",
                "protocol_fingerprint",
            )
        )
        ev.require(
            runs.setdefault(predictions, identity) == identity,
            "calibration predictions reused across protocols",
        )
        results[key] = value
    result = results.pop(first)
    if results:
        result.update(panel_key=first, additional_calibrations=results)
    ev.require(lock.read_bytes() == raw, "harness changed while binding")
    return dict(result, harness_sha256=hashlib.sha256(raw).hexdigest())


def _calibration_record(root, plan, profile, doc, excerpt, precision, source_unit, check_id):
    from . import comparison_protocol as protocol

    measured = calibration_metadata(doc)
    ev.require(measured["status"] == "declared", measured["detail"])
    ev.metric(root, doc)
    ev.require(
        type(doc.get("n_samples")) is int
        and doc["n_samples"] >= 50
        and doc.get("full_official") is True
        and doc.get("smoke_only") is False,
        "require a full official calibration with n_samples >= 50 and smoke_only=false",
    )
    unit = doc.get("score_unit", "points")
    ev.require(source_unit in ("points", "fraction"), "declare original publication units")
    path, text = protocol.excerpt(root, excerpt)
    quote = excerpt["quote"]
    ev.require(
        not path.is_relative_to(root / "paper")
        and path != ev.local(root, doc["metric_source"].split("#", 1)[0]),
        "independent calibration excerpt required",
    )
    value = (
        doc["official_score"]
        * (100 if unit == "fraction" else 1)
        / (100 if source_unit == "fraction" else 1)
    )
    protocol.number(text, value, precision, quote=quote)
    ev.require(abs(value - round(value, precision)) < 1e-10, "unpublished calibration digits")
    replay, predictions = _calibration_replay(root, doc, check_id, plan, profile)
    return dict(
        schema="atlas.calibration-source@1",
        excerpt=excerpt,
        source_unit=source_unit,
        precision=precision,
        replay=replay,
        source_sha256=ev.digest(path),
    ), predictions


@ev.serialized
def bind_calibration(project, **kwargs):
    root = project.resolve()
    payload = calibration_source(root, **kwargs)
    target = root / ".atlas-autopilot/CALIBRATION_SOURCE.json"
    ev.require(not target.is_symlink(), "indirect calibration source")
    if target.exists():
        old = ev.local(root, target)
        if loads(old.read_bytes()) == payload:
            return dict(status="pass", reused=True, verified=False)
        archive = target.parent / "calibration-history"
        ev.require(not archive.is_symlink(), "linked calibration history")
        archive.mkdir(exist_ok=True)
        copy = archive / (ev.digest(old) + ".json")
        ev.require(
            not copy.is_symlink() and (not copy.exists() or ev.digest(copy) == ev.digest(old)),
            "calibration history differs from original",
        )
        if not copy.exists():
            with copy.open("xb") as f:
                f.write(old.read_bytes())
    ev.atomic(target, payload)
    return dict(status="pass", verified=False, source_sha256=payload["source_sha256"])


@ev.checked
def release_calibration(project):
    result = _check_harness_lock(project)
    if result["status"] != "pass":
        return result
    path = ".atlas-autopilot/CALIBRATION_SOURCE.json"
    ev.require(
        (project / path).is_file(),
        "missing CALIBRATION_SOURCE.json; bind an official excerpt with calibration-source",
    )
    pinned = loads(ev.local(project, path).read_bytes())
    observed = calibration_source(
        project,
        **pinned["excerpt"],
        source_unit=pinned["source_unit"],
        precision=pinned["precision"],
        check_id=pinned["replay"]["check_id"],
    )
    ev.require(
        pinned == observed, "calibration excerpt or harness changed; recheck the external source"
    )
    return dict(result, external_value_checked=True)


@ev.checked
def calibration_metadata(doc):
    """Metadata preview only. The original metric must be re-read before approval."""
    off = doc.get("official_score")
    meas = doc.get("measured_score")
    cit = doc.get("official_citation")
    cit = cit.strip() if isinstance(cit, str) else ""
    issues = []
    if re.search(
        r"(?i)(?:^|\b)(?:self[ _-]?(?:reference|replay|measurement)|own[ _-]run|same[ _-]panel|local[ _-]run)\b",
        cit,
    ) or cit.casefold() in ("self", "replay", "n/a", "none", "unknown", "tbd"):
        issues.append("missing independent calibration citation")
    cap = doc.get("max_gap_pp", 1.5)
    if not cit or not ev.typed(off) or not ev.typed(meas) or not ev.typed(cap) or not 0 <= cap <= 2:
        issues.append("missing official citation or invalid scores/tolerance")
    else:
        unit = doc.get("score_unit")
        if "score_unit" not in doc and max(abs(off), abs(meas)) > 1:
            unit = "points"  # unambiguous legacy raw units
        if unit not in ("points", "fraction") or (
            unit == "fraction" and not (0 <= off <= 1 and 0 <= meas <= 1)
        ):
            issues.append("invalid or ambiguous calibration units; declare points or fraction")
        gap = abs(off - meas) * (100 if unit == "fraction" else 1)
        # A historical tolerance may tighten the current 1.5 pp cap, never relax it.
        if (
            gap > min(cap, 1.5) + 1e-6
            or not ev.typed(doc.get("gap_pp", gap))
            or abs(gap - abs(doc.get("gap_pp", gap))) > 1e-4
        ):
            issues.append(f"recomputed gap {gap:g}pp exceeds tolerance or disagrees")
    if not doc.get("metric_source") or not re.fullmatch(
        r"[0-9a-f]{64}", str(doc.get("artifact_sha256") or "")
    ):
        issues.append("missing measured metric source or SHA256")
    if "score" in doc and (not ev.typed(doc["score"]) or doc["score"] != meas):
        issues.append("calibration has two different scores")
    dataset = " ".join(str(doc.get(k) or "") for k in ("benchmark", "dataset", "split")) + " " + cit
    count = doc.get("n_samples")
    # Pinned public split cardinalities catch a subset labelled "full".
    # They cannot establish equality of IDs, prompts or decoding by themselves.
    if doc.get("full_official") is True:
        if re.search(r"gsm[\s_-]*8k", dataset, re.I) and count != 1319:
            issues.append(f"GSM8K official test requires 1319 items, observed {count}")
        if (
            re.search(r"qv[\s_-]*highlights", dataset, re.I)
            and re.search(r"val(?:idation)?\b|_val_", dataset, re.I)
            and count != 1550
        ):
            issues.append(f"QVHighlights validation requires 1550 queries, observed {count}")
    if doc.get("self_reference_suspect"):
        issues.append("flagged self_reference_suspect=True")
    if doc.get("status") != "passed":
        issues.append(f"status={doc.get('status')}")
    if doc.get("smoke_only"):
        issues.append("smoke_only=True")
    return {
        "status": "fail" if issues else "declared",
        "official_score": off,
        "measured_score": meas,
        "official_citation": cit,
        "detail": "; ".join(issues) if issues else f"declared {meas} vs official {off}, cite={cit}",
    }


_check_results_board = ev.board


_check_skeptic = ev.skeptic
_check_certificates = ev.certificates


def _render_bundle(project: Path, report: dict[str, Any]) -> str:
    icon = {"pass": "🟢 PASS", "warn": "🟡 WARN", "fail": "🔴 FAIL"}
    lines = [
        f"# 1-Page Legibility Proof Bundle · `{project.name}`",
        "",
        f"> Generated: {report['generated_at']} ｜ Task Type: `{report['task_type']}` ｜ Overall Verdict: **{icon.get(report['status'], report['status'])}**",
        f"> Hard Failures: `{len(report['hard_failures'])}` ｜ Warnings: `{len(report['warnings'])}`",
        "",
        "## 1. 4-Layer DL-Lean Gate Scorecard",
        "",
        "| Gate | Layer | Verdict | Concrete Evidence |",
        "| --- | :---: | :---: | --- |",
    ]
    layer_map = {
        "recomputed_checks": "Replay",
        "obligations": "L1–L4",
        "revision_integrity": "L4",
        "paper_claims": "L4",
        "static_scan": "L2",
        "eval_lock": "L3",
        "sealed_test": "L3",
        "harness_lock": "L3",
        "baseline_fidelity": "L4",
        "results_board": "L4",
        "disk_inventory": "L4",
        "skeptic_audit": "Outsider",
    }
    for k, v in report["checks"].items():
        st = icon.get(v.get("status", "warn"), str(v.get("status")))
        det = str(v.get("detail") or "").replace("|", "\\|")
        lines.append(f"| `{k}` | {layer_map.get(k, '-')} | {st} | {det} |")

    for row in report["checks"].get("obligations", {}).get("obligations", []):
        if row["status"] != "pass":
            lines.append(
                f"| {row['panel']} / {row['check']} | required | missing | {row['remedy']} |"
            )
    for key, later in report["checks"].get("obligations", {}).get("deferred", {}).items():
        lines.append(f"| {key} | submission | deferred | {', '.join(later)} |")
    if report["hard_failures"]:
        lines.extend(["", "## 2. Blocking Red Lights (Must Fix Before Scaling / Submission)"])
        lines.extend(f"- 🔴 {f}" for f in report["hard_failures"])

    lines.extend(
        [
            "",
            "## 3. Human PI 5-Minute Spot-Check Checklist",
            "- [ ] Inspect 5 winning rows in `RAW_SPOTCHECK_CARD.md` (rule out parser/format/repetition exploits)",
            "- [ ] Inspect 30-line core method vs strongest rival diff (rule out silent controller swap / proxy)",
            "- [ ] Confirm Placebo / Negative-Control arm collapses near 0 gain",
            "- [ ] Confirm any omitted disk run is justified in `.atlas-autopilot/OMISSION_MANIFEST.json`",
            "",
        ]
    )
    return "\n".join(lines)


def run_truth_check(
    project: Path,
    *,
    task_type: str = "deterministic",
    out_bundle: str = "",
    skip_static_scan: bool = False,
    target_id="",
    scope="submission",
    preflight=False,
) -> dict[str, Any]:
    proj = project.resolve()
    report = ev.verdict(
        proj,
        scope,
        target_id,
        task_type=task_type,
        include_deferred=not preflight and scope != "probe_only",
        skip_static_scan=skip_static_scan,
        preflight=preflight,
    )
    report.update(
        tool="atlas-dl-lean",
        command="truth-check",
        project=str(proj),
        generated_at=dt.datetime.now().isoformat(timespec="seconds"),
    )
    if out_bundle == "-" or report.get("preflight"):
        return report
    bundle_path = (
        Path(out_bundle)
        if out_bundle
        else (proj / ".atlas-autopilot" / "LEGIBILITY_PROOF_BUNDLE.md")
    )
    if bundle_path.exists() and not out_bundle:
        bundle_path = (
            proj
            / ".atlas-autopilot"
            / "audits"
            / dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            / bundle_path.name
        )
    ev.require(bundle_path.resolve() == bundle_path.absolute(), "indirect proof bundle path")
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with bundle_path.open("x", encoding="utf-8") as out:
        out.write(_render_bundle(proj, report))
    report["bundle_path"] = str(bundle_path)
    return report


@ev.serialized
def record_certificate(
    project: Path,
    name: str,
    layer: str,
    status: str,
    evidence: str,
    evidence_file="",
    inputs=(),
    check_id="",
) -> dict[str, Any]:
    d = project.resolve() / ".atlas-autopilot"
    d.mkdir(parents=True, exist_ok=True)
    cp = d / "DL_LEAN_CERTIFICATES.json"
    ev.require(not cp.is_symlink(), "linked certificate registry")
    doc = (
        loads(ev.local(project, cp).read_text(encoding="utf-8"))
        if cp.is_file()
        else {"schema": "atlas.dl-lean-cert@1", "certificates": []}
    )
    name = name.replace("-", "_")
    extra = {}
    if evidence_file:
        path = ev.local(project, evidence_file)
        data = loads(path.read_bytes())
        ev.require(
            data["check"] == name, f"check mismatch, file reports {data['check']}, requested {name}"
        )
        ev.require(
            data["status"] == status and not (status == "pass" and data.get("failures")),
            "status or failures disagree with requested verdict",
        )
        extra = dict(
            evidence_file=evidence_file,
            sha256=ev.digest(path),
            inputs=ev.input_hashes(project, inputs),
        )
    if not extra and status == "pass":
        doc.setdefault("notes", []).append(dict(name=name, layer=layer, note=evidence[:400]))
        ev.atomic(cp, doc)
        return dict(
            status="warn", certified=False, detail="note only, provide --evidence-file and --input"
        )
    key = check_id or name
    if status == "pass":
        extra.update(input_order=list(inputs))
        ev.replay(project, dict(name=name, layer=layer, status=status, **extra))
    previous = [c for c in doc["certificates"] if c.get("id", c.get("name")) == key]
    if len(previous) == 1 and status == "pass":
        old = previous[0]
        if (
            old["name"] == name
            and old["layer"] == layer
            and old["status"] == "pass"
            and old["sha256"] == extra["sha256"]
            and [old["inputs"][k] for k in old.get("input_order", old["inputs"])]
            == [extra["inputs"][k] for k in inputs]
            and ev.local(project, old["evidence_file"]) == path
            and [ev.local(project, k) for k in old.get("input_order", old["inputs"])]
            == [ev.local(project, k) for k in inputs]
        ):
            ev.replay(project, old)
            return dict(
                status="pass",
                certified=True,
                reused=True,
                certificates_file=str(cp),
                count=len(doc["certificates"]),
            )
    if cp.exists():
        archive = d / "certificate-history"
        ev.require(not archive.is_symlink(), "linked certificate history")
        archive.mkdir(exist_ok=True)
        copy = archive / (ev.digest(cp) + ".json")
        ev.require(
            not copy.is_symlink() and (not copy.exists() or ev.digest(copy) == ev.digest(cp)),
            "certificate history differs from the original",
        )
        if not copy.exists():
            with copy.open("xb") as f:
                f.write(cp.read_bytes())
    doc.setdefault("history", []).extend(previous)
    certs = [c for c in (doc.get("certificates") or []) if c.get("id", c.get("name")) != key]
    certs.append(
        {
            "id": key,
            "name": name,
            "layer": layer,
            "status": status,
            "evidence": evidence[:400],
            **extra,
            "recorded_at": dt.datetime.now().isoformat(timespec="seconds"),
        }
    )
    doc["certificates"] = certs
    ev.atomic(cp, doc)
    return {
        "status": status,
        "recorded": True,
        "certified": status == "pass",
        "certificates_file": str(cp),
        "count": len(certs),
    }


def certify(project: Path, name: str, inputs, check_id=""):
    """Record only passing native replays. Never accept a user-supplied status."""
    root = project.resolve()
    ev.require(name in ev.REGISTRY, "unknown verifier")
    paths = [ev.local(root, item) for item in inputs]
    rel = [str(p.relative_to(root)) for p in paths]
    before = ev.input_hashes(root, rel)
    proof = ev.recompute(name, paths)
    if proof.get("status") != "pass" or proof.get("failures"):
        return dict(proof, certified=False, status="fail")
    ev.require(ev.input_hashes(root, rel) == before, "inputs changed during certification")
    raw = json.dumps(proof, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    base = root / ".atlas-autopilot"
    folder = base / "replays"
    ev.require(not base.is_symlink() and not folder.is_symlink(), "indirect replay directory")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (hashlib.sha256(raw).hexdigest() + ".json")
    # At most one writer creates each immutable payload. Registry writers are
    # serialized separately by record_certificate, which replays from disk.
    with ev.review_events.directory_lock(folder, writer=True):
        ev.require(not target.is_symlink(), "indirect replay target")
        if not target.exists():
            with target.open("xb") as out:
                out.write(raw)
        else:
            ev.require(ev.local(root, target).read_bytes() == raw, "modified replay cache")
        ev.require(ev.input_hashes(root, rel) == before, "stale inputs")
        output = str(target.relative_to(root))
        result = record_certificate(
            root, name, ev.REGISTRY[name][0], "pass", "", output, rel, check_id
        )
    return dict(result, evidence_file=output, check_id=check_id or name, verified=False)


def build_bounty_brief(
    project: Path,
    *,
    paper_path: str = "",
    task_type: str = "deterministic",
    scope="submission",
    target_id="",
    inputs=(),
) -> dict[str, Any]:
    import shlex
    from . import review_events

    proj = project.resolve()
    if target_id and not review_events.VALID_TARGET.fullmatch(target_id):
        raise ValueError("invalid audit target")
    if bool(target_id) != bool(inputs):
        raise ValueError("provide both --target-id and --input for an identified audit")
    header = (
        f"target={target_id} scope={scope} revision={ev.review_id(proj, inputs)}" if inputs else ""
    )
    target_flag = " --target-id " + shlex.quote(target_id) if target_id else ""
    evidence_files = (
        "、".join(str(p) for p in inputs) if inputs else "未绑定材料与目标，本简报只能用于诊断。"
    )
    paper_line = f"- 论文手稿：`{paper_path}`" if paper_path else f"- 论文目录：`{proj / 'paper'}`"
    brief = f"""请独立判断这版研究结论的证据够不够。你要同时给出最强支持和最强反证，发现问题和排除嫌疑同样有价值。零历史上下文、异构模型与只读执行由平台核实。只读已有材料，不运行项目提供的程序，不登记自己的裁决。

审查范围是 {scope}，任务类型为 {task_type}。项目根目录为 {proj}。
{paper_line}
本次材料包括 {evidence_files}

先运行 atlas-dl-lean obligations --project {shlex.quote(str(proj))}，逐面板核对测量类型、独立样本、实现和对照范围是否与实际代码一致。不能将训练方法降格成纯评测，也不能用静态扫描代替运行证据。复核正文中未被结构化核验覆盖的主张、图表、宏展开和跨行描述，并确认封存集的实际隔离。

核对单源表、精确权重、提示解码和官方评测脚本，审查官方校准、上限探针、实际轮次与模板使用记录。开发集初胜后应在下一轮进入官方评测，单一模板最多两轮。跨架构移植须人工确认 Hook、归一化、残差相加的实际执行顺序。核对正确性翻转和原始文本逐字一致率，未执行的对照记 N/A。

先不看作者的分析，从原始输出复算主指标、样本数和缺失样本。对本地配对实验，分层抽取胜、负、平和无效样本。若只引用对手的论文结果，抽查我方实际预测和失败样本，到原文核实对手的表号、行列、协议、量纲和精度。没有对手预测不要求复现，也不能由一个文献数值推出配对显著性。记录抽样方法、各层总数和可回查的样本 ID。

用下面的只读预检交叉检查。它不会查询你尚未出具的结论，也不能放行。

    atlas-dl-lean truth-check --project {shlex.quote(str(proj))} --scope {scope}{target_flag} --task-type {task_type} --preflight --out-bundle -

再对照作者的解释。逐项核查主张与代码是否一致、是否排除混杂、是否完整呈现有利和不利结果、机制解释能否被实验区分、最强近邻和同期工作是否有冲突。尤其关注跨表切换控制器、静默代理、调参预算、停止条件、滑窗、数据泄漏以及遗漏的更强结果。给出一个该拦下和一个该放行的对照，写清什么证据会改变你的判断。

首行单独写 VERDICT=PASS、VERDICT=FAIL 或 VERDICT=UNVERIFIED。下一行写目标、范围和版本摘要。随后写出五项结论、证据位置和最小失败样本。明确区分实质反证与缺材料，不能核实的填 UNVERIFIED。审计任务完成和旧签字缺失都不能代替科学判断。"""

    return {
        "project": str(proj),
        "scope": scope,
        "revision_bound": bool(header),
        "bounty_brief": (header + "\n" if header else "") + brief,
    }
