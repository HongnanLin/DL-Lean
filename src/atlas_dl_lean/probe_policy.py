"""One interpretation of an exploratory comparison for the board, CLI and chat.

This evidence can support more investigation. It cannot attest scientific
significance, approve training, or replace the complete release verifier.
"""

from collections import defaultdict
import hashlib
import json
from .documents import loads
import os
from pathlib import Path
import stat

from . import evidence, review_policy

SCORE_TOLERANCE = 1e-4


def key(track, row):
    return (
        track,
        str(row.get("metric_name") or "").strip().casefold(),
        row.get("eval_panel_id") or "",
        row.get("direction") or "higher",
        row.get("backbone_id") or track,
    )


def signature(row):
    return str(row.get("protocol_fingerprint") or "").strip()


def anchor(items):
    """Prefer an actual baseline inside the specified panel, never a different track."""
    for role in ("native", "control", "rival", "candidate"):
        for row in items:
            if row.get("role") == role and signature(row):
                return row
    return items[0] if items else {}


def _rank(items, direction):
    sign = -1 if direction == "higher" else 1
    return sorted(items, key=lambda row: (sign * row["score"], row["arm_id"]))


def _candidate(track, row, panel):
    _, metric, panel_id, direction, backbone = key(track, row)
    score = row["score"]
    fp = signature(row)
    expected = signature(anchor(panel))
    matched = fp == expected
    peers = [
        p for p in panel if p.get("role") in ("native", "rival", "control") and signature(p) == fp
    ]
    same = [p for p in panel if p["arm_id"] == row["arm_id"]]
    blockers = []
    if not matched:
        blockers.append(
            f"协议指纹不匹配（{fp or '缺失'} != {expected or '缺失'}），禁止跨协议直接比较"
        )
    if len(same) != 1:
        blockers.append("同一评测面板的候选记录不唯一")
    if not peers:
        blockers.append("该评测面板缺少可比的原生基线或对照臂")
    if not metric or direction not in ("higher", "lower"):
        blockers.append("该候选缺少明确的指标或优化方向")
    ranked = _rank(peers, direction)
    native = next((v for v in ranked if v.get("role") == "native"), None)
    rival = next((v for v in ranked if v.get("role") in ("rival", "control")), None)

    def beats(v):
        return (
            None
            if v is None
            else score > v["score"]
            if direction == "higher"
            else score < v["score"]
        )

    if beats(native) is False:
        blockers.append(f"未超越原生基线 {native['arm_id']} ({native['score']})")
    if beats(rival) is False:
        blockers.append(
            f"未超越同考场跨波次简单对照臂 {rival['arm_id']} ({rival['score']}, wave={rival.get('wave') or '?'})"
        )
    lo, hi = row.get("ci95_low"), row.get("ci95_high")
    ci_ok = None
    present = lo is not None and hi is not None
    if row.get("ci_type") == "self":
        ci_ok = False
        blockers.append("单臂 CI 不能验证配对差值")
    elif lo is not None or hi is not None:
        if (
            not evidence.typed(lo)
            or not evidence.typed(hi)
            or lo > hi
            or row.get("ci_type") not in (None, "", "paired", "paired_clustered")
        ):
            ci_ok = False
            blockers.append("配对区间缺失一端、格式错误或上下界倒置")
        else:
            ci_ok = lo > 0 if direction == "higher" else hi < 0
            if not ci_ok:
                blockers.append(f"95% CI [{lo}, {hi}] 未在改善方向上排除零")
    delta, expected_direction = row.get("mechanism_delta"), row.get("mechanism_expected")
    mech = None
    if delta is not None and expected_direction in ("higher", "lower"):
        mech = evidence.typed(delta) and (
            delta > 0 if expected_direction == "higher" else delta < 0
        )
        if not mech:
            blockers.append(
                f"机理指标 {row.get('mechanism_metric') or 'mechanism'} 方向相反或数值无效"
            )
    n = row.get("n_samples")
    return dict(
        arm_id=row["arm_id"],
        idea_id=row.get("idea_id"),
        wave=row.get("wave"),
        score=score,
        metric_name=row.get("metric_name") or "",
        direction=direction,
        eval_panel_id=panel_id,
        backbone_id=backbone,
        protocol_fingerprint=fp,
        protocol_matched=matched,
        comparison_present=bool(peers),
        beats_native=beats(native),
        beats_all_rivals=beats(rival),
        ci_excludes_zero=ci_ok,
        ci_present=present,
        ci_missing_real_eval=bool(not present and peers and evidence.typed(n) and n >= 30),
        metric_verified=row.get("metric_verified"),
        mechanism_aligned=mech,
        eligible_for_promising=not blockers,
        blockers=blockers,
    )


def summary(doc):
    tracks = {}
    if not isinstance(doc, dict) or not isinstance(doc.get("arms"), list):
        return tracks
    groups = defaultdict(list)
    for row in doc["arms"]:
        if isinstance(row, dict) and row.get("arm_id") and evidence.typed(row.get("score")):
            groups[row.get("track") or "default"].append(row)
    for track, items in groups.items():
        panels = defaultdict(list)
        for row in items:
            panels[key(track, row)].append(row)
        primary = anchor(items)
        primary_key = key(track, primary)
        direction = primary_key[3]
        fp = signature(primary)
        ranked = _rank(items, direction)
        comparable = [r for r in ranked if key(track, r) == primary_key and signature(r) == fp]
        candidates = {}
        results = []
        for row in ranked:
            if row.get("role") != "candidate":
                continue
            result = _candidate(track, row, panels[key(track, row)])
            candidates.setdefault(row.get("idea_id") or row["arm_id"], result)
            results.append(result)
        tracks[track] = dict(
            track=track,
            metric_name=primary.get("metric_name") or "",
            direction=direction,
            canonical_protocol_fingerprint=fp,
            global_best=comparable[0] if comparable else None,
            best_native=next((r for r in comparable if r.get("role") == "native"), None),
            best_simple_rival=next(
                (r for r in comparable if r.get("role") in ("rival", "control")), None
            ),
            ranked_arms=ranked,
            candidates=candidates,
            candidate_results=results,
        )
    return tracks


def select(tracks, idea_id, metric_name, method_score, baseline_score, *, selectors=None):
    """Find a single candidate + observed baseline for this particular claim."""
    if not tracks:
        return None, ["RESULTS_BOARD 为空，须先登记同面板的候选和对照"]
    selectors = selectors or {}
    if not isinstance(selectors, dict):
        return None, ["候选比较引用格式无效"]
    choices = []
    for track, group in tracks.items():
        for row in group["candidate_results"]:
            if idea_id != (row.get("idea_id") or row["arm_id"]):
                continue
            if metric_name and str(row["metric_name"]).casefold() != metric_name.strip().casefold():
                continue
            candidate = dict(row, track=track)
            if any(
                selectors.get(field) is not None and selectors[field] != candidate.get(field)
                for field in (
                    "track",
                    "arm_id",
                    "eval_panel_id",
                    "backbone_id",
                    "direction",
                    "protocol_fingerprint",
                )
            ):
                continue
            choices.append((candidate, group))
    if not choices:
        return None, [f"RESULTS_BOARD 未命中候选 {idea_id} 和同面板指标，须先用 board-record 登记"]
    choices = [
        (r, g)
        for r, g in choices
        if evidence.typed(method_score) and abs(r["score"] - method_score) <= SCORE_TOLERANCE
    ]
    if not choices:
        return None, ["候选得分与 RESULTS_BOARD 上的记录不一致"]
    if len(choices) != 1:
        return None, [
            "多条同分候选，请指定 --track、--eval-panel-id、--backbone-id 或 --board-arm-id"
        ]
    candidate, group = choices[0]
    track = candidate["track"]
    controls = [
        v
        for v in group["ranked_arms"]
        if v.get("role") in ("native", "control", "rival")
        and key(track, v) == key(track, candidate)
        and signature(v) == signature(candidate)
        and (not selectors.get("baseline_arm_id") or selectors["baseline_arm_id"] == v["arm_id"])
        and evidence.typed(baseline_score)
        and abs(v["score"] - baseline_score) <= SCORE_TOLERANCE
    ]
    blockers = list(candidate["blockers"])
    if not controls:
        blockers.append("配对基线得分与同协议、同面板的对照记录不一致")
    elif len(controls) > 1:
        blockers.append("同面板存在同分对照，请指定 --baseline-arm-id")
    else:
        candidate["baseline_arm_id"] = controls[0]["arm_id"]
    return candidate, blockers


def binding(row):
    return {
        field: row[field]
        for field in (
            "track",
            "arm_id",
            "baseline_arm_id",
            "eval_panel_id",
            "backbone_id",
            "direction",
            "protocol_fingerprint",
        )
    }


def check_prior_veto(project, doc, target):
    """No new review for an unopposed probe. Replay the original for contested ones."""
    if not doc:
        return []
    resolved = {}
    try:
        _, error = review_policy.decision(
            doc, target, "probe_only", False, True, resolutions=resolved
        )
        if error:
            return ["独立红队审计未通过，请核对该目标的最新否决和后续复审"]
        for scope, (record, vetoes) in resolved.items():
            result = evidence.veto_clearance(project, doc, target, scope, record, vetoes)
            if result["status"] != "pass":
                return ["独立红队审计未通过，修复后需另开复审并绑定当前文件"]
    except (OSError, TypeError, AttributeError, ValueError, KeyError, RecursionError):
        return ["独立红队登记损坏，无法核验"]
    return []


def file_path(root, name):
    path = evidence.local(root, name)
    meta = path.stat()
    evidence.require(
        meta.st_nlink == 1 and meta.st_size > 0 and stat.S_ISREG(meta.st_mode),
        "nonempty, direct evidence file required",
    )
    return path


def file_digests(root, names):
    base = Path(root).resolve()
    evidence.require(isinstance(names, list) and names, "no probe evidence files")
    values = {}
    for name in names:
        path = file_path(base, name)
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
            start = os.fstat(source.fileno())
            evidence.require(
                stat.S_ISREG(start.st_mode)
                and start.st_nlink == 1
                and start.st_size > 0
                and path.stat() == start
                and path.resolve() == path,
                "indirect evidence",
            )
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            end = os.fstat(source.fileno())
            evidence.require(
                path.stat() == end
                and (start.st_size, start.st_mtime_ns, start.st_ctime_ns)
                == (end.st_size, end.st_mtime_ns, end.st_ctime_ns),
                "evidence changed during check",
            )
        values[path.relative_to(base).as_posix()] = digest
    return values


VERSION = 3


def strict(probe):
    """An incomplete strict registration never turns into an older discussion note."""
    if not isinstance(probe, dict) or "gate_audit" not in probe:
        return False
    gate = probe["gate_audit"]
    return (
        not isinstance(gate, dict)
        or gate.get("enforced") is not False
        or any(
            k in gate
            for k in ("version", "comparison", "paired_files_sha256", "evidence_sha256", "context")
        )
    )


def _digest(data):
    return hashlib.sha256(
        json.dumps(
            data, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _rows(tracks, candidate):
    track = candidate["track"]
    pair = {candidate["arm_id"], candidate["baseline_arm_id"]}
    rows = [
        r
        for r in tracks[track]["ranked_arms"]
        if r["arm_id"] in pair
        and key(track, r) == key(track, candidate)
        and signature(r) == signature(candidate)
    ]
    evidence.require(len(rows) == len(pair) == 2, "ambiguous primary comparison")
    return rows


def _panel_records(tracks, candidate, count):
    """Only bind this pair. Do not invalidate it for prose edits or unrelated future arms."""
    rows = _rows(tracks, candidate)
    evidence.require(type(count) is int and count >= 20, "missing paired sample count")
    fp = signature(candidate)
    evidence.require(fp, "missing protocol fingerprint")
    specs = []
    records = {}
    for r in rows:
        n = r.get("n_samples")
        evidence.require(
            n is None or (type(n) is int and n >= count), "insufficient samples for reported pairs"
        )
        spec = r.get("protocol_spec")
        if spec is not None:
            evidence.require(
                isinstance(spec, dict)
                and spec.get("metric") == key(candidate["track"], r)[1]
                and spec.get("direction") == candidate["direction"],
                "contradictory protocol",
            )
        specs.append(spec)
        if r.get("metric_source") or r.get("artifact_sha256") or r.get("metric_verified"):
            evidence.require(
                r.get("metric_verified") is True
                and r.get("metric_source")
                and r.get("artifact_sha256"),
                "incomplete raw score evidence",
            )
        records[r["arm_id"]] = _digest(
            {
                k: r.get(k)
                for k in (
                    "arm_id",
                    "role",
                    "idea_id",
                    "score",
                    "direction",
                    "metric_name",
                    "metric_source",
                    "metric_verified",
                    "n_samples",
                    "protocol_spec",
                    "claim_scope",
                    "ci_type",
                    "ci95_low",
                    "ci95_high",
                    "mechanism_metric",
                    "mechanism_delta",
                    "mechanism_expected",
                    "eval_panel_id",
                    "backbone_id",
                    "seed",
                    "wave",
                )
            }
        )
    evidence.require(specs[0] == specs[1], "conflicting protocol descriptions")
    return records, specs[0]


def _read_lock(root, name, schema, *, optional=False):
    path = Path(root) / ".atlas-autopilot" / name
    if optional and not path.exists() and not path.is_symlink():
        return None
    file = file_path(root, str(path))
    evidence.require(file.stat().st_size <= 512 * 1024, "oversize lock metadata")
    doc = loads(file.read_bytes())
    evidence.require(isinstance(doc, dict) and doc.get("schema") == schema, "invalid lock metadata")
    return doc


def context(root, tracks, candidate, count):
    """Bind the evaluator selected at registration, its protocol and any existing harness."""
    root = Path(root).resolve()
    records, spec = _panel_records(tracks, candidate, count)
    lock = _read_lock(root, "EVAL_LOCK.json", "atlas.autopilot-evallock@1")
    files = lock.get("files")
    evidence.require(
        isinstance(files, dict)
        and files
        and all(isinstance(k, str) and isinstance(v, str) for k, v in files.items()),
        "invalid evaluation lock",
    )
    expected = hashlib.sha256(
        json.dumps(sorted(files.items()), ensure_ascii=True).encode()
    ).hexdigest()[:12]
    if spec is not None:
        evidence.require(
            spec.get("eval_lock") == expected, "board protocol uses a different evaluation lock"
        )
    harness = _read_lock(root, "HARNESS_LOCK.json", "atlas.autopilot-harness@1", optional=True)
    if harness is not None:
        evidence.require(harness.get("status") == "passed", "invalid harness")
    return dict(
        records=records,
        paired_count=count,
        evaluation=_digest(files),
        harness=_digest({k: v for k, v in harness.items() if k != "updated_at"})
        if harness
        else None,
    )


def pair_digests(root, tracks, candidate):
    """Re-read a declared metric at its actual key. Unverified entries stay declared."""
    rows = _rows(tracks, candidate)
    found = {}
    for r in rows:
        files = file_digests(root, r.get("evidence_paths"))
        if r.get("metric_verified") is True:
            name = str(r.get("metric_source") or "").split("#", 1)[0]
            raw = file_digests(root, [name])
            evidence.require(
                list(raw.values()) == [r.get("artifact_sha256")], "changed source metric"
            )
            evidence.metric(root, r)
            files.update(raw)
        found[r["arm_id"]] = files
    return found


def recorded_pair(tracks, idea_id, probe):
    """Cheap structural check. Refreshes must not hash the experiment logs."""
    gate = probe.get("gate_audit")
    if not strict(probe):
        return None, []
    if not isinstance(gate, dict) or gate.get("enforced") is not True:
        return None, ["原始严格登记标记不完整，请重新核对"]
    if type(gate.get("version")) is not int or gate["version"] != VERSION:
        return None, ["旧版登记未记录评测条件，请重新登记配对证据"]
    if gate.get("passed") is not True or gate.get("missing") != []:
        return None, ["原始探针核验未通过，请重新登记"]
    selectors = gate.get("comparison")
    if not isinstance(selectors, dict) or not selectors:
        return None, ["原始探针缺少配对记录"]
    candidate, errors = select(
        tracks,
        idea_id,
        probe.get("metric_name") or "",
        probe.get("method_score"),
        probe.get("baseline_score"),
        selectors=selectors,
    )
    if errors:
        return candidate, errors
    if (
        binding(candidate) != selectors
        or not gate.get("evidence_sha256")
        or not gate.get("paired_files_sha256")
        or not isinstance(gate.get("context"), dict)
    ):
        return candidate, ["探针登记与原始证据不一致，请重新登记"]
    info = gate["context"]
    try:
        n = probe.get("n_samples")
        records, _ = _panel_records(tracks, candidate, n)
        delta = probe["method_score"] - probe["baseline_score"]
        if (
            records != info.get("records")
            or n != info.get("paired_count")
            or not evidence.typed(probe.get("delta"))
            or abs(probe["delta"] - delta) > SCORE_TOLERANCE
            or not isinstance(probe.get("rival_check"), str)
            or not probe["rival_check"].strip()
        ):
            return candidate, ["已登记的样本量、差值、对照说明或计分记录已变化"]
    except (TypeError, ValueError, KeyError, ArithmeticError):
        return candidate, ["配对臂或评测协议与登记时不一致"]
    return candidate, []


def confirm_pair(root, tracks, idea_id, probe):
    """Only at the decision boundary, check both the registered pair and its files."""
    try:
        candidate, errors = recorded_pair(tracks, idea_id, probe)
        if not candidate or errors:
            return errors
        gate = probe["gate_audit"]
        inputs = file_digests(root, probe.get("evidence_paths"))
        sources = pair_digests(root, tracks, candidate)
        if gate["context"] != context(root, tracks, candidate, probe["n_samples"]):
            return ["原始评测锁、底座或配对依据已变动，请重新登记"]
        if gate.get("evidence_sha256") != inputs or gate.get("paired_files_sha256") != sources:
            return ["探针日志或对照原件已变动，请重新登记配对证据"]
        return []
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        ArithmeticError,
    ):
        return ["探针文件或计分板无法核实，请核对原件"]
