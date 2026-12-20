"""Read-only triage of old and new projects under the same evidence requirements.

By default only counts and check names leave each project. An opt-in plan adds
the board digest and one-based positions of broken links. Missing records are never
reconstructed, and no independent review, source excerpt or access is invented.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import evidence as ev


_FILES = {
    "BENCHMARK_ANCHOR": "benchmark_anchor",
    "DL_LEAN_CERTIFICATES": "recomputed_checks",
    "EVAL_LOCK": "eval_lock",
    "HARNESS_LOCK": "harness_lock",
    "CALIBRATION_SOURCE": "harness_lock",
    "RESULTS_BOARD": "results_board",
    "SEALED_TEST_VAULT": "sealed_test",
}


def discover(workspace):
    """Only inspect direct, locally registered project directories."""
    root = Path(workspace).resolve()
    ev.require(root.is_dir(), "provide a directory of Atlas projects")
    return [
        folder
        for folder in sorted(root.iterdir())
        if not folder.name.startswith(".")
        and not ev.PRIVATE.search(folder.name + "/")
        and not folder.is_symlink()
        and folder.is_dir()
        and all(
            not (folder / k).is_symlink() and (folder / k).is_file()
            for k in ("AGENTS.md", "EXPERIMENT_INDEX.json")
        )
    ]


def _inspect(project, full):
    root = Path(project).absolute()
    ev.require(
        not ev.PRIVATE.search(root.name + "/") and not root.is_symlink() and root.is_dir(),
        "use a local, direct project root",
    )
    base = root / ".atlas-autopilot"
    ev.require(not base.is_symlink(), "linked metadata")
    missing = [
        key
        for key in _FILES
        if not (base / (key + ".json")).is_file() or (base / (key + ".json")).is_symlink()
    ]
    if not full and len(missing) == len(_FILES):
        return dict(
            state="no_records", missing=missing, blockers=sorted(set(_FILES.values())), checks={}
        )

    # Reuse the release implementation. In quick mode only the recorded evidence
    # is checked. A deliberately skipped scan is never labelled successful.
    result = ev.verdict(
        root, "submission" if full else "scale", preflight=True, skip_static_scan=not full
    )
    checks = result["checks"]
    # An inventory describes missing final evidence, even for an unopened panel.
    if not full and checks["obligations"].get("deferred"):
        from . import obligations

        checks["obligations"] = ev.checked(obligations.inspect)(root)
    checks.pop("review_boundary")
    if not full:
        checks.pop("static_scan")
        checks["results_board"] = ev.board(root, task_type=result["task_type"])
    reasons = {k for k, r in checks.items() if r["status"] == "fail"} | {_FILES[k] for k in missing}
    data = dict(
        state="incomplete" if reasons else "needs_review",
        missing=missing,
        checks={k: r["status"] for k, r in checks.items()},
        blockers=sorted(reasons),
        protocol=checks["benchmark_anchor"].get("protocol_evidence"),
        obligations_missing=checks["obligations"].get("missing"),
        evidence={
            "locked": checks["eval_lock"].get("locked_count"),
            "certificates": checks["recomputed_checks"].get("count"),
            "replayed": len(checks["recomputed_checks"].get("independently_recomputed", {})),
            "board_rows": checks["results_board"].get("total_arms"),
            "raw_scores_verified": checks["results_board"].get("raw_scores_verified"),
        },
    )
    if full:
        data["inventory"] = {
            k: v
            for k, v in checks["disk_inventory"].items()
            if k
            in (
                "examined",
                "scanned",
                "unaccounted_count",
                "broken_board_rows",
                "board_issues",
                "skipped",
                "invalid_omissions",
                "omissions_needing_hash",
                "board_files",
            )
        }
        data["source_files"] = checks["static_scan"].get("files_scanned")
    return data


_REMEDY = {
    "project_evidence": "Resolve local access and metadata errors before making a claim.",
    "benchmark_anchor": "Freeze a structured comparison. Preserve old work with benchmark --upgrade-template when an earlier plan exists.",
    "benchmark_provenance": "Bind each main row to the original table, checkpoint and full protocol.",
    "recomputed_checks": "Run obligations and certify each required measurement from original inputs.",
    "eval_lock": "Lock the evaluation inputs, code, development panel and verification specs.",
    "sealed_test": "Disclose prior access. If the holdout is spent, use an independent split. Do not reset counters.",
    "harness_lock": "Rerun the anchor on the complete official panel, then bind the original source and calibration certificate.",
    "obligations": "Complete the per-panel checks reported by obligations --project.",
    "baseline_fidelity": "Link official implementations, budgets, and any cross-architecture hook sites.",
    "results_board": "Recover original score sources or mark evidence unavailable. Never reconstruct observations from a summary.",
    "disk_inventory": "Compare detected files against the board and disclose omissions with reasons and hashes.",
    "paper_claims": "Bind comparative statements and displayed cells with claims --bind, then replay.",
    "static_scan": "Review findings and inaccessible code before independent review.",
}


def _repair_plan(project, row):
    """No file contents, arm names, raw paths or scores are exported."""
    from collections import defaultdict
    from .documents import loads
    from .inventory import board_source

    out = dict(
        steps=[
            dict(
                check=key,
                action=_REMEDY.get(key, "Inspect the failed check and its underlying evidence."),
            )
            for key in row["blockers"]
        ],
        review="A new independent review must cover the corrected revision.",
    )
    if "RESULTS_BOARD" in row["missing"]:
        return out
    path = ev.local(project, ".atlas-autopilot/RESULTS_BOARD.json")
    before = ev.digest(path)
    doc = loads(path.read_bytes())
    rows = doc.get("arms") or doc.get("entries")
    ev.require(isinstance(rows, (list, dict)) and rows, "no board rows")
    numbered = defaultdict(list)
    missing_ci = []
    for pos, entry in enumerate(rows.values() if isinstance(rows, dict) else rows, 1):
        if (
            isinstance(entry, dict)
            and entry.get("role") == "candidate"
            and type(entry.get("n_samples")) is int
            and entry["n_samples"] >= 30
            and (entry.get("ci95_low") is None or entry.get("ci95_high") is None)
        ):
            missing_ci.append(pos)
        _, issue = board_source(project, entry)
        if issue is None:
            try:
                ev.metric(project, entry)
            except (
                OSError,
                KeyError,
                ValueError,
                TypeError,
                AttributeError,
                IndexError,
                ArithmeticError,
                RuntimeError,
            ):
                issue = "unverifiable_raw_metric"
        if issue:
            numbered[issue].append(pos)
    ev.require(ev.digest(path) == before, "board changed while preparing repair plan")
    out["board"] = dict(
        sha256=before,
        count=len(rows),
        issue_count=sum(map(len, numbered.values())),
        rows_one_based=dict(numbered),
    )
    if missing_ci:
        out["board"]["missing_candidate_ci"] = missing_ci
        out["steps"].append(
            dict(
                check="candidate_intervals",
                action="Run board-ci on the locked item-level observations. Report missing intervals as unavailable until those inputs exist.",
            )
        )
    return out


def audit(projects, *, full=False, repair_plan=False):
    ev.require(projects, "no local Atlas projects found")
    entries = []
    for path in projects:
        try:
            row = _inspect(path, full)
            if repair_plan:
                try:
                    row["repair_plan"] = _repair_plan(Path(path).absolute(), row)
                except (
                    OSError,
                    KeyError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    IndexError,
                    ArithmeticError,
                    RuntimeError,
                ):
                    row["repair_plan"] = dict(
                        error="unreadable or changing evidence, rerun after recovery"
                    )
                    row["blockers"] = sorted(set(row["blockers"]) | {"project_evidence"})
                    row["state"] = "incomplete"
        except (
            ValueError,
            KeyError,
            OSError,
            TypeError,
            AttributeError,
            IndexError,
            RuntimeError,
            ArithmeticError,
        ):
            row = dict(state="unreadable", blockers=["project_evidence"], checks={})
        entries.append(dict(project=Path(path).absolute().name, verified=False, **row))
    states = Counter(r["state"] for r in entries)
    blocked = Counter(k for r in entries for k in r["blockers"])
    return dict(
        schema="atlas.history-audit@1",
        preflight=True,
        verified=False,
        resource_grant=False,
        status="fail" if blocked else "warn",
        scope="submission_preflight" if full else "recorded_evidence",
        excluded=["independent_review"]
        + ([] if full else ["source_scan", "baseline_fidelity", "disk_inventory", "paper_claims"]),
        count=len(entries),
        states=dict(states),
        blocked_by=dict(sorted(blocked.items())),
        projects=entries,
    )
