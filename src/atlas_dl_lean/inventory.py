"""Portable baseline-card and result-inventory checks. No external scripts or project imports."""

from __future__ import annotations

from collections import Counter
import re

from . import evidence as ev
from .comparison_protocol import filled
from .documents import loads


def _file(root, name):
    p = ev.local(root, name)
    ev.require(p.stat().st_nlink == 1 and p.stat().st_size, "missing or ambiguous regular file")
    return p


def _hook_placement(project, row, lock):
    """Bind the declared F6 sites to locked modeling code. Runtime semantics still need review."""
    spec = row.get("hook_norm_audit") or {}
    path = _file(project, spec["file"])
    ev.require(
        path.name.startswith("modeling_")
        and path.suffix == ".py"
        and path.stat().st_size <= 16 * 1024**2
        and lock.get(spec["file"]) == ev.digest(path),
        "F6 requires the locked target modeling_*.py",
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    positions = {}
    for key in ("hook", "normalization", "residual"):
        loc = spec[key]
        n = loc["line"]
        ev.require(
            type(n) is int
            and 1 <= n <= len(lines)
            and filled(loc["quote"])
            and not lines[n - 1].lstrip().startswith("#")
            and lines[n - 1].strip() == loc["quote"].strip(),
            "F6 source line differs: " + key,
        )
        positions[key] = n
    h, n, r = (positions[k] for k in ("hook", "normalization", "residual"))
    placement = spec["placement"]
    ev.require(
        (placement == "before_norm" and h < n < r) or (placement == "after_norm" and n < h < r),
        "F6 hook / normalization / residual order differs from the declaration",
    )
    ev.require(
        filled(spec.get("rationale")), "document why this hook matches the original architecture"
    )


def controlled(project, plan, key, lock):
    """Require the locked implementations behind all locally rerun primary comparisons."""
    fidelity(project, required=True)
    doc = loads(_file(project, ".atlas-autopilot/BASELINE_FIDELITY.json").read_bytes())
    cards = {row.get("id", row["name"]): row for row in doc["baselines"]}
    for item in plan["neighbors"]:
        if not (item["main"] and item["panel"] == key and item["track"] == "controlled"):
            continue
        row = cards[item["fidelity_id"]]
        ev.require(
            row["fidelity_tier"] in ("exact_official", "math_equivalent_implicit")
            and row["hyperparam_budget_equal"]
            and row["optimizer_coord_exact"],
            "a proxy cannot substitute for a matched local control",
        )
        files = list(row["impl_files"])
        if row["fidelity_tier"] == "math_equivalent_implicit":
            files.append(row["cpu_equivalence_test"].split()[0])
        for name in files:
            ev.require(
                lock.get(name) == ev.digest(_file(project, name)),
                "unlocked control code or test: " + name,
            )
        if "cross_architecture" in row:
            ev.require(
                row["cross_architecture"] is item["cross_architecture"], "conflicting port records"
            )
        source, target = row.get("source_architecture"), row.get("target_architecture")
        if source or target:
            ev.require(
                filled(source)
                and filled(target)
                and (source != target) == item["cross_architecture"],
                "inconsistent architecture IDs",
            )
        if item["cross_architecture"]:
            ev.require(
                filled(source) and filled(target), "identify source and target for an F6 review"
            )
            _hook_placement(project, row, lock)


def fidelity(project, *, required):
    path = project / ".atlas-autopilot/BASELINE_FIDELITY.json"
    if not path.exists() and not path.is_symlink() and not required:
        return dict(status="pass", detail="no external rivals")
    doc = loads(_file(project, path).read_bytes())
    ev.require(doc.get("schema") in (None, "atlas.baseline-fidelity@1"), "unknown baseline schema")
    entries = doc["baselines"]
    ev.require(type(entries) is list and entries, "nonempty baselines required")
    names, keys, manual = set(), set(), []
    for row in entries:
        name = row["name"]
        key = row.get("id", name)
        ev.require(
            all(filled(x) for x in (name, key, row["paper_ref"], row["official_source"]))
            and name != "ExampleBaseline"
            and "github.com/org/repo" not in row["official_source"]
            and row["paper_ref"] != "Author et al., Venue Year (Algorithm 1)",
            "missing or placeholder baseline source",
        )

        def normal(x):
            return " ".join(x.casefold().split())

        ev.require(
            normal(name) not in names and normal(key) not in keys, "duplicate baseline name or id"
        )
        names.add(normal(name))
        keys.add(normal(key))
        tier = row["fidelity_tier"]
        ev.require(
            tier in ("exact_official", "math_equivalent_implicit", "proxy_approved"),
            f"{name}: unverified or unknown implementation",
        )
        exact, equal, agreed = (
            row["optimizer_coord_exact"],
            row["hyperparam_budget_equal"],
            row.get("user_approved", False),
        )
        ev.require(all(type(x) is bool for x in (exact, equal, agreed)), "expected boolean flags")
        files = row["impl_files"]
        ev.require(
            type(files) is list and files and len({_file(project, f) for f in files}) == len(files),
            f"{name}: missing or duplicate implementation files",
        )
        deviations = row["deviations"]
        ev.require(
            type(deviations) is list and all(filled(x) for x in deviations),
            "describe all implementation changes",
        )
        if tier == "exact_official":
            ev.require(exact and not deviations, f"{name}: inconsistent exact implementation")
        elif tier == "math_equivalent_implicit":
            ev.require(
                exact and filled(row.get("cpu_equivalence_test")),
                f"{name}: missing numerical equivalence test",
            )
            _file(project, row["cpu_equivalence_test"].split()[0])
        else:
            ev.require(
                deviations
                and normal(row.get("paper_label", name)).endswith("-proxy")
                and filled(row.get("paper_disclosure")),
                f"{name}: undisclosed proxy",
            )
        if not equal or tier == "proxy_approved":
            ev.require(
                agreed and filled(row.get("user_approval_ref")),
                f"{name}: missing independent decision",
            )
        if not equal or tier != "exact_official":
            manual.append(name)
    return dict(
        status="warn" if manual else "pass",
        manual_review=manual,
        detail="verify approval/equivalence separately: " + ", ".join(manual)
        if manual
        else "baseline declarations and implementation paths checked",
        scope="declarations_and_paths_only",
    )


_SKIP = {
    "manifest",
    "config",
    "spec",
    "dataset_info",
    "tokenizer",
    "tokenizer_config",
    "generation_config",
    "adapter_config",
    "table_provenance",
    "results_board",
    "harness_lock",
    "eval_lock",
    "skeptic_audit",
    "baseline_fidelity",
    "omission_manifest",
}
_METRICS = {
    "acc",
    "accuracy",
    "op",
    "bwt",
    "gsm8k",
    "mmlu",
    "chair",
    "pope",
    "mme",
    "far",
    "f1",
    "miou",
    "score",
    "em",
    "exact_match",
    "metrics",
    "summary",
    "per_task",
    "map",
    "r1",
    "recall",
    "precision",
}


_INCOMPLETE = {
    "failed",
    "error",
    "running",
    "pending",
    "pending_or_incomplete",
    "budget_or_interrupted",
    "aborted",
    "cancelled",
    "interrupted",
    "queued",
}
_TERMINAL = {"complete", "completed", "done", "success", "succeeded", "finished"}
_RESULT = re.compile(
    r"(?:^|[_.-])(?:run|arm|summary|report|metrics|eval|test|results?)(?:[_.-]|$)", re.I
)
_MAX_JSON = 32 * 1024**2
_MAX_LINE = 4 * 1024**2
_MAX_LOG = 128 * 1024**2


def _completed(data, likely, *, stream=False):
    if not isinstance(data, dict):
        return False
    status = str(data.get("status", "")).casefold()
    if status in _INCOMPLETE:
        return False
    declared = status in _TERMINAL
    # Single examples and in-progress steps are not separate runs. A completion
    # record can instead contain final metrics, even inside a training log.
    if not declared and (
        {
            "qid",
            "query_id",
            "prediction",
            "predictions",
            "sample_id",
            "example_id",
            "step",
            "global_step",
        }
        & data.keys()
    ):
        return False
    for k, v in data.items():
        label = k.casefold()
        if type(v) in (int, float, dict, list) and not label.startswith("num_"):
            if {label, *re.split("[^a-z0-9]+", label)} & _METRICS and (
                declared or likely or label == "metrics" or (label == "score" and not stream)
            ):
                return True
    return False


def _measured(p):
    if p.stem.lower() in _SKIP:
        return False
    likely = bool(_RESULT.search(p.stem))
    if p.suffix == ".jsonl":
        ev.require(p.stat().st_size <= _MAX_LOG, "oversize log")
        with p.open("rb") as f:
            while line := f.readline(_MAX_LINE + 1):
                ev.require(len(line) <= _MAX_LINE, "oversize log row")
                if not line.strip():
                    continue
                # Only aggregate metrics or explicitly completed records are
                # relevant outside named result logs (e.g. predictions).
                if not likely and not any(x in line for x in (b'"status"', b'"metrics"', b"\\u")):
                    continue
                if _completed(loads(line), likely, stream=True):
                    return True
        return False
    ev.require(p.stat().st_size <= _MAX_JSON, "oversize result")
    data = loads(p.read_bytes())
    if isinstance(data, list):
        return any(_completed(row, likely, stream=True) for row in data)
    return _completed(data, likely)


def board_source(project, row, digest=ev.digest):
    """Classify each link once for both coverage and the historical repair plan."""
    try:
        source = row.get("metric_source")
        if not source:
            return None, "missing_metric_source"
        path, _, key = source.partition("#")
        if not path or not key.strip():
            return None, "invalid_metric_source"
        p = _file(project, path)
        if not row.get("artifact_sha256"):
            return None, "missing_sha256"
        if row["artifact_sha256"] != digest(p):
            return None, "sha256_mismatch"
        return p, None
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RecursionError, RuntimeError):
        return None, "unavailable_or_indirect_source"


def inventory(project):
    """Check result-file coverage, even when some historical board entries are broken."""
    from .discovery import walk

    base = project / ".atlas-autopilot"
    failures, board, omitted, hashes = [], set(), set(), {}
    reasons = Counter()
    stale = missing_hash = 0

    def digest(p):
        if p not in hashes:
            hashes[p] = ev.digest(p)
        return hashes[p]

    try:
        results = loads(_file(project, base / "RESULTS_BOARD.json").read_bytes())
        entries = results.get("arms") or results.get("entries")
        ev.require(isinstance(entries, (list, dict)) and entries, "no board entries")
    except (OSError, ValueError, AttributeError, RecursionError):
        entries = []
        failures.append("missing, malformed or empty RESULTS_BOARD.json")
    for row in entries.values() if isinstance(entries, dict) else entries:
        path, issue = board_source(project, row, digest)
        if issue:
            reasons[issue] += 1
        else:
            board.add(path)
    broken = sum(reasons.values())
    if broken:
        failures.append(f"{broken} board rows lack a current metric_source and SHA256")

    exclusions = base / "OMISSION_MANIFEST.json"
    if exclusions.exists() or exclusions.is_symlink():
        try:
            doc = loads(_file(project, exclusions).read_bytes())
            entries = doc["omissions"] if isinstance(doc, dict) else doc
            ev.require(type(entries) is list, "list the omitted results")
        except (OSError, KeyError, ValueError, TypeError, RecursionError):
            entries = []
            failures.append("invalid OMISSION_MANIFEST.json")
        for row in entries:
            try:
                p = _file(project, row.get("path") or row.get("file"))
                if not row.get("sha256"):
                    missing_hash += 1
                ev.require(
                    p not in board
                    and p not in omitted
                    and filled(row.get("reason"))
                    and digest(p) == row.get("sha256"),
                    "unexplained, duplicate or stale omission",
                )
                omitted.add(p)
            except (OSError, ValueError, AttributeError, TypeError, RecursionError):
                stale += 1
    if stale:
        failures.append(f"{stale} unexplained, duplicate or stale omissions")

    skipped, unaccounted, scanned, examined = Counter(), [], 0, 0
    for folder in sorted(project.iterdir()):
        if not (
            folder.name in {"experiments", "results", "outputs", "logs"}
            or folder.name.startswith("phase_")
        ):
            continue
        if folder.is_symlink():
            skipped["linked_directory"] += 1
            continue
        if not folder.is_dir():
            continue
        for p in walk(folder, suffixes=(".json", ".jsonl"), skipped=skipped):
            examined += 1
            if p in board or p in omitted:
                scanned += 1
                continue
            try:
                if not _measured(p):
                    continue
            except (OSError, ValueError, RecursionError):
                skipped["unreadable_or_large"] += 1
                continue
            scanned += 1
            unaccounted.append(str(p.relative_to(project)))
    if unaccounted:
        failures.append(f"{len(unaccounted)} unaccounted results: {unaccounted[:5]}")
    if set(skipped) - {"restricted", "dependency_directories"}:
        failures.append(f"cannot establish inventory coverage: {dict(skipped)}")
    result = ev.outcome(
        failures,
        skipped=dict(skipped),
        examined=examined,
        scanned=scanned,
        board_files=len(board),
        broken_board_rows=broken,
        board_issues=dict(reasons),
        omissions=len(omitted),
        invalid_omissions=stale,
        omissions_needing_hash=missing_hash,
        unaccounted_count=len(unaccounted),
        sample_unaccounted=unaccounted[:5],
    )
    if not failures:
        result.update(
            status="warn" if skipped else "pass",
            detail=f"{scanned} recognized result files accounted for; {sum(skipped.values())} skipped",
        )
    return result
