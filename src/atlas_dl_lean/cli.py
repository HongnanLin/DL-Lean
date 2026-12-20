#!/usr/bin/env python3
"""Command-line diagnostics, evidence management and deterministic DL-Lean verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_dl_lean import __version__

from atlas_dl_lean.checks_l1_l2 import (
    run_eq_check,
    run_eval_mutate,
    run_grad_check,
    run_metamorphic_check,
    run_traincheck,
)
from atlas_dl_lean.checks_l3_l4 import (
    run_split_audit,
    run_stats_check,
    sealed_test_access,
    sealed_test_register,
    sealed_test_status,
)
from atlas_dl_lean import evidence
from atlas_dl_lean.truth_check import build_bounty_brief, record_certificate, run_truth_check


def _parse_shapes(raw: str) -> list[list[int]]:
    # e.g. "4,16;4,16" -> [[4, 16], [4, 16]]
    out = []
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        out.append([int(x.strip()) for x in part.split(",") if x.strip()])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="atlas-dl-lean", description="Recompute ML results and check the evidence behind them."
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    demo = sub.add_parser(
        "demo", help="Compare two synthetic runs with equal accuracy and opposite answers"
    )
    demo.add_argument("--write-to", type=Path, help="Keep the four JSONL inputs in a new directory")

    for cmd, what in (
        ("single-exact", "exact-match predictions"),
        ("single-mean", "already scored per-item values"),
    ):
        single = sub.add_parser(
            cmd, help="Independently recompute our " + what + " without running a published rival"
        )
        for field in ("plan", "ours"):
            single.add_argument("--" + field, type=Path, required=True)
    sc = sub.add_parser(
        "paired-exact", help="Independently recompute two weighted exact-match results"
    )
    for arg in ("plan", "ours", "rival"):
        sc.add_argument("--" + arg, type=Path, required=True)
    pm = sub.add_parser("paired-mean", help="Recompute weighted higher-is-better per-example means")
    for arg in ("plan", "ours", "rival"):
        pm.add_argument("--" + arg, type=Path, required=True)
    rs = sub.add_parser("reserve", help="Randomly hold out new audit cases before development")
    rs.add_argument("--cases", type=Path, required=True)
    rs.add_argument("--out", type=Path, required=True)
    rs.add_argument("--count", type=int, required=True)
    for name, description in (
        ("temporal-mr", "Replay full and short/middle/long QVHighlights R@1 and mAP"),
        ("temporal-hl", "Replay QVHighlights saliency mAP and Hit1 at three thresholds"),
    ):
        temporal = sub.add_parser(name, help=description)
        temporal.add_argument("--plan", required=True, type=Path, help="Reference JSONL with qid")
        temporal.add_argument("--ours", required=True, type=Path, help="Prediction JSONL with qid")
    replay = sub.add_parser(
        "replay", help="Run a registered verifier without importing project code"
    )
    replay.add_argument("--name", choices=sorted(evidence.REGISTRY), required=True)
    replay.add_argument("--input", action="append", required=True, type=Path)

    certify = sub.add_parser(
        "certify", help="Replay, archive and register a passing check; no release authority"
    )
    certify.add_argument("--project", required=True, type=Path)
    certify.add_argument("--name", required=True, choices=sorted(evidence.REGISTRY))
    certify.add_argument("--input", action="append", required=True)
    certify.add_argument("--id", default="")
    pairs = sub.add_parser(
        "pairs", help="Generate one complete paired comparison family from frozen predictions"
    )
    controls = sub.add_parser(
        "controls", help="Recompute intervention diagnostics from alternative predictions"
    )
    ci = sub.add_parser(
        "board-ci", help="Compute single-arm or clustered paired board intervals in the frozen unit"
    )
    for command in (pairs, controls, ci):
        command.add_argument("--project", required=True, type=Path)
        command.add_argument("--panel-key", default="primary")
    for key in ("native", "off", "batch", "placebo"):
        controls.add_argument("--" + key, required=key != "placebo")

    calibration = sub.add_parser(
        "calibration-source", help="Bind the measured harness to its original published value"
    )
    calibration.add_argument("--project", required=True, type=Path)
    calibration.add_argument("--file", required=True)
    calibration.add_argument("--check-id", default="calibration")
    calibration.add_argument("--line", required=True, type=int)
    calibration.add_argument("--quote", required=True)
    calibration.add_argument("--precision", required=True, type=int)
    calibration.add_argument("--source-unit", required=True, choices=("points", "fraction"))
    # L1: eq-check
    eq = sub.add_parser(
        "eq-check",
        help="Trusted local code only: imports functions for forward/backward differential diagnostics",
    )
    eq.add_argument("--ref", required=True, help="Reference formula callable `<file.py:fn>`")
    eq.add_argument("--impl", required=True, help="Implementation callable `<file.py:fn>`")
    eq.add_argument(
        "--shapes", required=True, help="Semicolon-separated tensor shapes, e.g. '4,16;4,16'"
    )
    eq.add_argument("--trials", type=int, default=32)
    eq.add_argument("--atol", type=float, default=1e-5)
    eq.add_argument("--rtol", type=float, default=1e-4)
    eq.add_argument("--no-grad", action="store_true")
    eq.add_argument("--shape-case", action="append", default=[], help="Additional shape families")
    eq.add_argument("--fixed-reason", default="", help="Explain a fixed-width-only diagnostic")
    eq.add_argument("--backend", choices=("auto", "torch", "numpy"), default="auto")

    # L1: grad-check
    gc = sub.add_parser(
        "grad-check", help="Trusted local code only: imports functions for gradient diagnostics"
    )
    gc.add_argument("--fn", required=True, help="Callable `<file.py:fn>` taking 1 tensor")
    gc.add_argument("--shape", required=True, help="Comma-separated input shape, e.g. '2,8,16'")
    gc.add_argument(
        "--masked-indices", default="", help="Comma-separated masked indices along dim=1"
    )
    gc.add_argument("--allow-zero-grad", action="store_true")
    gc.add_argument("--nonnegative-output", action="store_true")
    gc.add_argument("--tol", type=float, default=1e-6)
    gc.add_argument("--backend", choices=("auto", "torch", "numpy"), default="auto")

    # L1: traincheck
    tc = sub.add_parser(
        "traincheck",
        help="L1 TRAINCHECK early-step (first 3-5 steps) silent training invariant check",
    )
    tc.add_argument("--input", required=True, help="JSON file with early-step telemetry")

    # L2: metamorphic
    mm = sub.add_parser("metamorphic", help="Check method-off, batch and placebo controls")
    mm.add_argument("--input", required=True, help="JSON file with metamorphic & placebo metrics")

    # L2: eval-mutate
    em = sub.add_parser(
        "eval-mutate", help="Static scan or trusted local --parser import for mutation tests"
    )
    em.add_argument("--parser", default="", help="Optional parser callable `<file.py:fn>`")
    em.add_argument("--mode", choices=("yesno", "mc", "alias_match"), default="yesno")
    em.add_argument(
        "--scan-dir", default="", help="Optional directory to static-scan .py/.sh scripts"
    )
    em.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional explicit list of .py/.sh files to AST/static-scan",
    )

    # L3: split-audit
    sa = sub.add_parser(
        "split-audit",
        help="L3 Zero-overlap split verifier (ID, text, SQL schema, optional image dHash)",
    )
    sa.add_argument("--split-a", required=True, help="Train or Dev JSON/JSONL")
    sa.add_argument("--split-b", required=True, help="Val or Test JSON/JSONL")
    sa.add_argument("--group-keys", default="", help="Comma-separated extra group keys")
    sa.add_argument("--no-sql", action="store_true")
    sa.add_argument("--dhash", action="store_true")

    # L3: sealed-test
    st = sub.add_parser("sealed-test", help="L3 Sealed holdout SHA-256 vault & access-count lock")
    st.add_argument("--project", required=True)
    st.add_argument("--action", choices=("register", "access", "status"), required=True)
    st.add_argument("--name", default="")
    st.add_argument("--path", default="")
    st.add_argument("--reason", default="")

    # L3: stats-check
    sc = sub.add_parser(
        "stats-check",
        help="L3 Paired Cluster Bootstrap 95%% CI + Holm-Bonferroni & BH-FDR",
        description="Compute a paired cluster 95% CI, Holm and BH adjustments. A completed calculation does not imply a significant improvement.",
    )
    sc.add_argument(
        "--input", required=True, help="JSON file with clustered paired comparison items"
    )
    sc.add_argument("--n-boot", type=int, default=4000)

    # Certificate recorder (AuditOwl Claim-Obligation-Certificate)
    sub.add_parser("registry", help="Supported checks, layers and input counts")
    cert = sub.add_parser(
        "cert-record",
        help="Replay and record a native check. Use registry for supported names and layers",
    )
    cert.add_argument("--project", required=True)
    cert.add_argument("--id", default="", help="Unique check instance, e.g. dataset/model/seed")
    cert.add_argument("--name", required=True)
    cert.add_argument("--layer", choices=("L1", "L2", "L3", "L4"), required=True)
    cert.add_argument("--status", choices=("pass", "fail"), required=True)
    cert.add_argument("--evidence", default="")
    cert.add_argument("--evidence-file", default="")
    cert.add_argument("--input", action="append", default=[])
    ri = sub.add_parser("review-id", help="Compute revision before dispatch, bind reviewed paths")
    ri.add_argument("--project", required=True)
    ri.add_argument("--input", action="append", required=True)
    ev = sub.add_parser(
        "field-eval", help="Blind paired workflow evaluation or historical calibration"
    )
    ev.add_argument(
        "action",
        choices=("prepare", "score", "history", "cases", "capture", "freeze", "blind", "assess"),
    )
    ev.add_argument("--source", type=Path, required=True)
    ev.add_argument("--out", type=Path)
    ev.add_argument("--grade", type=Path, action="append", default=[])
    ev.add_argument(
        "--pin", help="independent protocol fingerprint, or the legacy key fingerprint for score"
    )
    ev.add_argument("--timeline-pin", help="custodian SHA256 for the dated input ledger at freeze")
    ev.add_argument("--run-pin", help="custodian SHA256 for the full run ledger")
    ev.add_argument("--allocation-pin", help="separately recorded blind mapping SHA256")
    ev.add_argument(
        "--grade-pin",
        action="append",
        default=[],
        help="ballot SHA256 in the order of --grade files",
    )
    cl = sub.add_parser(
        "claims", help="Trace and verify paper comparisons against frozen baselines"
    )
    cl.add_argument("--project", type=Path, required=True)
    actions = cl.add_mutually_exclusive_group()
    actions.add_argument(
        "--template", action="store_true", help="Emit unfilled claim source from frozen plan"
    )
    actions.add_argument(
        "--bind", type=Path, help="Bind reviewed claim source to paper/CLAIMS.json"
    )
    bm = sub.add_parser("benchmark", help="Freeze plan or validate existing evidence")
    bm.add_argument("--project", required=True)
    inputs = bm.add_mutually_exclusive_group()
    inputs.add_argument(
        "--template", action="store_true", help="Print a blank structured comparison plan"
    )
    inputs.add_argument(
        "--upgrade-template",
        action="store_true",
        help="Preserve historical work list, fill missing evidence manually",
    )
    inputs.add_argument("--freeze", type=Path)
    bm.add_argument("--reason", default="")

    ob = sub.add_parser(
        "obligations", help="Inspect blocking panel obligations. Never grants release."
    )
    ob.add_argument("--project", type=Path, required=True)
    ob.add_argument(
        "--scope",
        choices=("scale", "submission"),
        default="submission",
        help="Pre-run checks for registered, unopened panels or full replay (default)",
    )
    ob.add_argument("--template", action="store_true")
    ob.add_argument("--method", choices=("evaluation", "inference", "trainable"), default="")
    ob.add_argument("--scorer", choices=("exact", "mean", *evidence.TEMPORAL), default="")
    ob.add_argument(
        "--parser", choices=("native", "yesno", "mc", "alias_match", "gsm8k"), default=""
    )

    from atlas_dl_lean import reference_panels

    gsm = sub.add_parser(
        "gsm8k-prepare", help="Prepare an indexed GSM8K test panel or parse raw #### answers"
    )
    gsm.add_argument("--kind", choices=("panel", "answers"), required=True)
    gsm.add_argument("--input", type=Path, required=True)
    gsm.add_argument(
        "--output", type=Path, required=True, help="New local JSONL file. Never overwrite."
    )
    arena_spec = sub.add_parser(
        "arena-spec", help="Starter probe or prompt-shift spec from the frozen plan"
    )
    arena_spec.add_argument("--project", type=Path, required=True)
    arena_spec.add_argument("--panel-key", default="primary")
    arena_spec.add_argument("--name", choices=("ceiling_probe", "template_shift"), required=True)
    panel_check = sub.add_parser(
        "reference-panel", help="Check a local JSONL against a pinned public split"
    )
    panel_check.add_argument("--name", choices=sorted(reference_panels.PANELS), required=True)
    panel_check.add_argument("--file", type=Path, required=True)
    history = sub.add_parser(
        "audit-history", help="Read-only evidence gaps across local projects. Never grants release."
    )
    location = history.add_mutually_exclusive_group(required=True)
    location.add_argument("--project", type=Path, action="append", help="Project root, repeatable")
    location.add_argument(
        "--workspace", type=Path, help="Direct subfolders with AGENTS.md and EXPERIMENT_INDEX.json"
    )
    history.add_argument(
        "--repair-plan",
        action="store_true",
        help="List remedies and one-based board rows by missing evidence, without exporting paths or writing files",
    )
    history.add_argument(
        "--full",
        action="store_true",
        help="Also check submission evidence including paper and inventory",
    )

    # L1-L4: truth-check
    tr = sub.add_parser("truth-check", help="Evaluate evidence for a specific scope and target")
    tr.add_argument("--project", required=True)
    tr.add_argument("--task-type", choices=("deterministic", "stochastic"), default="deterministic")
    tr.add_argument("--scope", choices=("submission", "scale", "probe_only"), default="submission")
    tr.add_argument("--target-id", default="")
    tr.add_argument(
        "--out-bundle",
        default="",
        help="New Markdown path, or - to print only JSON and write nothing",
    )
    tr.add_argument("--skip-static-scan", action="store_true")
    tr.add_argument(
        "--preflight",
        action="store_true",
        help="Read-only, excludes the current auditor, cannot grant release",
    )

    # Outsider bounty brief
    bb = sub.add_parser(
        "bounty-brief", help="Prepare an independent review brief for this evidence revision"
    )
    bb.add_argument("--project", required=True)
    bb.add_argument("--paper", default="")
    bb.add_argument("--scope", choices=("scale", "submission"), default="submission")
    bb.add_argument("--target-id", default="")
    bb.add_argument("--input", action="append", default=[])
    bb.add_argument("--task-type", choices=("deterministic", "stochastic"), default="deterministic")

    args = ap.parse_args(argv)
    if args.command == "demo":
        from atlas_dl_lean.demo import run

        res = run(args.write_to)
    elif args.command == "replay":
        res = evidence.recompute(args.name, args.input)
    elif args.command == "calibration-source":
        from atlas_dl_lean.truth_check import bind_calibration

        res = bind_calibration(
            args.project,
            file=args.file,
            line=args.line,
            quote=args.quote,
            precision=args.precision,
            source_unit=args.source_unit,
            check_id=args.check_id,
        )
    elif args.command == "certify":
        from atlas_dl_lean.truth_check import certify

        res = certify(args.project, args.name, args.input, args.id)
    elif args.command in ("pairs", "controls", "board-ci"):
        from atlas_dl_lean import obligations

        root = args.project.resolve()
        panel = obligations.profile(root, args.panel_key)
        if args.command == "pairs":
            res = obligations.pairs(root, panel)
        elif args.command == "board-ci":
            res = obligations.board_ci(root, panel)
        else:
            runs = {
                k: getattr(args, k)
                for k in ("native", "off", "batch", "placebo")
                if getattr(args, k)
            }
            res = obligations.interventions(root, panel, runs)
    elif args.command in ("temporal-mr", "temporal-hl"):
        res = evidence.recompute(args.command.replace("-", "_"), [args.plan, args.ours])
    elif args.command in ("single-mean", "single-exact"):
        try:
            res = evidence.recompute(args.command.replace("-", "_"), [args.plan, args.ours])
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
            res = evidence.outcome([str(exc)])
    elif args.command == "paired-exact":
        from atlas_dl_lean.paired import score

        res = score(args.plan, args.ours, args.rival)
    elif args.command == "paired-mean":
        from atlas_dl_lean.paired import mean

        res = mean(args.plan, args.ours, args.rival)
    elif args.command == "reserve":
        from atlas_dl_lean.paired import reserve

        res = reserve(args.cases, args.out, args.count)
    elif args.command == "eq-check":
        res = run_eq_check(
            args.ref,
            args.impl,
            shapes=_parse_shapes(args.shapes),
            n_trials=args.trials,
            atol=args.atol,
            rtol=args.rtol,
            check_grad=not args.no_grad,
            backend=args.backend,
            shape_cases=[_parse_shapes(v) for v in args.shape_case],
            fixed_reason=args.fixed_reason,
        )
    elif args.command == "grad-check":
        sh = [int(x.strip()) for x in args.shape.split(",") if x.strip()]
        mi = (
            [int(x.strip()) for x in args.masked_indices.split(",") if x.strip()]
            if args.masked_indices
            else None
        )
        res = run_grad_check(
            args.fn,
            input_shape=sh,
            masked_slices=mi,
            require_nonzero_input_grad=not args.allow_zero_grad,
            require_nonnegative_output=args.nonnegative_output,
            tol=args.tol,
            backend=args.backend,
        )
    elif args.command == "traincheck":
        res = run_traincheck(Path(args.input))
    elif args.command == "metamorphic":
        res = run_metamorphic_check(Path(args.input))
    elif args.command == "eval-mutate":
        res = run_eval_mutate(
            args.parser or None, mode=args.mode, scan_dir=args.scan_dir, scan_files=args.files
        )
    elif args.command == "split-audit":
        gks = (
            [x.strip() for x in args.group_keys.split(",") if x.strip()]
            if args.group_keys
            else None
        )
        res = run_split_audit(
            Path(args.split_a),
            Path(args.split_b),
            group_keys=gks,
            check_sql_schema=not args.no_sql,
            check_dhash=args.dhash,
        )
    elif args.command == "sealed-test":
        proj = Path(args.project).resolve()
        if args.action == "register":
            res = sealed_test_register(proj, args.name, Path(args.path))
        elif args.action == "access":
            res = sealed_test_access(proj, args.name, args.reason or "evaluation")
        else:
            res = sealed_test_status(proj)
    elif args.command == "stats-check":
        res = run_stats_check(Path(args.input), n_boot=args.n_boot)
    elif args.command == "registry":
        order = {
            "eq_check": ["spec", "reference.py", "implementation.py"],
            "grad_check": ["spec", "implementation.py"],
            "parser_check": ["spec", "parser.py"],
            "traincheck": ["trajectory"],
            "eval_mutate": ["source.py or .sh", "..."],
            "metamorphic": ["interventions"],
            "temporal_mr": ["ground truth", "predicted windows"],
            "temporal_hl": ["annotated clips", "saliency predictions"],
            "paired_mean": ["panel", "ours", "rival"],
            "paired_exact": ["panel", "ours", "rival"],
            "single_mean": ["panel", "ours"],
            "single_exact": ["panel", "ours"],
            "ceiling_probe": [
                "probe spec",
                "development",
                "native predictions",
                "ceiling predictions",
            ],
            "template_shift": [
                "shift spec",
                "development",
                "unseen template 1",
                "unseen template 2",
                "...",
            ],
            "split_audit": ["development", "evaluation"],
            "stats_check": ["pairs"],
        }
        res = dict(
            status="pass",
            version=__version__,
            checks={
                k: dict(layer=v[0], inputs=v[1], order=order[k])
                for k, v in evidence.REGISTRY.items()
            },
            limits={
                "eq_check": "spec, reference.py, implementation.py; bounded expression subset only",
                "grad_check": "spec and implementation.py, finite differences on small tensors",
                "parser_check": "spec and parser.py; bounded expression subset only",
                "temporal_mr": "QVHighlights MR, ranges reported separately from full-range claims",
                "temporal_hl": "QVHighlights HL, 2 s clips, three raters, one missing final clip allowed for AP",
                "single_mean": "own per-item values only, not scorer validity or a paired comparison",
                "single_exact": "own predictions only; missing outputs stay in denominator",
                "eval_mutate": "static scan only, repeat --input for each source file",
                "split_audit": "default ID/text/SQL profile, --input A --input B",
                "stats_check": "default 4000 draws",
            },
        )
    elif args.command == "cert-record":
        res = record_certificate(
            Path(args.project),
            args.name,
            args.layer,
            args.status,
            args.evidence,
            args.evidence_file,
            args.input,
            args.id,
        )
    elif args.command == "review-id":
        res = dict(
            status="pass", revision=evidence.review_id(Path(args.project).resolve(), args.input)
        )
    elif args.command == "field-eval":
        from atlas_dl_lean import field_eval

        if args.timeline_pin is not None and args.action != "freeze":
            ap.error("--timeline-pin applies only to freeze")
        if args.action == "history":
            res = field_eval.history(args.source)
        elif not args.out:
            ap.error("missing --out")
        elif args.action == "cases":
            res = field_eval.cases(args.source, args.out)
        elif args.action == "prepare":
            res = field_eval.prepare(args.source, args.out)
        elif args.action == "score":
            res = field_eval.score(args.source, args.out, args.grade, pin=args.pin)
        else:
            from atlas_dl_lean import field_protocol

            if args.action == "capture":
                from atlas_dl_lean import field_clock

                res = field_clock.capture(args.source, args.out)
            elif args.action == "freeze":
                res = field_protocol.freeze(args.source, args.out, timeline_pin=args.timeline_pin)
            elif args.action == "blind":
                res = field_protocol.blind(args.source, args.out, args.pin, args.run_pin)
            else:
                res = field_protocol.evaluate(
                    args.source,
                    args.out,
                    args.pin,
                    args.run_pin,
                    args.allocation_pin,
                    args.grade,
                    args.grade_pin,
                )
    elif args.command == "claims":
        from atlas_dl_lean.claims import audit

        if args.template:
            from atlas_dl_lean.claims import template

            res = template(args.project.resolve())
        else:
            res = audit(args.project.resolve(), args.bind)
    elif args.command == "benchmark":
        p = Path(args.project).resolve()
        if args.upgrade_template:
            from atlas_dl_lean.comparison_protocol import upgrade_template

            res = upgrade_template(p)
        elif args.template:
            from atlas_dl_lean.comparison_protocol import template

            res = template()
        else:
            res = (
                evidence.checked(evidence.freeze)(p, args.freeze, args.reason)
                if args.freeze
                else evidence.benchmark(p)
            )
    elif args.command == "obligations":
        from atlas_dl_lean import obligations

        if not args.template and (args.method or args.scorer or args.parser):
            ap.error("--method, --scorer and --parser apply only to --template")
        res = (
            obligations.template(args.method, args.scorer, args.parser)
            if args.template
            else dict(obligations.inspect(args.project, scope=args.scope), verified=False)
        )
    elif args.command == "arena-spec":
        from atlas_dl_lean import arena, obligations

        plan = evidence._history(args.project.resolve())[0]["plan"]
        panel = plan["panels"][args.panel_key]
        obligations.validate(panel, obligations._names(plan, args.panel_key))
        evidence.require(
            panel["verification"]["method"] != "evaluation",
            "evaluation-only profile has no development probe",
        )
        res = arena.spec(panel, args.name)
    elif args.command == "gsm8k-prepare":
        res = reference_panels.prepare_gsm(args.kind, args.input, args.output)
    elif args.command == "reference-panel":
        res = reference_panels.check(args.name, args.file)
    elif args.command == "audit-history":
        from atlas_dl_lean import history

        projects = history.discover(args.workspace) if args.workspace else args.project
        res = history.audit(projects, full=args.full, repair_plan=args.repair_plan)
    elif args.command == "truth-check":
        res = run_truth_check(
            Path(args.project),
            task_type=args.task_type,
            out_bundle=args.out_bundle,
            skip_static_scan=args.skip_static_scan,
            scope=args.scope,
            target_id=args.target_id,
            preflight=args.preflight,
        )
    else:
        res = build_bounty_brief(
            Path(args.project),
            paper_path=args.paper,
            task_type=args.task_type,
            scope=args.scope,
            target_id=args.target_id,
            inputs=args.input,
        )

    print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if res.get("status") == "fail" else 0


def entrypoint():
    try:
        return main()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        ArithmeticError,
        ImportError,
        RuntimeError,
        SyntaxError,
        RecursionError,
    ) as exc:
        print(json.dumps(dict(status="fail", detail=str(exc)), ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(entrypoint())
