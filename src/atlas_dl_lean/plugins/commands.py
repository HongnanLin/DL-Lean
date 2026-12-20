"""Offline by default. Commands here are diagnostics and confer no execution authority."""
import argparse
from pathlib import Path

from ..core.documents import loads
from ..core.integrity import PRIVATE, atomic, directory_lock, require


def _path(path):
    p = Path(path).absolute()
    require(p.resolve() == p and not p.is_symlink() and not PRIVATE.search(p.as_posix()),
            "use direct, non-private inputs and outputs")
    return p


def read(path):
    p = _path(path)
    require(p.is_file() and p.stat().st_nlink == 1, "need an ordinary single-link file")
    return loads(p.read_bytes())


def save(path, data):
    p = _path(path)
    with directory_lock(p.parent,writer=True):
        require(not p.exists() and not p.is_symlink(), "choose a new output path")
        atomic(p,data)


def parsers(sub):
    scoop = sub.add_parser("scoop-check", help="Produce a cold claim card or verify a source-linked review")
    scoop.add_argument("--claim", type=Path, required=True, help="JSON with problem, objective, mechanism, intervention, protocol")
    scoop.add_argument("--query", required=True, help="Public search terms only. Never send the claim to an index.")
    scoop.add_argument("--cache", required=True, type=Path, help="Read a snapshot offline or create a new immutable one")
    scoop.add_argument("--online", action="store_true", help="Send only --query to the four search providers")
    scoop.add_argument("--limit", type=int, default=8)
    scoop.add_argument("--top", type=int, default=5)
    scoop.add_argument("--card", type=Path, required=True, help="New cold card or existing card with --review")
    scoop.add_argument("--review", type=Path, help="Cold per-axis evidence JSON. Always rechecked offline.")
    guard = sub.add_parser("greenhouse-guard", help="Inspect the next round using actual registered accesses")
    guard.add_argument("--project", type=Path, required=True)
    guard.add_argument("--panel-key", default="primary")
    guard.add_argument("--use", choices=("scale","explore","primary","submission"), default="scale")
    audit = sub.add_parser("shortcut-audit", help="Audit explicitly authorized labeled splits with train-only fitting")
    for part in ("train","dev","test"):
        audit.add_argument("--"+part, type=Path, required=True)
    audit.add_argument("--group-key", default="id")
    audit.add_argument("--policy", type=Path)
    audit.add_argument("--output", type=Path, default=Path("shortcut_report.json"))
    track = sub.add_parser("track-eval", help="Count a trusted local evaluation, even if interrupted")
    track.add_argument("--project",type=Path,required=True)
    track.add_argument("--panel",type=Path,required=True)
    track.add_argument("--config",type=Path,required=True)
    track.add_argument("--metric",required=True,help="New project-local JSON output and field, e.g. scores.json#accuracy")
    track.add_argument("argv",nargs=argparse.REMAINDER)
    prop = sub.add_parser("property-check", help="Explicitly run a trusted CPU file. Never used in certificate replay.")
    prop.add_argument("--trusted-file",type=Path,required=True)
    prop.add_argument("--seed",type=int,default=2026)
    prop.add_argument("--require-mask",action="store_true")
    prop.add_argument("--output",type=Path)
    bundle = sub.add_parser("cold-audit-pack",help="Write a machine-only evidence bundle or validate a review offline")
    bundle.add_argument("--project",type=Path,required=True)
    bundle.add_argument("--scope",choices=("scale","submission","probe_only"),default="submission")
    bundle.add_argument("--prompt-file",type=Path,help="Optional text to lint and discard")
    bundle.add_argument("--summary-file",type=Path,help="Optional text to lint and discard")
    bundle.add_argument("--review",type=Path,help="Check the full structured reply. No release authority.")
    facts = sub.add_parser("audit-facts",help="Check an explicit execution or external-material contract")
    facts.add_argument("--input",required=True,type=Path)
    return {"scoop-check","greenhouse-guard","shortcut-audit","track-eval","property-check","cold-audit-pack","audit-facts"}


def execute(args):
    if args.command == "audit-facts":
        from ..engines.l4_cold_audit import audit_facts
        return audit_facts(read(args.input))
    if args.command == "cold-audit-pack":
        from .atlas_platform import cold
        from ..engines import l4_cold_audit as protocol
        def text(p):
            if not p:
                return ""
            source = _path(p)
            require(source.is_file() and source.stat().st_nlink==1 and source.stat().st_size<=65536,
                    "invalid framing material")
            return source.read_text(encoding="utf8")
        root = _path(args.project)
        if args.review:
            require(not args.prompt_file and not args.summary_file, "separate framing and review checks")
            return protocol.review(read(args.review),cold.read_current(root,args.scope))
        return cold.create(root,args.scope,prompt=text(args.prompt_file),summary=text(args.summary_file))
    if args.command == "property-check":
        from ..engines.l1_property import trusted_file
        result = trusted_file(args.trusted_file,seed=args.seed,require_mask=args.require_mask)
        if args.output:
            save(args.output,result)
        return result
    if args.command == "track-eval":
        from . import tracked
        return tracked.execute(args)
    if args.command == "scoop-check":
        from ..engines.l0_retrieval import retrieve
        from ..engines.l0_scoop_check import adjudicate, cold_card, fingerprint, CLAIM, _validate
        claim = read(args.claim)
        _validate(claim, CLAIM)
        require(set(claim) == set(CLAIM) and 1 <= args.top <= 20, "invalid claim fields or candidate limit")
        require(not args.online or not args.review, "review against the frozen cache offline")
        snapshot = retrieve(args.query, _path(args.cache), limit=args.limit, online=args.online)
        card = cold_card(claim,snapshot,args.top)
        if args.review:
            require(read(args.card) == card, "different claim or changed snapshot")
            return adjudicate(card,snapshot,read(args.review))
        save(args.card,card)
        return dict(status="warn" if card["candidates"] else "fail", verified=False,
                    detail="source-linked review required", card_sha256=fingerprint(card),
                    claim_sha256=fingerprint(claim), availability=card["availability"],
                    candidates=len(card["candidates"]))
    if args.command == "greenhouse-guard":
        from .atlas_platform.policy import project_guard
        return project_guard(args.project,args.panel_key,args.use)
    if args.command == "shortcut-audit":
        from ..engines.l2_shortcut_audit import audit_files
        result = audit_files(*[_path(getattr(args,k)) for k in ("train","dev","test")],
                             policy=read(args.policy) if args.policy else None, group_key=args.group_key)
        save(args.output,result)
        return result
    raise ValueError("unknown diagnostic")
