"""Bind the five-layer profile to the frozen plan. Legacy receipts remain replayable."""
from __future__ import annotations

from pathlib import Path
import re

from ...core.documents import loads
from ...core.integrity import digest, local, require
from ...core.protocol import SCHEMA, excerpt, filled
from ...engines import l0_greenhouse as arena

PROFILE = "dl-lean.verification@1"


def classified(plan):
    return "integrity_profile" in plan or "novelty" in plan or any(
        isinstance(p,dict) and ("arena_class" in p or "shortcut" in p or "official" in p or "execution_contract" in p)
        for p in (plan.get("panels") or {}).values())


def upgrade(plan):
    plan["integrity_profile"] = PROFILE
    for panel in plan["panels"].values():
        panel.setdefault("arena_class", "")
    return plan


def validate(plan, old=None):
    if not classified(plan):
        require(old is None or not classified(old), "classified protocol cannot be downgraded")
        return
    require(plan.get("schema") == SCHEMA and plan.get("integrity_profile", PROFILE) == PROFILE
            and plan.get("panels"), "require a structured integrity profile")
    for p in plan["panels"].values():
        kind = p.get("arena_class")
        arena.guard(kind, rounds=0)
        if kind == arena.OFFICIAL:
            origin = p["official"]
            require(set(origin) == {"dataset_source","protocol_excerpt","panel_sha256","evaluator_sha256"}
                    and re.fullmatch(r"https://[^\s@]+", origin["dataset_source"])
                    and all(re.fullmatch(r"[0-9a-f]{64}", origin[k]) for k in ("panel_sha256","evaluator_sha256")),
                    "official panels require a published source, fixed protocol and independent scoring files")
        else:
            require("official" not in p, "development evidence cannot claim an official source")
        if "execution_contract" in p:
            contract=p["execution_contract"]
            require(set(contract) in ({"file","scope","required"},{"file","scope","required","external_material_allowed"})
                    and filled(contract["file"]) and contract["scope"] in ("descriptive","associational","causal")
                    and type(contract.get("external_material_allowed",False)) is bool and
                    isinstance(contract["required"],list) and contract["required"]
                    and all(filled(r) for r in contract["required"])
                    and len(set(contract["required"]))==len(contract["required"]),
                    "freeze the required evidence, scientific scope and a separate output file")
        if "shortcut" in p:
            rule = p["shortcut"]
            require(isinstance(rule,dict) and filled(rule.get("train"))
                    and set(rule) <= {"train","policy","group_key"}, "invalid shortcut profile")
    if "novelty" in plan:
        require(set(plan["novelty"]) == {"snapshot","card","review","claim_sha256"}, "missing novelty sources")


def sources(root, plan):
    """Freeze actual input bytes, including cited retrieval and data-audit inputs, before results."""
    if not classified(plan):
        return {}
    validate(plan)
    pins = {}

    def pin(name):
        path = local(root,name)
        require(str(path.relative_to(root)) == name, "need canonical input names")
        pins[name] = digest(path)
        return pins[name]

    if "novelty" in plan:
        for k in ("snapshot","card","review"):
            pin(plan["novelty"][k])
    for panel in plan["panels"].values():
        v = panel["verification"]
        for k in ("development","panel","evaluator"):
            pin(v[k])
        if panel["arena_class"] == arena.OFFICIAL:
            origin = panel["official"]
            path, _ = excerpt(root,origin["protocol_excerpt"])
            require(not path.is_relative_to(root/"paper"), "use the external protocol")
            pin(str(path.relative_to(root)))
            for k in ("panel","evaluator"):
                require(pins[v[k]] == origin[k+"_sha256"], "official "+k+" digest differs")
        if "shortcut" in panel:
            pin(panel["shortcut"]["train"])
    return pins


def _active(root):
    from . import evidence as ev
    pointer = root/".atlas-autopilot"/"BENCHMARK_ANCHOR.json"
    if not pointer.exists() and not pointer.is_symlink():
        require(not (pointer.parent/"benchmark-history").exists(), "benchmark anchor removed")
        return None, None
    entry, sha, _, _ = ev._history(root)
    return entry["plan"], sha


def registration(root, path, vault, name):
    plan, sha = _active(root)
    if plan is None or not classified(plan):
        require(not any("arena_class" in e for e in vault["splits"].values()), "arena profile missing")
        return {}
    panels = [(k, p) for k,p in plan["panels"].items() if root/p["verification"]["panel"] == path]
    require(len(panels) == 1, "ambiguous or unfrozen panel path")
    key, panel = panels[0]
    kind = panel["arena_class"]
    meta = arena.guard(kind, rounds=0)
    if kind == arena.OFFICIAL:
        vault.setdefault("arena_events", []).append(name)
    return dict(panel_key=key, benchmark_revision=sha, arena_class=kind, watermark=meta["watermark"])


def access(root, vault, name):
    row = vault["splits"][name]
    if "arena_class" not in row:
        plan, _ = _active(root)
        require(plan is None or not classified(plan), "unclassified access cannot be reused")
        return None
    plan, sha = _active(root)
    panel = plan["panels"][row["panel_key"]]
    require(sha == row["benchmark_revision"] and panel["arena_class"] == row["arena_class"]
            and root/panel["verification"]["panel"] == Path(row["path"]), "stale arena registration")
    dev = row["arena_class"] == arena.DEV
    count = arena.rounds(vault) + int(dev and row["access_count"] == 0)
    state = arena.guard(row["arena_class"], rounds=count)
    require(row["watermark"] == state["watermark"], "watermark missing")
    if dev and not row["access_count"] and state["status"] != "fail":
        vault.setdefault("arena_events", []).append(name)
    return state


def _history(root, vault):
    count = arena.rounds(vault)
    for row in vault["splits"].values():
        if "arena_class" not in row:
            continue
        revision = row["benchmark_revision"]
        require(re.fullmatch("[a-f0-9]{64}", revision), "invalid arena revision")
        frozen = local(root, ".atlas-autopilot/benchmark-history/"+revision+".json")
        require(digest(frozen)==revision, "tampered registration revision")
        panel = loads(frozen.read_bytes())["plan"]["panels"][row["panel_key"]]
        require(panel["arena_class"] == row["arena_class"] and
                root/panel["verification"]["panel"] == Path(row["path"]) and
                row["watermark"] == arena.guard(row["arena_class"],rounds=0)["watermark"],
                "incompatible arena evidence")
    return count


def project_guard(root, key="primary", use="scale"):
    from ...engines.l3_sealed import _load_vault, sealed_test_status
    root = Path(root).resolve()
    plan, sha = _active(root)
    require(plan and classified(plan), "migrate legacy plan to explicit arena classifications")
    panel = plan["panels"][key]
    vault = _load_vault(root)
    require(sealed_test_status(root)["status"] != "fail", "invalid sealed history")
    count = _history(root,vault)
    if panel["arena_class"] == arena.DEV and use in ("scale","explore","probe_only"):
        count += 1
    return dict(arena.guard(panel["arena_class"],rounds=count,use=use), benchmark_revision=sha, verified=False)


def check_receipts(root, plan):
    """Make watermark and receipt completion part of ordinary obligation verification."""
    if not classified(plan):
        return
    board = root/".atlas-autopilot/RESULTS_BOARD.json"
    if board.exists() or board.is_symlink():
        doc = loads(local(root,board).read_bytes())
        rows = doc.get("arms") or doc.get("entries") or []
        for row in rows.values() if isinstance(rows,dict) else rows:
            if row.get("role") != "candidate":
                continue
            panels = [p for p in plan["panels"].values() if p["eval_panel_id"] == row["eval_panel_id"]
                      and p["metric_name"] == row["metric_name"]]
            require(len(panels) == 1, "unclassified board result")
            arena.validate_arm(panels[0],row)
    base = root/".atlas-autopilot"
    if (base/"receipt-plan.json").exists() or (base/"EVAL_ATTEMPT.json").exists() or (root/"run_receipt.json").exists():
        state = loads(local(root,base/"EVAL_ATTEMPT.json").read_bytes())
        receipt = local(root,"run_receipt.json")
        require(board.exists() and state["status"] == "completed" and digest(receipt) == state["receipt_sha256"],
                "unfinished or altered SDK publication")
        data = loads(receipt.read_bytes())
        candidates=[r for r in (rows.values() if isinstance(rows,dict) else rows) if r.get("role")=="candidate"]
        require(len(candidates)==1 and candidates[0].get("metric_source")=="run_receipt.json#score" and
                candidates[0].get("artifact_sha256")==digest(receipt) and
                candidates[0]["n_samples"]==data["n"] and candidates[0]["score"]==data["score"] and
                all(candidates[0][k]==v for k,v in data["interval"].items()), "board and SDK receipt disagree")
        p = plan["panels"]["primary"]
        from ...core import ledger
        if "shortcut" in p:
            require(digest(local(root,"shortcut_report.json"))==data["shortcut_sha256"],
                    "missing or stale shortcut report")
        if state.get("comparison"):
            for file,expected in state["comparison"].items():
                require(digest(local(root,file))==expected, "paired baseline changed")
        sha = digest(local(root,p["verification"]["panel"]))
        history = ledger.summary(root,sha,trial_id=state["trial_id"])
        row = history["trial"]
        require(row["event"]=="finish" and row["exit_code"]==0 and row["metric"]==data["score"]
                and type(data["trial_id"]) is int and data["trial_id"]==state["trial_id"]
                and state["trial_end_sha256"]==row["sha256"] and sha==state["panel_sha256"]
                and data["trial_start_sha256"]==state["trial_start_sha256"]==history["start_sha256"]
                and data["inputs"]=={p["verification"][k]:digest(local(root,p["verification"][k]))
                                    for k in ("panel","predictions")}
                and row["config_sha256"]==ledger.fingerprint(plan), "receipt is not a completed recorded trial")
        require(data["arena_class"] == p["arena_class"]
                and data["watermark"] == arena.guard(p["arena_class"],rounds=0)["watermark"]
                and state["benchmark_revision"] == data["benchmark_revision"] ==
                digest(local(root,base/"BENCHMARK_ANCHOR.json")), "inconsistent receipt provenance")


def novelty(root, profile):
    from ...engines.l0_scoop_check import adjudicate
    snap, card, review = [loads(local(root,profile[k]).read_bytes()) for k in ("snapshot","card","review")]
    require(card["k"] >= 3, "review at least the top three when available")
    result = adjudicate(card,snap,review)
    require(result["claim_sha256"] == profile["claim_sha256"], "different stripped claim")
    return result


def shortcuts(root, panel):
    from ...engines.l2_shortcut_audit import audit_files
    cfg = panel["shortcut"]
    v = panel["verification"]
    return audit_files(local(root,cfg["train"]), local(root,v["development"]), local(root,v["panel"]),
                       policy=cfg.get("policy"), group_key=cfg.get("group_key","id"))


def execution(root,panel):
    from ...engines.l4_cold_audit import audit_facts
    contract=panel["execution_contract"]
    spec=local(root,contract["file"])
    obs=loads(spec.read_bytes())
    protected={k:v for k,v in contract.items() if k!="file"}
    require(isinstance(obs,dict) and not set(obs).intersection(protected),"attempted to replace frozen requirements")
    return dict(audit_facts({**protected,**obs}),source_sha256=digest(spec))


def inspect(root, scope):
    """Recompute frozen L0 and L2 evidence for truth-check; missing evidence is never clearance."""
    from ...engines.l3_sealed import _load_vault
    plan, revision = _active(root)
    if not plan or not classified(plan):
        return dict(status="warn",detail="historical profile, no v1 arena classification or trial coverage",legacy=True)
    check_receipts(root,plan)
    vault = _load_vault(root)
    streak = _history(root,vault)
    findings, warnings = [], []
    details = dict(arenas={}, shortcuts={}, trials={}, revision=revision)
    formal = scope in ("scale","submission")
    if "novelty" in plan:
        # The optional evidence must still replay. Interpreting similarity belongs to reviewers.
        report = novelty(root, plan["novelty"])
        details["novelty"] = dict(report, advisory_only=True)
        if report["status"] != "pass":
            warnings.append("optional prior-art comparison needs human review")
    for key, panel in plan["panels"].items():
        dev = panel["arena_class"] == arena.DEV
        state = arena.guard(panel["arena_class"],rounds=streak+int(dev and scope=="scale"),use=scope)
        details["arenas"][key] = state
        if state["status"] == "fail":
            findings.extend(state["failures"])
        elif state["status"] == "warn":
            warnings.append(state["detail"])
        if formal:
            matches = [r for r in vault["splits"].values() if r.get("panel_key")==key
                       and r.get("benchmark_revision")==revision and r.get("arena_class")==panel["arena_class"]]
            require(len(matches)==1, "missing current classified registration")
            if scope=="submission" or matches[0]["access_count"]>0:
                from ...core import ledger
                info = ledger.summary(root,digest(local(root,panel["verification"]["panel"])))
                details["trials"][key] = info
                if info["pending_trials"] or info["k_ledger"] <= info["failed_trials"]:
                    findings.append("no completed evaluation or unresolved interrupted trial")
                if info["missing_commits"]:
                    warnings.append("unversioned evaluation in history")
        if "execution_contract" in panel and (scope=="submission" or
                (root/panel["execution_contract"]["file"]).exists()):
            facts=execution(root,panel)
            if facts["status"]=="fail":
                findings.extend(facts["failures"])
        if "shortcut" in panel:
            # Never fit a probe to an unopened test split or leak test statistics before evaluation.
            if not any(r.get("panel_key")==key and r.get("benchmark_revision")==revision and
                       r["access_count"]==1 for r in vault["splits"].values()):
                require(scope!="submission", "no sealed evaluation for shortcut verification")
                details["shortcuts"][key] = dict(status="deferred", reason="sealed test not accessed")
                continue
            result = details["shortcuts"][key] = shortcuts(root,panel)
            if result["alerts"]:
                warnings.append("SHORTCUT_ALERT: "+key)
            if result["probe"]["status"] != "ok":
                warnings.append("unavailable surface probe: "+key)
        elif formal and panel["verification"]["scorer"] == "exact" and panel["train_data"].casefold() not in (
                "none","no training","zero-shot","zero shot","无"):
            findings.append("missing shortcut inputs for trained exact-match evaluation")
    return dict(status="fail" if findings else "warn" if warnings else "pass", failures=findings,
                detail=" | ".join(findings + warnings) or "replayed", **details)
