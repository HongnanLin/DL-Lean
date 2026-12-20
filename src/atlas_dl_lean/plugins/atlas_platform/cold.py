"""Allowlisted machine facts only. Never serialize an arbitrary source document, prompt or reply."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from ...core import ledger, observations
from ...core.documents import loads
from ...core.integrity import atomic, digest, local, require, typed
from ...engines import l0_greenhouse as arena, l3_sealed, l4_cold_audit as protocol
from ...engines.l0_scoop_check import AXES
from . import claims, evidence as ev, obligations, policy


def _number(x):
    require(x is None or typed(x),"unexpected nonnumeric measurement")
    return x


def _numbers(row,keys):
    return {k:_number(row[k]) for k in keys if k in row}


def _source(row):
    """Never expose a title, unrestricted identifier, URL fragment or local path."""
    source=row["index"]
    identifier=row["id"]
    patterns={
        "openalex":r"https://openalex.org/W\d{1,20}",
        "arxiv":r"https?://arxiv.org/abs/\d{4}\.\d{4,5}(?:v\d+)?",
        "semantic_scholar":r"[0-9a-f]{40}",
        "paper_kb":r"arxiv-\d{4}\.\d{4,5}(?:v\d+)?",
    }
    return dict(index=source,public_id=identifier if re.fullmatch(patterns[source],identifier) else None,
                source_sha256=ledger.fingerprint(identifier))


def _prior(root,plan,flags):
    if not plan.get("novelty"):
        return None
    item=plan["novelty"]
    data=policy.novelty(root,item)
    card=loads(local(root,item["card"]).read_bytes())
    origins={r["id"]:[_source(d) for d in r["origins"]] for r in card["candidates"]}
    if data["status"]=="fail":
        flags.add("UNRESOLVED_PRIOR_ART")
    if data["missing_sources"]:
        flags.add("INCOMPLETE_SEARCH")
    rows=[]
    for m in data["matrix"][:3]:
        rows.append(dict(work_sha256=m["id"],origins=origins[m["id"]],risk=m["risk"],
                         overlap=_numbers(m["overlap"],AXES),
                         equivalent={k:bool(m["equivalent"][k]) for k in AXES},addressed=m["addressed"]))
    return dict(top_3=rows,risk=data["risk"],status=data["status"],missing_sources=data["missing_sources"],
                candidate_count=len(data["matrix"]),claim_sha256=data["claim_sha256"],
                unresolved_count=len(data["unresolved"]))


def _pair(proof):
    counts=proof["counts"]
    audit=proof["zero_degradation_audit"]
    return dict(n=proof["n"],changes=_numbers(counts,("win","loss","tie","invalid")),
                agreement=_numbers(audit,("decision_flips","prediction_changes","score_changes","raw_text_identical_rate")),
                delta=_number(proof["delta"]))


def _training(root,v,flags):
    if not v.get("telemetry") or not (root/v["telemetry"]).exists():
        return None
    path=local(root,v["telemetry"])
    proof=ev.recompute("traincheck",[path])
    if proof["status"]=="fail":
        flags.add("TRAINING_ANOMALY")
    data=loads(path.read_bytes())
    codes=set()
    for issue in proof.get("failures",[]):
        found=re.search(r"\b(?:LR_SCHEDULE|PARTIAL_OPTIMIZER|NONFINITE_PARAMETER_OR_GRADIENT|"
                        r"EMA_CONTAMINATION|FROZEN_WEIGHT_CORRUPTION|FROZEN_BLOCK_CHANGED|"
                        r"DISCONNECTED_PARAMETERS|DEAD_OPTIMIZER_GROUP|INVALID_GRAD_NORM|"
                        r"EXPLODING_GRADIENT|DEAD_OPTIMIZER)\b",issue)
        codes.add(found[0] if found else "OTHER_ANOMALY")
    groups=[g for s in data.get("steps",[]) for g in s.get("groups",{}).values()]
    return dict(status=proof["status"],anomalies=sorted(codes),observations=proof.get("steps_checked"),
                indices=[_number(s["step"]) for s in data.get("steps",[])],
                max_sampled_group_gradient=max((_number(g["grad_l2"]) for g in groups if g.get("grad_l2") is not None),default=None),
                max_dead_fraction=max((_number(g["dead_fraction"]) for g in groups if g.get("dead_fraction") is not None),default=None),
                nonfinite_count=sum(g["nan_count"]+g["inf_count"] for g in groups) if groups else None,
                lr_checks=_number(data.get("lr_checks")),
                expected_lr_observed=bool(groups) and all(s.get("expected_rates") is not None for s in data["steps"]),
                source_sha256=digest(path))


def _shortcuts(report,flags):
    if report["alerts"]:
        flags.add("SHORTCUT_ALERT")
    scores={k:_numbers(r,("logistic_accuracy","dummy_accuracy","n","lift"))
            for k,r in report["probe"].get("scores",{}).items()}
    rows={}
    for split,values in report["splits"].items():
        rows[split]=dict(majority=_number(values["label"]["majority"]),
                         first_word=_numbers(values["answer_first_word"] or {},("majority","entropy_bits")),
                         separability={k:_number(d["worst"]["separability"]) if d and d["worst"] else None
                                       for k,d in values["single_feature"].items()})
    return dict(probe_scores=scores,probe_status=report["probe"]["status"],splits=rows,
                alerts=report["alerts"],shift=report["shift"],policy=report["policy"])


def _intervals(fields):
    return dict(_numbers(fields,("ci95_low","ci95_high")),
                controlled=[dict(control_sha256=ledger.fingerprint(k),
                                 **_numbers(d,("ci95_low","ci95_high")))
                            for k,d in sorted(fields.items()) if k.startswith("paired_vs_")])


def _statistics(root,proofs,flags):
    paired,templates,stats=[],[],[]
    for row,result in proofs.values():
        check=row["name"]
        key=ledger.fingerprint(row.get("id",check))
        if check in ("paired_exact","paired_mean"):
            paired.append(dict(check_sha256=key,**_pair(result)))
        elif check=="template_shift":
            templates.append(dict(check_sha256=key,**_numbers(result,("worst_score_pp","unseen_count","min_fire_rate"))))
        elif check=="stats_check":
            if result.get("undisclosed_trials"):
                flags.add("UNDISCLOSED_TRIALS")
            stats.append(dict(check_sha256=key,**_numbers(result,("n_comparisons","k_ledger","k_claimed",
                            "k_effective","undisclosed_trials","pending_trials","failed_trials")),
                        comparisons=[dict(name_sha256=ledger.fingerprint(r["name"]),
                                          **_numbers(r,("n_clusters","observed_diff","p_raw","p_holm","p_bh_fdr")),
                                          cluster_ci95=[_number(x) for x in r["cluster_ci95"]])
                                     for r in result["comparisons"]]))
    return paired,templates,stats


def _manuscript(root,flags):
    if not (root/"paper/CLAIMS.json").exists():
        return None
    report=claims.audit(root)
    if report["status"]!="pass":
        flags.add("UNVERIFIED_CLAIMS")
        return None
    return [dict(claim_sha256=ledger.fingerprint(item["id"]),
                 panel_sha256=ledger.fingerprint(item["panel"]),neighbor_sha256=ledger.fingerprint(item["neighbor"]),
                 source=item["source"],relation=item["displayed_relation"],
                 **_numbers(item,("ours","other","signed_advantage"))) for item in report["trace"]]


def _inputs(root):
    pins=ev._fixed_snapshot(root)
    pins.pop(protocol.FILE,None)
    return ledger.fingerprint(pins)


def _score(root,panel,state):
    v=panel["verification"]
    kind=v["scorer"] if v["scorer"] in ev.TEMPORAL else "single_"+v["scorer"]
    files=[local(root,v[k]) for k in ("panel","predictions")]
    result=ev.recompute(kind,files)
    require(result["status"]=="pass","invalid measurement")
    values=_numbers(result,("n","invalid","denominator"))
    if v["scorer"] in ev.TEMPORAL:
        values["score"]=_number(result["metrics"][panel["metric_name"]])
    else:
        values["score"]=_number(result["ours"])*(100 if panel["unit"]=="percent" else 1)
    values.update(direction=panel["direction"],unit_sha256=ledger.fingerprint(panel["unit"]),
                  metric_sha256=ledger.fingerprint(panel["metric_name"]))
    if state and state.get("comparison"):
        comparison,=state["comparison"].items()
        path,sha=comparison
        require(digest(local(root,path))==sha,"paired evidence changed")
        values["paired"]=_pair(ev.recompute("paired_"+v["scorer"],[*files,local(root,path)]))
    return values


def collect(project,scope):
    """Materialize only verified numeric or enumerated data. Do not run project code."""
    root=Path(project).resolve()
    require(scope in ("scale","submission","probe_only"),"unknown review scope")
    before=_inputs(root)
    entry,revision,_,_=ev._history(root)
    plan=entry["plan"]
    require(plan.get("panels"),"need a structured benchmark plan")
    flags=set()
    if not policy.classified(plan):
        flags.add("LEGACY_UNCLASSIFIED")
    policy.check_receipts(root,plan)
    vault=l3_sealed._load_vault(root)
    require(l3_sealed.sealed_test_status(root)["status"]!="fail","invalid evaluation access history")
    streak=policy._history(root,vault)
    proofs={}
    checked=ev.certificates(root,proofs=proofs)
    if checked["status"]!="pass":
        flags.add("UNVERIFIED_CERTIFICATES")
    paired,templates,stats=_statistics(root,proofs,flags)
    sources=_prior(root,plan,flags)
    classes,training,metrics,trials,facts=[],[],[],[],[]
    attempt=root/".atlas-autopilot/EVAL_ATTEMPT.json"
    state=loads(local(root,attempt).read_bytes()) if attempt.exists() else {}
    for key,panel in sorted(plan["panels"].items()):
        v=obligations.validate(panel,obligations._names(plan,key))
        pid=ledger.fingerprint([panel["eval_panel_id"],panel["metric_name"]])
        kind=panel.get("arena_class")
        if kind==arena.DEV:
            flags.add(arena.MARK)
        path=local(root,v["panel"])
        panel_digest=digest(path)
        rows=[r for r in vault["splits"].values() if Path(r["path"])==path and r["sha256"]==panel_digest]
        if kind:
            rows=[r for r in rows if r.get("benchmark_revision")==revision and r.get("arena_class")==kind]
        opened=len(rows)==1 and rows[0]["access_count"]==1
        classes.append(dict(panel=pid,arena_class=kind,access_count=rows[0]["access_count"] if rows else None))
        training.append(dict(panel=pid,trace=_training(root,v,flags)))
        score=shortcut=ci=history=None
        if opened:
            if (root/v["predictions"]).exists():
                score=_score(root,panel,state if key=="primary" else {})
                ci=_intervals(obligations.board_ci(root,panel)["fields"])
            else:
                flags.add("MISSING_PREDICTIONS")
            if "shortcut" in panel:
                recomputed=policy.shortcuts(root,panel)
                if state and key=="primary":
                    require(ledger.canonical(loads(local(root,"shortcut_report.json").read_bytes()))==
                            ledger.canonical(recomputed),"shortcut report differs from recomputation")
                shortcut=_shortcuts(recomputed,flags)
        if (root/ledger.FILE).exists() or (root/ledger.HEAD).exists():
            history=ledger.summary(root,panel_digest)
            if history["pending_trials"]:
                flags.add("INCOMPLETE_TRIALS")
            if history["missing_commits"]:
                flags.add("UNVERSIONED_RUN")
        if opened and (not history or not history["k_ledger"]):
            flags.add("NO_TRIAL_HISTORY")
        metrics.append(dict(panel=pid,measurement=score,shortcut=shortcut))
        trials.append(dict(panel=pid,history=history,intervals=ci))
        if panel.get("execution_contract"):
            if not (root/panel["execution_contract"]["file"]).exists() and scope!="submission":
                facts.append(dict(panel=pid,status="pending"))
                continue
            result=policy.execution(root,panel)
            if result["status"]=="fail":
                flags.add("EXECUTION_CONTRACT_FAILED")
            facts.append(dict(panel=pid,**result))
    audit=_manuscript(root,flags)
    bundle=dict(schema=protocol.SCHEMA,scope=scope,alerts=sorted(flags,key=lambda x:(x!="SHORTCUT_ALERT",x)),
                benchmark_sha256=revision,evidence_sha256=before,
                L0=dict(prior_art=sources,classification=classes,development_streak=streak),
                L1=dict(training=training),
                L2=dict(panels=metrics,paired=paired,unseen_templates=templates),
                L3=dict(panels=trials,corrections=stats),
                L4=dict(claims=audit,contracts=facts,certificates=checked["status"]))
    require(before==_inputs(root) and observations.stable(),"evidence changed during cold extraction")
    return dict(bundle,bundle_sha256=ledger.fingerprint(bundle))


def _ensure_neutral(*texts):
    flags=sorted({x for t in texts for x in protocol.lint(t)})
    require(not flags,"non-neutral audit framing: "+", ".join(flags))


@ev.serialized
@observations.isolated
def create(project,scope="submission",*,prompt="",summary=""):
    """Only fixed controls and evidence reach disk. Supplied text is never copied."""
    _ensure_neutral(prompt,summary)
    root=Path(project).resolve()
    bundle=collect(root,scope)
    target=root/protocol.FILE
    if target.exists() or target.is_symlink():
        old=loads(local(root,target).read_bytes())
        if ledger.canonical(old)!=ledger.canonical(bundle):
            require(type(old) is dict and old.get("schema")==protocol.SCHEMA and
                    old.get("bundle_sha256")==ledger.fingerprint({k:v for k,v in old.items() if k!="bundle_sha256"}),
                    "unrecognized or altered cold package")
            archive=target.parent/"cold-history"
            require(not archive.is_symlink(),"indirect cold archive")
            archive.mkdir(exist_ok=True)
            prior=archive/(old["bundle_sha256"]+".json")
            if not prior.exists():
                atomic(prior,old)
            require(ledger.canonical(loads(local(root,prior).read_bytes()))==ledger.canonical(old),
                    "cold archive differs")
            atomic(target,bundle)
    else:
        atomic(target,bundle)
    return dict(status="pass",verified=False,file=protocol.FILE,bundle_sha256=bundle["bundle_sha256"],
                alerts=bundle["alerts"],review_template=protocol.template(bundle["bundle_sha256"]))


def read_current(root,scope):
    saved=loads(local(root,protocol.FILE).read_bytes())
    require(ledger.canonical(saved)==ledger.canonical(collect(root,scope)), "stale or altered cold evidence")
    return saved


def verify(root,scope):
    bundle=read_current(root,scope)
    blocking={"EXECUTION_CONTRACT_FAILED","UNVERIFIED_CLAIMS","UNDISCLOSED_TRIALS",
              "INCOMPLETE_TRIALS","TRAINING_ANOMALY"}
    issues=sorted(blocking & set(bundle["alerts"]))
    return dict(status="fail" if issues else "warn" if bundle["alerts"] else "pass",
                failures=issues,detail=" | ".join(bundle["alerts"]) or "frozen facts",
                bundle_sha256=bundle["bundle_sha256"])


def enabled(root):
    path=root/".atlas-autopilot/BENCHMARK_ANCHOR.json"
    if not path.is_file():
        return False
    plan=loads(local(root,path).read_bytes()).get("plan")
    return isinstance(plan,dict) and policy.classified(plan)


def brief(scope,target,revision,bundle_sha256):
    header=f"target={target} scope={scope} revision={revision}\n" if target else ""
    shape=json.dumps(protocol.template(bundle_sha256),ensure_ascii=False,separators=(",",":"))
    return (header+"cold_bundle="+bundle_sha256+"\n"
            "独立复核。只读 "+protocol.FILE+"。只判断证据能否支持结论，创新性由研究者另行判断。"
            "先列三项独立的否决理由，逐项写明证据指针、理由和证伪检验，"
            "再给综合判断。fact_pointer 使用 /L0 到 /L4 下的 JSON Pointer。每项 disposition 选 "
            "refuted、supported 或 open。存在 supported 时判 FAIL，其余有 open 时判 UNVERIFIED，"
            "三项均有反证时才可判 PASS。排除质疑须指向已观测的单个值，不能使用整个段落或缺失值。"
            "仅按以下顺序回复完整 JSON。\n"+shape)


def response(receipt):
    """Transport envelopes may summarize the same vote but cannot override the full response."""
    request=str(receipt.get("brief") or receipt.get("prompt") or "")
    markers=[s.split("=",1)[1] for s in request.split() if s.startswith("cold_bundle=")]
    if not markers:
        return None
    require(len(markers)==1 and re.fullmatch(r"[a-f0-9]{64}",markers[0]),"ambiguous cold target")
    payloads=[]
    sub=receipt.get("receipt") or {}
    for candidate in (sub.get("summary"),*[receipt.get(k) for k in
                      ("reply_full","reply_summary","result","final_message","output","summary")]):
        if isinstance(candidate,str) and candidate.strip().startswith("{"):
            candidate=loads(candidate)
        if isinstance(candidate,dict) and candidate.get("schema")==protocol.REVIEW:
            protocol.review(candidate)
            require(candidate["bundle_sha256"]==markers[0],"reviewed different cold material")
            payloads.append(candidate)
    require(payloads and all(r==payloads[0] for r in payloads),"missing or conflicting cold review")
    return payloads[0]


def validate_bound(root,receipt,scope,target,revision):
    if not enabled(root):
        require(response(receipt) is None,"legacy review requires the original vote format")
        return
    bundle=read_current(root,scope)
    request=str(receipt.get("brief") or receipt.get("prompt") or "").strip()
    require(request==brief(scope,target,revision,bundle["bundle_sha256"]), "changed cold review brief")
    require(receipt.get("pre_row_count")==0 or receipt.get("pre_total_rows")==0,
            "missing independent zero-context attestation")
    outcome=protocol.review(response(receipt),bundle)
    require(outcome["verdict"]=="PASS","open cold review findings")
