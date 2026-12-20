"""Minimal explicit recipe -> existing frozen, single-source evaluation and evidence APIs."""
from __future__ import annotations

import re

from ...core import ledger
from ...core.documents import loads
from ...core.integrity import atomic, directory_lock, digest, local, require
from ...core.receipt_sdk import hashes
from ...engines import l3_sealed as vault
from ...engines.l2_single import read
from ... import comparison_protocol as protocol
from . import evidence as ev, obligations, truth_check


def _excerpt(root, path, line):
    require(type(line) is int and line >= 1, "invalid citation line")
    source = local(root, path)
    require(source.stat().st_size <= 32*1024*1024, "source too large")
    with source.open(encoding="utf8") as stream:
        text = next((s.rstrip("\r\n") for i,s in enumerate(stream,1) if i==line),None)
    require(text and text.strip(), "missing source row")
    return dict(file=path, line=line, quote=text)


def minimal_plan(root, recipe, predictions):
    """No guessed weights, labels, competitor scores, sources or agreement."""
    info = ("task","protocol","cutoff","search")
    extra = {"publication","table","source","header_line","matched","development","panel",
             "evaluator_path","unit_key","scorer","arena_class",*protocol.ROLES}
    require(set(recipe) - {"novelty","official","shortcut","execution_contract"} == set(info) | set(protocol.FIELDS) | extra, "incomplete or unknown recipe fields")
    require(recipe["matched"] is True, "confirm a single matched protocol")
    require(recipe["scorer"] in ("exact","mean") and recipe["arena_class"] in
            ("synthetic_or_dev","official_hard"), "unsupported scoring or arena class")
    from . import policy
    plan = policy.upgrade(protocol.template())
    if "novelty" in recipe:
        plan["novelty"] = recipe["novelty"]
    plan.update({k:recipe[k] for k in info}, task_type="deterministic")
    panel = plan["panels"]["primary"]
    panel.update({k:recipe[k] for k in protocol.FIELDS}, arena_class=recipe["arena_class"])
    panel.update({k:recipe[k] for k in ("official","shortcut","execution_contract") if k in recipe})
    policy.validate(plan)
    title, table = recipe["publication"], recipe["table"]
    path = recipe["source"]
    panel["anchor"].update(publication=title,table=table,checkpoint_id=panel["backbone"],
                           excerpt=_excerpt(root,path,recipe["header_line"]))
    panel["verification"].update(method="evaluation",scorer=recipe["scorer"],parser="native",mechanism=False,
                                 development=recipe["development"],panel=recipe["panel"],
                                 evaluator=recipe["evaluator_path"],predictions=predictions,unit_key=recipe["unit_key"])
    used = {recipe["header_line"]}
    for row in plan["neighbors"]:
        r = recipe[row["role"]]
        require(type(r) is dict and set(r)=={"id","work_id","line","reason"} and r["line"] not in used,
                "one explicit reference row per role")
        used.add(r["line"])
        source = _excerpt(root,path,r["line"])
        # Require one labelled scalar, not whichever number happens to be last in a table.
        found = re.fullmatch(re.escape(r["id"]) + r"[\s,|]+(-?\d+(?:\.\d+)?)",source["quote"].strip())
        require(found, "use one method identifier and one literal score per source row")
        number = found[1]
        row.update(id=r["id"], work_id=r["work_id"], reason=r["reason"], publication=title,
                   location=f"{table}, row {r['id']}", citation=f"{title}, {r['id']}",
                   source_precision=len(number.partition(".")[2]), reported_value=float(number), excerpt=source,
                   observed={k:panel[k] for k in protocol.PROFILE}, matched=True)
    protocol.validate_basics(plan)
    protocol.validate_anchor(plan, "primary")
    protocol.sources(root, plan)
    obligations.validate(panel, [])
    return plan


def prepare(root, recipe, predictions):
    plan = minimal_plan(root, recipe, predictions)
    base = root / ".atlas-autopilot"
    require(not base.is_symlink(), "indirect metadata")
    # Never mix a new recipe with legacy evidence or rewrite a sealed panel.
    for name in ("RESULTS_BOARD.json","BENCHMARK_ANCHOR.json","EVAL_LOCK.json","SEALED_TEST_VAULT.json",
                 "EVAL_ATTEMPT.json","DL_LEAN_CERTIFICATES.json","receipt-plan.json"):
        require(not (base/name).exists() and not (base/name).is_symlink(), "existing evidence: use its frozen plan")
    if "shortcut" in plan["panels"]["primary"]:
        path=root/"shortcut_report.json"
        require(predictions!=path.name and not path.exists() and not path.is_symlink(),"reserved shortcut output")
    v = plan["panels"]["primary"]["verification"]
    hashes(root, (v["panel"],v["development"],v["evaluator"]))
    return plan


def begin(root, plan, baseline):
    base = root/".atlas-autopilot"
    base.mkdir(mode=0o700, exist_ok=True)
    panel = plan["panels"]["primary"]
    v = panel["verification"]
    inputs = (v["panel"],v["development"],v["evaluator"])
    pins = hashes(root, inputs)
    references = hashes(root, [baseline]) if baseline else {}
    require(not baseline or baseline not in inputs, "comparison must be a separate prediction file")
    source = base/"receipt-plan.json"
    atomic(source, plan)
    revision = ev.freeze(root, source)["sha256"]
    atomic(base/"EVAL_LOCK.json", dict(schema="atlas.autopilot-evallock@1",files=pins))
    checks = [("split_audit", [v["development"],v["panel"]]), ("eval_mutate",[v["evaluator"]])]
    for name, files in checks:
        require(truth_check.certify(root, name, files)["certified"], "failed input check: " + name)
    vault.sealed_test_register(root,"primary",root/v["panel"])
    ticket = ledger.begin_trial(root,panel_sha256=pins[v["panel"]],config=plan)
    state = dict(benchmark_revision=revision, locked=pins, comparison=references, status="running",
                 trial_id=ticket["trial_id"], panel_sha256=ticket["panel_sha256"], trial_start_sha256=ticket["sha256"])
    try:
        atomic(base/"EVAL_ATTEMPT.json", state)
        require(vault.sealed_test_access(root,"primary","evaluation")["status"]=="pass", "panel already used")
    except BaseException:
        failed(root,state)
        raise
    return state


def _stable(root, state):
    base = root/".atlas-autopilot"
    require(ev._history(root)[1]==state["benchmark_revision"] and
            hashes(root,state["locked"])==state["locked"] and
            hashes(root,state["comparison"])==state["comparison"], "input changed during evaluation")
    lock = loads(local(root,base/"EVAL_LOCK.json").read_bytes())
    require(lock["files"]==state["locked"],"evaluation lock replaced")
    obs = vault.sealed_test_status(root)
    require(obs["status"]!="fail" and obs["splits"]=={"primary":{"access_count":1,"sha256_intact":True}},
            "invalid evaluation history")


def finish(root, plan, state, baseline):
    _stable(root,state)
    panel = plan["panels"]["primary"]
    v = panel["verification"]
    files = [v["panel"],v["predictions"]]
    pins = hashes(root, files)
    result = truth_check.certify(root,"single_"+v["scorer"],files)
    require(result["certified"], "cannot certify incomplete evaluation")
    proof = loads(local(root,result["evidence_file"]).read_bytes())
    items = list(read(local(root,v["panel"])).values())
    unit = v["unit_key"]
    clusters = obligations._independent(items,unit,panel)
    scale = 100 if panel["unit"]=="percent" else 1
    details = {}
    if baseline:
        pair = ev.recompute("paired_"+v["scorer"],[local(root,x) for x in (*files,baseline)])
        details.update(counts=pair["counts"], zero_degradation_audit=pair["zero_degradation_audit"],
                       paired_baseline_sha256=state["comparison"][baseline])
    if "shortcut" in panel:
        from . import policy
        report=policy.shortcuts(root,panel)
        path=root/"shortcut_report.json"
        require(not path.exists() and not path.is_symlink(),"shortcut report exists")
        atomic(path,report)
        details.update(shortcut_sha256=digest(path),alerts=report["alerts"])
    ci = obligations.board_ci(root,panel)["fields"]
    require(pins==hashes(root,files),"predictions changed before receipt")
    return dict(schema="dl-lean.run-receipt@1",verified=False,arena_class=panel["arena_class"],
                watermark="[DEV_ONLY]" if panel["arena_class"]=="synthetic_or_dev" else "",
                benchmark_revision=state["benchmark_revision"],inputs=pins,
                trial_id=state["trial_id"],trial_start_sha256=state["trial_start_sha256"],
                n=proof["n"],denominator=proof["denominator"],unanswered=proof.get("invalid"),
                score=proof["ours"]*scale,unit=panel["unit"],cluster_key=unit,n_clusters=clusters,
                eval_panel_id=panel["eval_panel_id"],protocol_fingerprint=panel["protocol_fingerprint"],
                backbone_id=panel["backbone"],metric_name=panel["metric_name"],direction=panel["direction"],
                interval=ci, **details)


def publish(root,state,receipt):
    base = root/".atlas-autopilot"
    with directory_lock(base,writer=True):
        _stable(root,state)
        board = base/"RESULTS_BOARD.json"
        require(not board.exists() and not board.is_symlink(),"refusing to overwrite a result")
        require(hashes(root, receipt["inputs"])==receipt["inputs"], "predictions changed during commit")
        source = local(root,"run_receipt.json")
        require(loads(source.read_bytes()) == receipt,"receipt changed")
        arm = {k:receipt[k] for k in ("score","backbone_id","eval_panel_id","protocol_fingerprint",
                                      "metric_name","direction","watermark","arena_class")}
        arm.update(role="candidate",arm_id="candidate",track="dev" if receipt["watermark"] else "main",
                   metric_source="run_receipt.json#score",artifact_sha256=digest(source),
                   n_samples=receipt["n"], evidence_paths=list(receipt["inputs"]), **receipt["interval"])
        ev.metric(root,arm)
        atomic(board, dict(arms=[arm]))
        trial = ledger.finish_trial(root,state["trial_id"],exit_code=0,metric=receipt["score"])
        atomic(base/"EVAL_ATTEMPT.json",dict(state,status="completed",receipt_sha256=digest(source),
                                              trial_end_sha256=trial["sha256"]))


def failed(root,state):
    base = root/".atlas-autopilot"
    with directory_lock(base,writer=True):
        try:
            trial = ledger.summary(root,state["panel_sha256"],trial_id=state["trial_id"])["trial"]
            if trial["event"]=="start":
                ledger.finish_trial(root,state["trial_id"],exit_code=1)
        finally:
            atomic(base/"EVAL_ATTEMPT.json",dict(state,status="failed"))
