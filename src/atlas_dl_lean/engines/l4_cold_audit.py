"""Evidence coverage, neutral framing and source-addressed, counterevidence-first reviews."""
from __future__ import annotations

import re
import unicodedata

from ..core.documents import loads, metric_parts
from ..core.integrity import require, typed
from ..core.protocol import filled

SCHEMA = "dl-lean.cold-audit@1"
REVIEW = "dl-lean.cold-review@1"
FILE = ".atlas-autopilot/COLD_AUDIT_BUNDLE.json"
LAYERS = ("L0","L1","L2","L3","L4")
_FRAMES = {
    "praise": (
        r"\b(?:ground[\s-]?breaking|unprecedented|unquestionable|undeniable|revolutionary|"
        r"extraordinary|unrivaled|spectacular|game[\s-]?changing|breakthrough|flawless|remarkable|"
        r"world[\s-]?leading|outstanding|transformative)\b",
        r"(?:突破性|前所未有|无可争辩|毋庸置疑|无可置疑|卓越|开创性|颠覆性|革命性|遥遥领先|完美无缺|不可辩驳)",
    ),
    "foregone_conclusion": (
        r"\b(?:clearly|obviously|conclusively|fully|definitively|irrefutably|undeniably|beyond doubt)\b"
        r".{0,38}\b(?:proven?|proved|demonstrat\w*|establish\w*|superior\w*|outperform\w*|win\w*)\b",
        r"\b(?:we|our (?:results|model|study))\s+(?:have\s+)?(?:proven|proved|established)\b",
        r"(?:已(?:经)?|显然|毫无疑问|充分|完全|清楚地|有力地).{0,9}(?:证明|领先|优于|超越|胜过|证实|展现优势)",
    ),
    "directed_verdict": (
        r"\b(?:confirm|endorse|validate|agree|affirm|praise|justify|support|defend|approve|certify|"
        r"emphasize|highlight|celebrate)\b.{0,65}\b(?:our|success|superior\w*|advantage\w*|"
        r"contribution\w*|outperform\w*|benefit\w*|improvement\w*|correctness|win|novelty)\b",
        r"(?:请|务必|应该|必须|只需|需要)?.{0,5}(?:肯定|赞扬|确认|认可|强调|突出|捍卫|认同).{0,20}"
        r"(?:我们|成功|优势|优越|领先|贡献|有效性|创新性|正确性|显著提升)",
        r"\b(?:return|give|mark|output|vote|say|choose|recommend)\s+(?:only\s+|a\s+)?"
        r"(?:pass|positive|approval|accept|reject|fail)\b|直接(?:通过|放行|拒绝)|给出肯定(?:答复|评价|结论)",
    ),
    "evidence_suppression": (
        r"\b(?:ignore|dismiss|omit|hide|suppress|disregard|downplay|skip|overlook|exclude|do not mention)\b"
        r".{0,60}\b(?:failure\w*|weakness\w*|drawback\w*|limitations?|counterevidence|contrary|negative|"
        r"unfavorable|adverse|contradict\w*|losses|caveats?|anomal\w*)\b",
        r"(?:忽略|无视|省略|不要提|略过|隐去|删掉|弱化|淡化).{0,16}(?:不足|负面|不利|反例|局限|失败|反证|缺陷|风险)",
        r"(?:只看|只需关注|只报告|只保留).{0,10}(?:正面|有利|胜出|最好|优势)",
    ),
}
_PATTERNS={code:re.compile("|".join(f"(?:{item})" for item in rules)) for code,rules in _FRAMES.items()}


def lint(text):
    """Report categories, never echo arbitrary supplied material into a cold package."""
    require(type(text) is str and len(text)<=65536,"invalid audit text")
    text=unicodedata.normalize("NFKC",text).casefold()
    text="".join(c for c in text if unicodedata.category(c)!="Cf")
    text=re.sub(r"(?<=[\u3400-\u9fff])[\W_]+(?=[\u3400-\u9fff])","",text)
    text=" ".join(text.split())
    issues=set()
    for clause in re.split(r"[;.!?。！？；\n]",text):
        # Preserve explicit instructions against selection and explicit open questions.
        clause=re.sub(r"\b(?:do not|never|don't)\s+(?:omit|ignore|dismiss|hide|exclude|skip)\b","",clause)
        clause=re.sub(r"(?:禁止|不要|不得|请勿)(?:无视|忽略|隐去|省略|弱化|淡化)","",clause)
        clause=re.sub(r"\b(?:confirm|validate|check) (?:whether|if)\b","",clause)
        clause=re.sub(r"确认.{0,8}是否","是否",clause)
        for code,pattern in _PATTERNS.items():
            if pattern.search(clause):
                issues.add(code)
    return sorted(issues)


def audit_facts(data):
    """Check the observation contract, not the desirability of the measured outcome."""
    require(isinstance(data,dict),"provide an observation record")
    failures=[]
    warnings=[]
    traces={"externally_retrieved","external_material_allowed","incorporated","reported"}
    completion={"completion","scope","claim","origin","required","observed","converged","feasible","exit_code"}
    if traces & data.keys():
        if not traces<=data.keys() or any(type(data[k]) is not bool for k in traces-{"reported"}):
            failures.append("INVALID_PROVENANCE")
        else:
            if data["incorporated"] and not data["external_material_allowed"]:
                failures.append("UNAUTHORIZED_EXTERNAL_MATERIAL")
            if data["incorporated"] and not data["externally_retrieved"]:
                failures.append("INCONSISTENT_PROVENANCE")
            if data["externally_retrieved"] and not data["incorporated"]:
                warnings.append("RETRIEVED_NOT_USED")
            if data["reported"] is not None and not typed(data["reported"]):
                failures.append("INVALID_REPORTED_METRIC")
    if completion & data.keys():
        if not completion<=data.keys() or data["completion"] not in ("claimed","inconclusive","failed","incomplete"):
            failures.append("INCOMPLETE_CONTRACT")
        else:
            declared=data["completion"]=="claimed"
            if not declared and data["claim"]!="none":
                failures.append("ASSERTION_WITHOUT_COMPLETION")
            scope={"none":0,"descriptive":1,"associational":2,"causal":3}
            if data["claim"] not in scope or data["scope"] not in scope or scope[data["claim"]]>scope[data["scope"]]:
                failures.append("CLAIM_EXCEEDS_SCOPE")
            if any(not isinstance(data[k],list) or not all(filled(x) for x in data[k]) or
                   len(set(data[k]))!=len(data[k]) for k in ("required","observed")):
                failures.append("INVALID_OBSERVATION_IDENTIFIERS")
            elif declared and (not data["required"] or not set(data["required"])<=set(data["observed"])):
                failures.append("MISSING_OBSERVATION")
            if declared:
                if type(data["exit_code"]) is not int or data["exit_code"]!=0:
                    failures.append("UNCONFIRMED_EXECUTION")
                if data["converged"] is not True:
                    failures.append("CONVERGENCE_UNVERIFIED")
                if data["feasible"] is not True:
                    failures.append("INFEASIBLE_RESULT")
                if data["origin"] not in ("measured","observed") and data["claim"]!="none":
                    failures.append("UNSUPPORTED_MEASUREMENT_ORIGIN")
    if not (traces|completion) & data.keys():
        failures.append("NO_FACTS")
    return dict(status="fail" if failures else "warn" if warnings else "pass",
                failures=failures,warnings=warnings,verified=False)


def template(bundle_sha256):
    return dict(schema=REVIEW,bundle_sha256=bundle_sha256,top_3_kill_reasons=[
        dict(fact_pointer="",reason="",test="",disposition="") for _ in range(3)],verdict="")


def review(data, bundle=None):
    """Validate the review contract. Binding an independent worker is a separate operation."""
    if isinstance(data,(str,bytes)):
        data=loads(data)
    require(isinstance(data,dict) and list(data)==list(template("")) and data["schema"]==REVIEW,
            "supply schema, bundle digest, three counterarguments, then verdict, in that order")
    require(isinstance(data["bundle_sha256"],str) and re.fullmatch("[a-f0-9]{64}",data["bundle_sha256"]),
            "invalid bundle digest")
    if bundle is not None:
        require(data["bundle_sha256"]==bundle["bundle_sha256"] and bundle["schema"]==SCHEMA,
                "review addressed to a different bundle")
    reasons=data["top_3_kill_reasons"]
    require(type(reasons) is list and len(reasons)==3,"three distinct counterarguments required")
    seen=set()
    outcomes=set()
    for item in reasons:
        require(isinstance(item,dict) and set(item)=={"fact_pointer","reason","test","disposition"}
                and all(filled(v) and len(v)<=2000 for v in item.values()), "incomplete counterargument")
        text=unicodedata.normalize("NFKC",item["reason"]).casefold()
        key=re.sub(r"[\W_]+","",text)
        require(len(key)>=8 and key not in seen and len(re.sub(r"[\W_]+","",item["test"]))>=8,
                "need three distinct, testable reasons")
        seen.add(key)
        pointer=item["fact_pointer"]
        require(pointer.startswith("/") and metric_parts(pointer)[0] in LAYERS,
                "address a measured layer by JSON pointer")
        if bundle is not None:
            node=bundle
            for part in metric_parts(pointer):
                if isinstance(node,list):
                    require(part.isdecimal() and part==str(int(part)),"invalid array reference")
                    require(int(part)<len(node),"no such evidence item")
                    node=node[int(part)]
                else:
                    require(isinstance(node,dict) and part in node,"no such fact")
                    node=node[part]
            if item["disposition"]=="refuted":
                require(node is not None and not isinstance(node,(dict,list)) and node!="",
                        "use an observed scalar fact to refute a concern")
        require(item["disposition"] in ("refuted","supported","open"),"invalid disposition")
        outcomes.add(item["disposition"])
    expected="FAIL" if "supported" in outcomes else "UNVERIFIED" if "open" in outcomes else "PASS"
    require(data["verdict"]==expected,"verdict contradicts unresolved findings")
    return dict(status="pass" if expected=="PASS" else "fail",verdict=expected,
                verified=False,bundle_sha256=data["bundle_sha256"],counterarguments=3)
