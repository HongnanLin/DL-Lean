"""Compatibility templates for the Atlas comparison protocol."""
from pathlib import Path
from .core.protocol import (
    SCHEMA, PROFILE, FIELDS, ROLES, PRIVATE, require, filled, work_key, number, excerpt,
    validate_basics, validate_profiles, anchor_template, validate_anchor, sources,
)
from . import evidence as ev


def template():
    profiles=dict.fromkeys(FIELDS,"")
    def row(role):
        return dict(id="",work_id="",role=role,panel="primary",reason="",main=True,relation="same_task",
                    matched=False,track="reported",citation="",publication="",location="",
                    observed=dict.fromkeys(PROFILE,""),reported_value=None,source_precision=None,
                    excerpt=dict(file="",line=None,quote=""))
    from . import obligations
    profiles["anchor"] = anchor_template()
    profiles["verification"] = obligations.template()
    return dict(schema=SCHEMA,task="",task_type="",protocol="",cutoff="",search="",panels={"primary":profiles},
                neighbors=[row("published_strong"),row("minimal")])



def upgrade_template(project):
    """Read-only draft. Preserve the complete prior work list and never infer missing evidence."""
    import copy
    from . import obligations
    root = Path(project).resolve()
    entry = ev._history(root)[0]
    old = entry["plan"]
    plan = copy.deepcopy(old)
    blank = template()
    plan["schema"] = SCHEMA
    if not plan.get("panels"):
        plan["panels"] = blank["panels"]
    for panel in plan["panels"].values():
        def fill_draft(target, fields):
            for name,value in fields.items():
                if name not in target:
                    target[name]=copy.deepcopy(value)
                elif isinstance(value,dict) and isinstance(target[name],dict):
                    fill_draft(target[name],value)
        fill_draft(panel.setdefault("anchor",{}),anchor_template())
        profile=panel.setdefault("verification",{})
        fill_draft(profile,obligations.template(*(profile.get(field,"") for field in ("method","scorer","parser"))))
    for item in plan["neighbors"]:
        if not (item["main"] or item["matched"]):
            continue
        item.setdefault("panel","primary" if "primary" in plan["panels"] else "")
        item.setdefault("work_id","")
        item.setdefault("observed",dict.fromkeys(PROFILE,""))
        if item["track"]=="reported":
            for key in ("publication","location","source_precision","reported_value","excerpt"):
                item.setdefault(key,copy.deepcopy(blank["neighbors"][0][key]))
        if item["track"]=="controlled":
            item.setdefault("cross_architecture",None)
            for key in ("control_reason","fidelity_id"):
                item.setdefault(key,"")
            if item["main"] and item["panel"] in plan["panels"]:
                plan["panels"][item["panel"]]["verification"].setdefault("controls",{}).setdefault(item["id"],"")
    return plan
