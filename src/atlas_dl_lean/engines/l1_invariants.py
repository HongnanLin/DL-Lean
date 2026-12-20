"""Evaluate explicitly grouped observations. Never infer a missing value or use a prior verdict."""
from __future__ import annotations

from collections import defaultdict
import json

from ..core.integrity import require, typed
from ..core.protocol import filled


def _result(relation, failures=(), *, missing=None):
    return dict(status="fail" if failures else "warn" if missing else "pass", relation=relation,
                failures=list(failures), incomplete=missing, verified=False)


def _freeze(value):
    return json.dumps(value,allow_nan=False,sort_keys=True,separators=(",",":"))


def check_observations(contract, observations):
    relation=contract["relation"]
    require(isinstance(observations,list) and observations, "need non-empty measurements")
    if relation == "requires":
        key, need = contract["condition"],contract["required"]
        require(filled(key) and filled(need) and key != need and all(filled(x) for x in observations),
                "need distinct named events")
        pending = 0
        triggered = False
        for item in observations:
            if item==key:
                pending+=1
                triggered=True
            elif item==need and pending:
                pending-=1
        if not triggered:
            return _result(relation,missing="condition not triggered")
        valid = not pending
    elif relation in ("consistent","distinct"):
        require(len(observations)>=2,"need at least two values")
        values=set(map(_freeze,observations))
        valid=len(values)==(1 if relation=="consistent" else len(observations))
    elif relation=="bound":
        lower,upper=contract.get("minimum"),contract.get("maximum")
        require((typed(lower) or lower is None) and (typed(upper) or upper is None) and
                (lower is not None or upper is not None)
                and (lower is None or upper is None or lower<=upper),"invalid bound")
        valid=all(typed(x) and (lower is None or lower<=x) and (upper is None or x<=upper)
                  for x in observations)
    else:
        raise ValueError("unsupported invariant")
    return _result(relation,() if valid else [relation+" invariant violated"])


def _value(event, key):
    if "attributes."+key in event:
        return event["attributes."+key]
    return event["attributes"][key]


def _call(param):
    return param.get("api_full_name") or param.get("api_name")


def _field(event, kind):
    if _call(kind):
        return event.get("function")==_call(kind) and "(post)" not in str(event.get("type"))
    if not (kind.get("var_type") or kind.get("var_name")):
        return False
    if any(k in kind and event.get(k)!=kind[k] for k in ("var_type","var_name")):
        return False
    key=kind.get("attr_name")
    return not key or ("attributes."+key in event or key in event.get("attributes",{}))


def _scope(event):
    return (event.get("process_id"),event.get("thread_id"))


def _calls(name, params, events):
    require(len(params)>=2 and _call(params[0]),"invalid call relation")
    tested,failures=0,[]
    by_worker=defaultdict(list)
    for e in events:
        by_worker[_scope(e)].append(e)
    for group in by_worker.values():
        if all(typed(e.get("time")) for e in group):
            group.sort(key=lambda e:e["time"])
        for a,b in zip(params,params[1:]):
            for i,event in enumerate(group):
                if name=="FunctionCoverRelation":
                    if not _field(event,b):
                        continue
                    valid=any(_field(p,a) for p in group[:i])
                else:
                    if not _field(event,a):
                        continue
                    following=group[i+1:]
                    if name=="APIContainRelation":
                        ident=event.get("func_call_id")
                        stop=next((j for j,x in enumerate(following) if "(post)" in str(x.get("type"))
                                   and x.get("function")==event.get("function")
                                   and x.get("func_call_id")==ident),len(following))
                        following=following[:stop]
                    valid=any(_field(p,b) for p in following)
                tested+=1
                if not valid:
                    failures.append("required event absent from supplied witness interval")
    return _result(name,failures,missing=None if tested else "no trigger in supplied interval")


def _unwrap(value):
    if isinstance(value,dict) and len(value)==1:
        return next(iter(value.values()))
    return value


def _argument(events, param):
    for event in events:
        if event.get("function") != _call(param):
            continue
        try:
            if param["is_input"]:
                value=(event.get("kwargs") or {}).get(param.get("name"))
                if value is None:
                    value=event["args"][str(param["index"])]
            else:
                value=event.get("return_values")
                if value is None:
                    continue
                if isinstance(value,list):
                    value=value[param.get("index") or 0]
                elif isinstance(value,dict) and str(param.get("index")) in value:
                    value=value[str(param["index"])]
            value=_unwrap(value)
            for step in param.get("additional_path") or []:
                value=value[step]
            if typed(value):
                return value
        except (KeyError,TypeError,IndexError):
            continue
    return None


def replay_witness(witness):
    """Test the supplied relation on a pre-grouped, closed witness slice only.

    Upstream selection of a comparison group, applicability conditions and
    completeness of a distributed trace are outside this local replay.
    """
    name,params,events=(witness[k] for k in ("relation","params","events"))
    require(type(params) is list and params and type(events) is list and events and
            all(type(x) is dict for x in params+events),"invalid trace fragment")
    if name=="ConsistencyRelation":
        if len(events)<2 or any(not p.get("attr_name") for p in params):
            return _result(name,missing="missing attribute group")
        values=[]
        for i,event in enumerate(events):
            rule=params[i%len(params)]
            if rule.get("var_type") and rule["var_type"]!=event.get("var_type"):
                return _result(name,missing="noncomparable variable types")
            try:
                values.append(_value(event,rule["attr_name"]))
            except KeyError:
                return _result(name,missing="missing observed attribute")
        return dict(check_observations({"relation":"consistent"},values),relation=name)
    if name in ("APIContainRelation","FunctionCoverRelation","FunctionLeadRelation"):
        return _calls(name,params,events)
    if name=="DistinctArgumentRelation":
        grouped=defaultdict(list)
        for e in events:
            if _field(e,params[0]) and e.get("args") is not None:
                grouped[e.get("meta_vars.step")].append(e["args"])
        tested=[check_observations({"relation":"distinct"},args)
                for args in grouped.values() if len(args)>1]
        return _result(name,[f for r in tested for f in r["failures"]],
                       missing=None if tested else "no comparable argument vectors")
    if name=="ThresholdRelation":
        fields=[p for p in params if "is_input" in p]
        maximum=next((_argument(events,p) for p in fields if p["is_input"]),None)
        actual=next((_argument(events,p) for p in fields if not p["is_input"]),None)
        if maximum is None or actual is None:
            return _result(name,missing="missing input bound or observed output")
        return dict(check_observations(dict(relation="bound",maximum=maximum),[actual]),relation=name)
    return _result(name,missing="unsupported relation")
