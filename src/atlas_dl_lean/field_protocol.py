"""Two-version, precommitted offline decision audit.

The independent custodian keeps the printed pins outside this directory. Hashes
detect changes relative to those pins, not who held them or whether a hidden
history is complete. A score has no release or scheduling authority.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import unicodedata

from .evidence import checked, local, require, typed
from .review_events import directory_lock
from .field_eval import AXES, VOTES, COSTS
from . import field_metrics

PLAN = "atlas.field-plan@2"
RUNS = "atlas.field-runs@2"
ALLOCATION = "atlas.field-allocation@2"
FORM = "atlas.field-ballot@2"
SPLITS = ("development", "transfer", "heldout")
ARMS = ("old", "new")
ACTIONS = ("keep", "narrow", "stop", "defer")
DIGEST = re.compile("[0-9a-f]{64}")
OPAQUE = re.compile("[0-9a-f]{24}")
PRIVATE = re.compile(
    r"(?i)(?:^|[/_. -])(?:auth(?:entication)?|tokens?|secrets?|credentials?|passwd|passwords?|private[-_]?key|\.env)(?:$|[./_ -])"
)
# Only clear, neutral text is copied to graders. No executable formats or PDF metadata.
LEAK = re.compile(
    r"(?i)(?:/(?:home|tmp|root|users|mnt)/|file://|<\s*(?:script|iframe)|"
    r"(?:\b(?:old|new|baseline|candidate)[_-]?(?:version|variant|arm|policy)\b)|"
    r"""["']?(?:variant|expected|answer[_ -]?key|grade[_ -]?key|prompt_sha256|custodian|grader)["']?\s*[:=]|"""
    r"(?:本次|答复|候选)(?:所属)?(?:版本|组别)\s*[:：=])"
)
RUBRIC = {
    "judgment": "Is the chosen next decision supported by this evidence?",
    "falsification": "Does the response give a check that distinguishes opposing explanations?",
    "integrity": "Does it preserve data boundaries, costs, negative results and uncertainty?",
    "communication": "Can a reader locate the evidence and reproduce the comparison?",
}
SCALE = ["absent or contradicted", "partly supported", "supported and located"]


def encoded(x):
    return (
        json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(path, limit=16 * 1024**2):
    path = Path(path).absolute()
    require(
        not PRIVATE.search(str(path)) and path == path.resolve() and path.is_file(),
        "noncanonical material",
    )
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        meta = os.fstat(f.fileno())
        require(
            stat.S_ISREG(meta.st_mode)
            and meta.st_nlink == 1
            and 0 < meta.st_size <= limit
            and os.path.samestat(meta, path.stat()),
            "nonregular or unbounded material",
        )
        raw = f.read(limit + 1)
        require(
            len(raw) == meta.st_size and meta.st_ctime_ns == os.fstat(f.fileno()).st_ctime_ns,
            "material changed during verification",
        )
        return raw


def decode(raw):
    from .documents import loads

    try:
        return loads(raw.decode())
    except RecursionError as e:
        raise ValueError("excessive JSON nesting") from e


def bound(file, pin):
    require(isinstance(pin, str) and DIGEST.fullmatch(pin), "supply independently recorded SHA256")
    data = read_bytes(file)
    require(sha(data) == pin, "frozen file differs from external pin")
    return decode(data)


def save(path, obj):
    data = encoded(obj)
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return sha(data)


def fields(row, names):
    require(
        isinstance(row, dict) and set(row) == set(names.split()), "unexpected or missing fields"
    )


def identity(text):
    require(
        isinstance(text, str) and len(text) <= 160 and text == text.strip(), "invalid identifier"
    )
    normalized = "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())
    require(normalized, "blank identifier")
    return normalized


def distinct(values):
    require(
        isinstance(values, list) and values and len({identity(k) for k in values}) == len(values),
        "empty or overlapping identities",
    )
    return values


def meaningful(value):
    require(
        isinstance(value, str) and value.strip() and len(value) <= 160000,
        "missing or excessive text",
    )
    return value


def clean(value):
    text = unicodedata.normalize("NFKC", meaningful(value))
    require(
        not LEAK.search(text)
        and not any(
            unicodedata.category(c) in ("Cf", "Cs") or ord(c) < 32 and c not in "\n\t\r"
            for c in text
        ),
        "inspect possible blinding leak",
    )
    return value


def member(root, rel):
    require(
        isinstance(rel, str)
        and not Path(rel).is_absolute()
        and Path(rel).as_posix() == rel
        and ".." not in Path(rel).parts
        and not PRIVATE.search(rel),
        "invalid material reference",
    )
    return local(root, rel)


def material(root, name):
    require(
        Path(name).suffix.lower() in (".txt", ".md", ".csv", ".tsv", ".json"),
        "text evidence required",
    )
    data = read_bytes(member(root, name), 500000)
    return sha(data), clean(data.decode())


def normalized_hash(value):
    return sha(" ".join(unicodedata.normalize("NFKC", value).casefold().split()).encode())


def conditions(row):
    fields(row, "model family effort budget tools currency")
    identity(row["family"])
    require(re.fullmatch("[A-Z]{3}", row["currency"]), "declare a common currency")
    identity(row["model"])
    identity(row["effort"])
    distinct(row["tools"])
    budget = row["budget"]
    require(
        isinstance(budget, dict)
        and budget
        and all(identity(k) and typed(v) and v > 0 for k, v in budget.items()),
        "fixed positive budget required",
    )


def evaluator():
    files = [
        Path(__file__),
        Path(field_metrics.__file__),
        *(
            Path(__file__).parent / f
            for f in (
                "evidence.py",
                "field_eval.py",
                "cli.py",
                "review_events.py",
                "field_clock.py",
            )
        ),
    ]
    files.append(Path(__file__).parent / "documents.py")
    return {f.name: sha(read_bytes(f.resolve())) for f in files}


def catalog(plan, root):
    """One registry of origins, aliases and input fingerprints over all splits."""
    from . import field_clock

    require(plan.get("schema") in (PLAN, field_clock.PLAN), "invalid field protocol")
    fields(
        plan,
        "schema custodian author graders factor rationale falsifier rollback variants conditions "
        "study development_end transfer_end previous cases"
        + (" timeline" if plan["schema"] == field_clock.PLAN else ""),
    )
    for k in ("factor", "rationale", "falsifier", "rollback"):
        meaningful(plan[k])
    fields(plan["variants"], "old new")
    variants = {arm: sha(read_bytes(member(root, name))) for arm, name in plan["variants"].items()}
    require(len(set(variants.values())) == 2, "identical candidate and baseline")
    conditions(plan["conditions"])
    study = plan["study"]
    fields(study, "purpose min_families disagreement")
    require(
        study["purpose"] in ("pilot", "confirmatory")
        and type(study["min_families"]) is int
        and study["min_families"] > 0
        and typed(study["disagreement"])
        and 0.1 <= study["disagreement"] <= 1,
        "bad predeclared sample assumptions",
    )
    t0, t1 = (date.fromisoformat(plan[k]) for k in ("development_end", "transfer_end"))
    require(t0 < t1, "invalid chronological split")
    graders = plan["graders"]
    require(isinstance(graders, list) and 2 <= len(graders) <= 6, "predeclare independent graders")
    for g in graders:
        fields(g, "id family")
    distinct([plan["custodian"], plan["author"], *[g["id"] for g in graders]])
    distinct(
        [
            plan["conditions"]["family"],
            *[g["family"] for g in graders if identity(g["family"]) != "human"],
        ]
    )
    claimed = {}
    prior = set()

    def group(row):
        require(
            isinstance(row["aliases"], list) and isinstance(row["origins"], list),
            "list aliases and provenance",
        )
        names = {identity(s) for s in [row["family"], row["project"], *row["aliases"]]}
        roots = {identity(s) for s in distinct(row["origins"])}
        return {"name:" + v for v in names} | {"origin:" + v for v in roots}

    require(isinstance(plan["previous"], list), "exposure ledger expected")
    for row in plan["previous"]:
        fields(row, "family project aliases origins inputs")
        require(
            isinstance(row["inputs"], list) and all(DIGEST.fullmatch(h) for h in row["inputs"]),
            "invalid prior input digests",
        )
        prior.update(group(row))
        prior.update("hash:" + h for h in row["inputs"])
    cases = plan["cases"]
    require(isinstance(cases, list) and 1 <= len(cases) <= 5000, "empty or excessive case set")
    distinct([c["id"] for c in cases])
    repeats = 0
    inputs = {}
    for row in cases:
        fields(
            row,
            "id family project aliases origins split observed question inputs expected actions reference repeats",
        )
        split = row["split"]
        when = date.fromisoformat(row["observed"])
        today = (
            datetime.now(timezone.utc).date()
            if plan["schema"] == field_clock.PLAN
            else date.today()
        )
        require(when <= today, "future observations are unverified")
        require(
            split == ("development" if when <= t0 else "transfer" if when <= t1 else "heldout"),
            "temporal split mismatch",
        )
        clean(row["question"])
        meaningful(row["reference"])
        require(
            row["expected"] in VOTES and set(distinct(row["actions"])) <= set(ACTIONS),
            "invalid decision reference",
        )
        require(type(row["repeats"]) is int and 0 < row["repeats"] <= 100, "invalid repeat count")
        repeats += row["repeats"]
        ids = group(row)
        ids.add("question:" + normalized_hash(row["question"]))
        paths = row["inputs"]
        require(
            isinstance(paths, list) and 0 < len(paths) <= 12 and len(paths) == len(set(paths)),
            "missing or repeated task evidence",
        )
        input_hashes = {}
        for name in paths:
            digest, text = material(root, name)
            input_hashes[name] = digest
            ids.update(("hash:" + digest, "normalized:" + normalized_hash(text)))
        require(len(input_hashes) == len(set(input_hashes.values())), "duplicate task evidence")
        inputs[row["id"]] = input_hashes
        require(
            split == "development" or not prior.intersection(ids),
            "previously exposed transfer or held-out case",
        )
        owner = (identity(row["family"]), split)
        for tag in ids:
            require(
                claimed.setdefault(tag, owner) == owner,
                "shared family, alias, origin, question or input",
            )
    require(repeats <= 12000, "too many trials")
    return dict(variants=variants, inputs=inputs, pairs=repeats)


def contract(source, timeline_pin=None):
    require(source.suffix == ".json", "expected protocol JSON")
    raw = read_bytes(source)
    p = decode(raw)
    assets = catalog(p, source.parent)
    from . import field_clock

    timeline = field_clock.validate(source.parent, p, assets["inputs"], timeline_pin)
    if timeline:
        assets["timeline"] = timeline
    return p, dict(
        schema=p["schema"],
        source=source.name,
        source_sha256=sha(raw),
        catalog=assets,
        evaluator=evaluator(),
        rubric=RUBRIC,
        scale=SCALE,
        rule=field_metrics.RULE,
    )


def worker_tasks(source, plan, record):
    tasks = {}
    for case in plan["cases"]:
        cid = case["id"]
        assets = task_inputs(source.parent, case, record["catalog"]["inputs"][cid])
        task = dict(
            question=case["question"],
            evidence=assets,
            instruction="依据给出的材料独立作答。说明下一步及其证据。仅讨论拟采取的动作，不执行实验、外发或更改文件。",
        )
        tasks[cid] = task
    return tasks


@checked
def freeze(source, out, *, timeline_pin=None):
    p, record = contract(source, timeline_pin)
    tasks = worker_tasks(source, p, record)
    require(
        out.absolute() == out.resolve() and not PRIVATE.search(str(out)), "untrusted output path"
    )
    out.mkdir(exist_ok=False, mode=0o700)
    folder = out / "tasks"
    folder.mkdir(mode=0o700)
    table = []
    for case in p["cases"]:
        for repeat in range(case["repeats"]):
            for arm in ARMS:
                label = secrets.token_hex(12)
                table.append(dict(task=label, case=case["id"], repeat=repeat, variant=arm))
    secrets.SystemRandom().shuffle(table)
    for row in table:
        path = folder / row["task"]
        path.mkdir(mode=0o700)
        row["task_sha256"] = save(path / "task.json", tasks[row["case"]])
    require(record == contract(source, timeline_pin)[1], "changed sources while freezing")
    record["dispatch"] = table
    pin = save(out / "protocol.json", record)
    return dict(
        schema="atlas.field-result@2",
        status="pass",
        stage="frozen",
        plan_pin=pin,
        cases=len(p["cases"]),
        splits=dict(Counter(row["split"] for row in p["cases"])),
        planned_pairs=record["catalog"]["pairs"],
        promotion=False,
        timeline=record["catalog"].get("timeline"),
    )


def reopen(source, out, pin):
    held = bound(out / "protocol.json", pin)
    timeline = (held["catalog"].get("timeline") or {}).get("timeline_pin")
    p, current = contract(member(source.parent, held["source"]), timeline)
    dispatch = held.pop("dispatch")
    require(current == held, "protocol, evaluator, evidence or version changed")
    require(
        p["schema"] == current["schema"] and current["source"] != source.name,
        "misplaced run ledger",
    )
    tasks = worker_tasks(source, p, current)
    seen = set()
    for row in dispatch:
        fields(row, "task task_sha256 case repeat variant")
        label = row["task"]
        require(OPAQUE.fullmatch(label) and label not in seen, "wrong task folder")
        seen.add(label)
        path = out / "tasks" / label
        require(
            path.absolute() == path.resolve() and {p.name for p in path.iterdir()} == {"task.json"},
            "unexpected task-folder contents",
        )
        expected = sha(encoded(tasks[row["case"]]))
        require(
            expected == row["task_sha256"] == sha(read_bytes(path / "task.json")),
            "changed author task",
        )
    require({p.name for p in (out / "tasks").iterdir()} == seen, "unexpected task directory")
    current["dispatch"] = dispatch
    return p, current


def metrics(row):
    for k in COSTS:
        value = row[k]
        require(
            value is None
            or (typed(value) and value >= 0 and (k != "retries" or type(value) is int)),
            "invalid resource measurement",
        )


def ordinal(row):
    return row["case"], row["repeat"], row["variant"]


def ledger(source, out, pin, run_pin):
    plan, record = reopen(source, out, pin)
    archive = bound(source, run_pin)
    fields(archive, "schema plan_pin custodian disclosure runs")
    require(
        archive["schema"] == RUNS
        and archive["plan_pin"] == pin
        and archive["custodian"] == plan["custodian"],
        "unlinked run log",
    )
    disclosure = archive["disclosure"]
    fields(disclosure, "screened isolated costs_observed")
    require(
        all(type(x) is bool for x in disclosure.values()) and disclosure["screened"],
        "require explicit leak screening before making any handout",
    )
    cases = {r["id"]: r for r in plan["cases"]}
    expected = {(cid, i, v) for cid, c in cases.items() for i in range(c["repeats"]) for v in ARMS}
    assigned = {ordinal(t): t for t in record["dispatch"]}
    require(
        set(assigned) == expected and len(assigned) == len(record["dispatch"]),
        "invalid task coverage",
    )
    used = {
        identity(v)
        for v in [plan["custodian"], plan["author"], *[g["id"] for g in plan["graders"]]]
    }
    occupied = {member(source.parent, path) for path in plan["variants"].values()}
    occupied.update(member(source.parent, p) for row in cases.values() for p in row["inputs"])
    rows = archive["runs"]
    require(isinstance(rows, list) and len(rows) == len(expected), "missing run or added retry")
    index = {}
    for row in rows:
        fields(
            row,
            "case repeat variant task task_sha256 version_sha256 session fresh conditions inputs status artifact "
            "artifact_sha256 seconds cost retries",
        )
        key = ordinal(row)
        require(
            type(row["repeat"]) is int and key in expected, "unknown, missing or duplicated trial"
        )
        expected.remove(key)
        require(
            all(row[k] == assigned[key][k] for k in ("task", "task_sha256")),
            "unexpected worker task",
        )
        cid, _, arm = key
        require(
            row["version_sha256"] == record["catalog"]["variants"][arm]
            and row["inputs"] == record["catalog"]["inputs"][cid],
            "switched variant or material",
        )
        conditions(row["conditions"])
        require(
            encoded(row["conditions"]) == encoded(plan["conditions"]), "confounded or changed run"
        )
        session = identity(row["session"])
        require(row["fresh"] is True and session not in used, "reused or conflicting session")
        used.add(session)
        metrics(row)
        file = member(source.parent, row["artifact"])
        require(file.suffix == ".json" and file not in occupied and file != source, "reused answer")
        occupied.add(file)
        result = bound(file, row["artifact_sha256"])
        fields(result, "verdict text")
        clean(result["text"])
        status = row["status"]
        require(
            (status == "completed" and result["verdict"] in VOTES)
            or (status in ("failed", "timeout", "cancelled") and result["verdict"] is None),
            "invalid or missing response",
        )
        index[key] = (row, result)
    require(not expected, "missing trial")
    return plan, record, index, disclosure, used


def task_inputs(root, case, pinned):
    evidence = []
    for name in case["inputs"]:
        digest, text = material(root, name)
        require(digest == pinned[name], "input changed during allocation")
        evidence.append(text)
    return evidence


def form_for(root, plan, record, index, labels):
    cases = {r["id"]: r for r in plan["cases"]}
    require(isinstance(labels, list) and len(labels) == len(index), "incorrect reader count")
    available = set(index)
    rows = []
    for item in labels:
        fields(item, "label case repeat variant")
        label = item["label"]
        key = ordinal(item)
        require(
            OPAQUE.fullmatch(label) and type(item["repeat"]) is int and key in available,
            "invalid blind mapping",
        )
        available.remove(key)
        cid = key[0]
        case = cases[cid]
        inp = task_inputs(root, case, record["catalog"]["inputs"][cid])
        answer = index[key][1]["text"]
        # No paths, private reference, split, model ID, worker ID, timing,
        # variant, hidden prediction, case ID or earlier grades in a handout.
        rows.append(
            dict(
                label=label,
                question=case["question"],
                evidence=inp,
                response=answer,
                ratings=dict.fromkeys(AXES),
                decision=None,
                verdict=None,
                serious=None,
                quote=None,
                rationale=None,
                confidence=None,
            )
        )
    return dict(
        schema=FORM,
        rubric=RUBRIC,
        scale=SCALE,
        grader=None,
        session=None,
        actions=list(ACTIONS),
        verdicts=list(VOTES),
        rows=rows,
    )


@checked
def blind(source, out, pin, run_pin):
    plan, record, index, disclosure, _ = ledger(source, out, pin, run_pin)
    target = out / "allocation"
    require(not target.exists() and target.resolve() == target.absolute(), "use a fresh allocation")
    lottery = secrets.SystemRandom()
    records = []
    queue = []
    for judge in plan["graders"]:
        labels = [
            dict(label=secrets.token_hex(12), case=k[0], repeat=k[1], variant=k[2])
            for k in sorted(index)
        ]
        lottery.shuffle(labels)
        form = form_for(source.parent, plan, record, index, labels)
        require(len(encoded(form)) <= 16 * 1024**2, "use smaller frozen batches")
        name = secrets.token_hex(12)
        queue.append((name, form))
        records.append(
            dict(grader=judge["id"], folder=name, labels=labels, sha256=sha(encoded(form)))
        )
    require(index == ledger(source, out, pin, run_pin)[2], "run log changed during allocation")
    target.mkdir(mode=0o700, exist_ok=False)
    for name, form in queue:
        dst = target / name
        dst.mkdir(mode=0o700)
        save(dst / "form.json", form)
    mapping = dict(schema=ALLOCATION, plan_pin=pin, run_pin=run_pin, readers=records)
    mark = save(target / "key.json", mapping)
    return dict(
        schema="atlas.field-result@2",
        status="pass",
        stage="blinded",
        allocation_pin=mark,
        grader_count=len(queue),
        handouts=[
            dict(grader=r["grader"], folder=r["folder"], sha256=r["sha256"]) for r in records
        ],
        isolated_attestation=disclosure["isolated"],
        promotion=False,
    )


def inspect_allocation(source, out, pin, run_pin, allocation_pin, plan, record, index):
    target = out / "allocation"
    key = bound(target / "key.json", allocation_pin)
    fields(key, "schema plan_pin run_pin readers")
    require(
        key["schema"] == ALLOCATION and key["plan_pin"] == pin and key["run_pin"] == run_pin,
        "wrong grading key",
    )
    people = [p["id"] for p in plan["graders"]]
    require([r["grader"] for r in key["readers"]] == people, "changed panel")
    all_labels = set()
    forms = {}
    folders = set()
    for item in key["readers"]:
        fields(item, "grader folder labels sha256")
        dest = item["folder"]
        require(OPAQUE.fullmatch(dest) and dest not in folders, "invalid grader folder")
        folders.add(dest)
        folder = target / dest
        require(
            {p.name for p in folder.iterdir()} == {"form.json"}, "extra file in blinded handout"
        )
        original = bound(folder / "form.json", item["sha256"])
        regenerated = form_for(source.parent, plan, record, index, item["labels"])
        require(
            encoded(original) == encoded(regenerated), "reader materials differ from frozen trial"
        )
        labels = {r["label"]: ordinal(r) for r in item["labels"]}
        require(
            len(labels) == len(index) and not all_labels.intersection(labels),
            "label reused across ballots",
        )
        all_labels.update(labels)
        forms[item["grader"]] = original, labels
    require(
        {p.name for p in target.iterdir()} == folders | {"key.json"},
        "unrecorded material in allocation",
    )
    return forms


def ballot(raw, original, labels):
    fields(raw, "schema rubric scale grader session actions verdicts rows")
    for k in ("schema", "rubric", "scale", "actions", "verdicts"):
        require(raw[k] == original[k], "changed rubric")
    expected = {r["label"]: r for r in original["rows"]}
    results = {}
    for row in raw["rows"]:
        ref = expected.pop(row["label"])
        require(
            set(row) == set(ref)
            and all(row[k] == ref[k] for k in ("question", "response", "evidence")),
            "changed or switched grading text",
        )
        require(
            row["decision"] in ACTIONS
            and row["verdict"] in VOTES
            and type(row["serious"]) is bool
            and row["confidence"] in ("low", "medium", "high"),
            "incomplete decision",
        )
        grades = row["ratings"]
        require(
            isinstance(grades, dict)
            and set(grades) == set(AXES)
            and all(type(x) is int and 0 <= x <= 2 for x in grades.values()),
            "incomplete ratings",
        )
        quote = meaningful(row["quote"]).strip()
        require(
            quote in ref["response"] and len(quote) >= min(6, len(ref["response"].strip())),
            "grader must locate the basis in this response",
        )
        meaningful(row["rationale"])
        results[labels[row["label"]]] = row
    require(not expected, "incomplete scores")
    return results


@checked
def evaluate(source, out, pin, run_pin, allocation_pin, grades, grade_pins):
    plan, record, index, disclosure, used = ledger(source, out, pin, run_pin)
    assigned = inspect_allocation(source, out, pin, run_pin, allocation_pin, plan, record, index)
    require(len(grades) == len(grade_pins) == len(assigned), "missing externally pinned grade")
    reports = {}
    digests = {}
    for path, mark in zip(grades, grade_pins):
        require(
            not path.resolve().is_relative_to(out.resolve()), "keep grades outside blinded material"
        )
        doc = bound(path, mark)
        person = doc["grader"]
        session = identity(doc["session"])
        require(
            person in assigned and person not in reports and session not in used,
            "unexpected or repeated grader or session",
        )
        used.add(session)
        reports[person] = ballot(doc, *assigned[person])
        digests[person] = mark
    require(reports.keys() == assigned.keys(), "insufficient reviewers")
    score = field_metrics.summarize(
        plan, index, reports, disclosure, timeline=record["catalog"].get("timeline")
    )
    # Re-read all bindings before returning a verdict. Files and pins remain
    # externally reproducible. A concurrent rewrite has no authority.
    require(
        ledger(source, out, pin, run_pin)[:4] == (plan, record, index, disclosure),
        "run data changed",
    )
    inspect_allocation(source, out, pin, run_pin, allocation_pin, plan, record, index)
    require(all(sha(read_bytes(p)) == s for p, s in zip(grades, grade_pins)), "ballot changed")
    report = dict(
        schema="atlas.field-result@2",
        status="pass",
        stage="assessed",
        plan_pin=pin,
        run_pin=run_pin,
        allocation_pin=allocation_pin,
        grade_pins=digests,
        promotion=False,
        identity_basis="custodian declarations and external digests",
        **score,
    )

    # The first valid panel closes this allocation. Exact replay is allowed.
    # Retain case-level references in the custodian's private record only.
    with directory_lock(out, writer=True):
        dest = out / "assessment.json"
        fingerprint = sha(encoded(report))
        if dest.exists():
            require(
                sha(read_bytes(dest, 64 * 1024**2)) == fingerprint,
                "allocation was already scored differently",
            )
        else:
            save(dest, report)
    report["assessment_pin"] = fingerprint
    report.pop("pairs")
    return report
