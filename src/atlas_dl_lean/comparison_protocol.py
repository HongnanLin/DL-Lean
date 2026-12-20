"""Structured primary-table protocol and primary-source provenance.

We check consistency of declared protocol fields and evidence, never infer
semantic equivalence from a matching score. Independent review remains necessary.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
import re
import unicodedata

from . import evidence as ev


SCHEMA = "atlas.benchmark@2"
PROFILE = (
    "dataset",
    "split",
    "backbone",
    "train_data",
    "budget",
    "prompt_decode",
    "evaluator",
    "statistical_unit",
    "metric_name",
    "direction",
    "unit",
)
FIELDS = (*PROFILE, "eval_panel_id", "protocol_fingerprint")
ROLES = {"published_strong", "minimal"}
require = ev.require
PRIVATE = ev.PRIVATE


def filled(x):
    return (
        isinstance(x, str)
        and bool(x.strip())
        and x.strip().casefold()
        not in {
            "tbd",
            "todo",
            "???",
            "unknown",
            "unverified",
            "n/a",
            "na",
            "null",
            "?",
            "待填",
            "待定",
            "待补",
            "待核",
        }
    )


def work_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def number(text, value, precision, *, quote=None):
    """Resolve exactly one printed number without cutting off its sign or exponent."""
    require(
        isinstance(text, str)
        and ev.typed(value)
        and type(precision) is int
        and 0 <= precision <= 10,
        "invalid number or precision",
    )
    shown = format(value, f".{precision}f")

    def normalise(raw):
        return unicodedata.normalize("NFKC", raw).replace("−", "-")

    line = normalise(text)
    fragment = normalise(quote) if quote is not None else line
    start = line.find(fragment)
    require(
        fragment.strip() and start >= 0 and line.find(fragment, start + 1) == -1,
        "missing or ambiguous printed quote",
    )
    pattern = r"(?<![\d.+\-])(?<!\d,)" + re.escape(shown) + r"(?!\d|\.\d|[eE][+\-]?\d|,\d)"
    found = []
    for match in re.finditer(pattern, line):
        if not (start <= match.start() and match.end() <= start + len(fragment)):
            continue
        if re.search(r"[+\-]\s*$", line[: match.start()]):
            continue
        found.append(match.span())
    require(len(found) == 1, f"missing unambiguous printed value {shown}")
    return found[0]


def excerpt(root, ref):
    """A stable plaintext excerpt independent of our manuscript and our scores."""
    require(
        isinstance(ref, dict) and filled(ref.get("file")) and filled(ref.get("quote")),
        "missing excerpt locator",
    )
    rel = Path(ref["file"])
    require(
        not rel.is_absolute()
        and not any(s.startswith(".") for s in rel.parts)
        and not PRIVATE.search(str(rel))
        and rel.suffix.lower() in (".txt", ".md", ".csv", ".tsv", ".rst")
        and rel.name.lower() not in ("main.md", "main.txt", "results_board.md", "claims.md"),
        "original report requires a separate project-local text excerpt",
    )
    path = ev.local(root, rel)
    require(
        path == root.resolve() / rel and path.stat().st_size <= 32 * 1024 * 1024,
        "invalid excerpt path or size",
    )
    i = ref["line"]
    require(type(i) is int and i > 0, "invalid excerpt line")
    with path.open(encoding="utf-8") as stream:
        text = next((line.rstrip("\r\n") for j, line in enumerate(stream, 1) if j == i), "")
    require(ref["quote"] in text, "original excerpt changed")
    return path, text


def validate_basics(plan):
    require(
        isinstance(plan, dict)
        and all(filled(plan.get(k)) for k in ("task", "protocol", "search", "cutoff", "task_type")),
        "missing task/protocol/search/cutoff/task_type",
    )
    require(
        date.fromisoformat(plan["cutoff"]).isoformat() == plan["cutoff"],
        "use calendar date YYYY-MM-DD",
    )
    require(
        plan.get("schema") in (None, "atlas.benchmark@1", SCHEMA), "unsupported benchmark schema"
    )
    require(plan["task_type"] in ("stochastic", "deterministic"), "invalid task type")
    items = plan["neighbors"]
    require(isinstance(items, list) and items, "list the candidate works")
    ids, roles = set(), set()
    for row in items:
        require(
            isinstance(row, dict) and all(filled(row.get(k)) for k in ("id", "citation", "reason")),
            "missing work, source or rationale",
        )
        work = work_key(row["id"])
        require(
            work not in ids and row["id"] == row["id"].strip(), "duplicate or ambiguous comparator"
        )
        ids.add(work)
        require(
            row["relation"] in ("same_task", "adjacent")
            and row["track"] in ("reported", "controlled", "adapted", "context"),
            "bad track/relation",
        )
        require(
            type(row["matched"]) is bool and type(row["main"]) is bool,
            "declare protocol match and table selection",
        )
        if row["main"]:
            require(
                row["relation"] == "same_task"
                and row["matched"]
                and row["track"] in ("reported", "controlled"),
                "incompatible main-table work",
            )
            require(filled(row.get("role")), "main-table role missing")
            roles.add(row["role"])
        if row["track"] == "controlled":
            require(
                filled(row.get("budget")) and filled(row.get("implementation")),
                "missing reproduction budget/source",
            )
    require(ROLES <= roles, "include published strong and minimal external comparators")
    if plan.get("schema") == SCHEMA:
        validate_profiles(plan)


def validate_profiles(plan):
    panels = plan["panels"]
    require(
        isinstance(panels, dict) and panels and all(filled(k) for k in panels), "name each panel"
    )
    keys = set()
    for panel in panels.values():
        require(
            isinstance(panel, dict) and all(filled(panel.get(k)) for k in FIELDS),
            "incomplete protocol fields",
        )
        require(panel["direction"] in ("higher", "lower"), "unknown metric direction")
        key = (panel["metric_name"], panel["eval_panel_id"])
        require(key not in keys, "ambiguous primary panel")
        keys.add(key)
    primary = {i: {} for i in panels}
    publication_rows = {}
    for row in plan["neighbors"]:
        if not row["main"] and not row["matched"]:
            continue
        name = row.get("panel")
        require(name in panels, "unknown comparison panel")
        p = panels[name]
        fields = row.get("observed")
        require(
            isinstance(fields, dict) and all(fields.get(k) == p[k] for k in PROFILE),
            f"{row['id']}: matched declaration disagrees with protocol",
        )
        require(filled(row.get("work_id")), "stable external work identifier required")
        require(row["relation"] == "same_task", "adjacent works cannot claim a matched protocol")
        if row["main"]:
            identity = work_key(row["work_id"])
            role = row["role"]
            prior = primary[name].setdefault(identity, dict(role=role, tracks=set()))
            require(
                prior["role"] == role and row["track"] not in prior["tracks"],
                "one work cannot be both required controls or masquerade as two independent comparisons",
            )
            prior["tracks"].add(row["track"])
        if row["track"] == "reported":
            require(
                filled(row.get("publication")) and filled(row.get("location")),
                "identify the paper and its page/table/row",
            )
            require(
                ev.typed(row.get("reported_value")) and isinstance(row.get("excerpt"), dict),
                "freeze the original score and excerpt",
            )
            number(row["excerpt"]["quote"], row["reported_value"], row["source_precision"])
            require(
                row["reported_value"] == round(row["reported_value"], row["source_precision"]),
                "reported value more precise than the source",
            )
            if row["main"]:
                key = (
                    name,
                    work_key(row["publication"]),
                    work_key(row["location"]),
                    work_key(row.get("method") or ""),
                )
                require(
                    key not in publication_rows,
                    "same published result duplicated, specify distinct rows or named methods",
                )
                publication_rows[key] = row["id"]
        if row["track"] == "controlled":
            require(
                row["budget"] == p["budget"]
                and filled(row.get("fidelity_id"))
                and filled(row.get("control_reason")),
                "specify matching budget, fidelity card and reason to reproduce",
            )
    require(
        all(ROLES <= {v["role"] for v in entries.values()} for entries in primary.values()),
        "each primary panel needs distinct strong and minimal external controls",
    )
    for row in plan["neighbors"]:
        if not (row["main"] and row["track"] == "controlled"):
            continue
        matched = [
            r
            for r in plan["neighbors"]
            if r.get("panel") == row["panel"]
            and r["matched"]
            and r["track"] == "reported"
            and work_key(r["work_id"]) == work_key(row["work_id"])
        ]
        require(
            not matched or any(r["main"] for r in matched),
            "cannot omit a registered comparable published value in favor of our rerun",
        )


def anchor_template():
    return dict(
        publication="", table="", checkpoint_id="", excerpt=dict(file="", line=None, quote="")
    )


def validate_anchor(plan, key):
    """Apply to every release and new freeze; old documents stay readable for migration."""
    panel = plan["panels"][key]
    anchor = panel.get("anchor")
    require(
        isinstance(anchor, dict)
        and all(filled(anchor.get(k)) for k in ("publication", "table", "checkpoint_id")),
        "lock one source table and exact checkpoint ID",
    )
    require(
        anchor["checkpoint_id"] == panel["backbone"], "backbone differs from anchor checkpoint ID"
    )
    table = work_key(anchor["table"])
    ref = anchor.get("excerpt")
    require(
        isinstance(ref, dict)
        and filled(ref.get("quote"))
        and re.search(r"(?<!\w)" + re.escape(table) + r"(?!\w)", work_key(ref["quote"])),
        "bind the anchor table to an external excerpt",
    )
    controlled = 0
    for row in plan["neighbors"]:
        if not row["main"] or row["panel"] != key:
            continue
        if row["track"] == "reported":
            location = work_key(row["location"])
            require(
                work_key(row["publication"]) == work_key(anchor["publication"])
                and re.match(re.escape(table) + r"(?:$|[,\s:;/，、])", location),
                "primary comparison splices another paper or table",
            )
        if row["track"] == "controlled":
            require(
                type(row.get("cross_architecture")) is bool,
                "declare whether the controlled implementation crosses architectures",
            )
            controlled += 1
    require(controlled <= 2, "use a maximum of two local controls per primary panel")
    return anchor


def sources(root, plan):
    if plan.get("schema") != SCHEMA:
        return {}
    result = {}
    for panel in plan["panels"].values():
        if "anchor" in panel:
            path, _ = excerpt(root, panel["anchor"]["excerpt"])
            require(
                not path.is_relative_to(root.resolve() / "paper"),
                "anchor requires an external excerpt",
            )
            result[str(path.relative_to(root.resolve()))] = ev.digest(path)
    for row in plan["neighbors"]:
        if row.get("matched") and row["track"] == "reported":
            file, text = excerpt(root, row["excerpt"])
            number(
                text, row["reported_value"], row["source_precision"], quote=row["excerpt"]["quote"]
            )
            result[str(file.relative_to(root.resolve()))] = ev.digest(file)
    return result


def template():
    profiles = dict.fromkeys(FIELDS, "")

    def row(role):
        return dict(
            id="",
            work_id="",
            role=role,
            panel="primary",
            reason="",
            main=True,
            relation="same_task",
            matched=False,
            track="reported",
            citation="",
            publication="",
            location="",
            observed=dict.fromkeys(PROFILE, ""),
            reported_value=None,
            source_precision=None,
            excerpt=dict(file="", line=None, quote=""),
        )

    from . import obligations

    profiles["anchor"] = anchor_template()
    profiles["verification"] = obligations.template()
    return dict(
        schema=SCHEMA,
        task="",
        task_type="",
        protocol="",
        cutoff="",
        search="",
        panels={"primary": profiles},
        neighbors=[row("published_strong"), row("minimal")],
    )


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
            for name, value in fields.items():
                if name not in target:
                    target[name] = copy.deepcopy(value)
                elif isinstance(value, dict) and isinstance(target[name], dict):
                    fill_draft(target[name], value)

        fill_draft(panel.setdefault("anchor", {}), anchor_template())
        profile = panel.setdefault("verification", {})
        fill_draft(
            profile,
            obligations.template(
                *(profile.get(field, "") for field in ("method", "scorer", "parser"))
            ),
        )
    for item in plan["neighbors"]:
        if not (item["main"] or item["matched"]):
            continue
        item.setdefault("panel", "primary" if "primary" in plan["panels"] else "")
        item.setdefault("work_id", "")
        item.setdefault("observed", dict.fromkeys(PROFILE, ""))
        if item["track"] == "reported":
            for key in ("publication", "location", "source_precision", "reported_value", "excerpt"):
                item.setdefault(key, copy.deepcopy(blank["neighbors"][0][key]))
        if item["track"] == "controlled":
            item.setdefault("cross_architecture", None)
            for key in ("control_reason", "fidelity_id"):
                item.setdefault(key, "")
            if item["main"] and item["panel"] in plan["panels"]:
                plan["panels"][item["panel"]]["verification"].setdefault("controls", {}).setdefault(
                    item["id"], ""
                )
    return plan
