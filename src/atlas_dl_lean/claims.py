"""Trace primary paper comparisons to the frozen protocol, printed cell and replay."""

from .documents import loads
import math
import re
from . import evidence as ev

from . import comparison_protocol as protocol

require = ev.require
number = protocol.number


def _paper_sources(root):
    """Restrict citations to ordinary TeX sources reachable from the current main file."""
    pending = [root / "paper/main.tex"]
    visible = {}
    instructions = re.compile(
        r"\\(?:input|include|subfile)(?![A-Za-z@])\s*(?:\{([^{}]+)\}|([^\s{}%]+))"
    )
    skip = re.compile(r"\\begin\s*\{comment\}.*?\\end\s*\{comment\}|\\iffalse\b.*?\\fi\b", re.S)
    while pending:
        file = pending.pop()
        if file in visible:
            continue
        require(
            len(visible) < 512
            and file.resolve() == file
            and file.is_relative_to(root / "paper")
            and not protocol.PRIVATE.search(str(file.relative_to(root)))
            and file.suffix == ".tex"
            and file.stat().st_size <= 8 * 1024**2,
            "invalid paper source",
        )
        text = "\n".join(re.split(r"(?<!\\)%", line)[0] for line in file.read_text().splitlines())
        text = skip.sub(lambda m: "\n" * m[0].count("\n"), text)
        text = re.split(r"\\(?:end\s*\{document\}|endinput\b)", text, maxsplit=1)[0]
        visible[file] = text.splitlines()
        for braced, bare in instructions.findall(text):
            item = (braced or bare).strip()
            if not item or any(x in item for x in ("\\", "#", "$", "~")):
                raise ValueError("unsupported dynamic TeX input; supply explicit relative paths")
            if not item.endswith(".tex"):
                item += ".tex"
            for base in (root / "paper", file.parent):
                child = base / item
                if (
                    child.is_relative_to(root / "paper")
                    and child.resolve() == child
                    and child.is_file()
                ):
                    pending.append(child)
                    break
            else:
                raise ValueError("missing or indirect TeX input: " + item)
    return visible


def _source_ref(ref):
    return (ref.get("file"), ref.get("line"), str(ref.get("quote", "")).strip())


def _inferential_fields(claim):
    for key in claim:
        normalized = key.lower().replace("-", "_")
        if normalized in {
            "p",
            "p_val",
            "pvalue",
            "p_value",
            "significance",
            "significant",
            "confidence_interval",
            "stderr",
            "se_diff",
            "paired",
            "inference",
            "statistics",
        } or normalized.startswith(
            ("paired_", "p_", "pvalue", "ci95", "delta_ci", "significance_", "stats_")
        ):
            yield key


def _controlled_statistics(root, panel, claim, certificates, bind):
    """Only a complete matching comparison family can back directional significance."""
    fields = set(_inferential_fields(claim))
    if not fields:
        return None
    require(
        fields == {"stats_check_id"},
        "reference a stats_check_id instead of entering statistics by hand",
    )
    from . import obligations

    cert = certificates[claim["stats_check_id"]]
    require(cert["name"] == "stats_check", "need a paired statistical replay")
    report = ev.replay(root, cert)
    bind(cert["evidence_file"])
    spec = loads(bind(next(iter(cert["inputs"]))).read_bytes())
    obligations.verify_pairs(root, panel["verification"], panel, spec)
    for path in panel["verification"]["controls"].values():
        bind(path)
    (test,) = [r for r in report["comparisons"] if r["name"] == claim["neighbor"]]
    return test


def _reported_only(claim):
    require(
        set(_inferential_fields(claim)) <= {"paired"},
        "published comparisons have no observed pairs",
    )
    forbidden = {
        "p",
        "p_value",
        "pvalue",
        "p-val",
        "p_val",
        "paired_p",
        "paired_ci95",
        "significant",
        "significance",
        "significance_test",
        "delta_ci",
        "confidence_interval",
        "paired_test",
        "stderr",
        "se_diff",
    }
    require(
        "rival" not in claim
        and claim.get("paired") in (False, None)
        and all(
            k.casefold() not in forbidden
            and not k.casefold().startswith(("paired_", "p_value", "pvalue", "ci95", "delta_ci"))
            for k in claim
            if k != "paired"
        ),
        "reported scores cannot support paired statistics",
    )


def _frozen_match(compare, plan, own, c):
    if plan.get("schema") != protocol.SCHEMA:
        return
    panel = plan["panels"][compare["panel"]]
    require(
        all(
            own[k] == panel[k]
            for k in ("metric_name", "direction", "eval_panel_id", "protocol_fingerprint")
        ),
        "arm outside frozen panel",
    )
    require(own.get("backbone_id") == panel["backbone"], "arm outside frozen checkpoint")
    if compare["track"] == "reported":
        require(
            c["reported_value"] == compare["reported_value"]
            and _source_ref(c["excerpt"]) == _source_ref(compare["excerpt"]),
            "reported score/locator changed since freeze",
        )


def _controlled_card(root, compare, bind):
    if "fidelity_id" not in compare:
        return None
    card = loads(bind(".atlas-autopilot/BASELINE_FIDELITY.json").read_bytes())
    rows = [
        r
        for r in card.get("baselines", [])
        if isinstance(r, dict) and r.get("id", r.get("name")) == compare["fidelity_id"]
    ]
    require(len(rows) == 1, "controlled row must name exactly one fidelity entry")
    row = rows[0]
    require(
        row.get("fidelity_tier") in ("exact_official", "math_equivalent_implicit")
        and row.get("optimizer_coord_exact") is True
        and row.get("hyperparam_budget_equal") is True,
        "proxy or unequal budget cannot stand in for a matched original method",
    )
    paths = row.get("impl_files")
    require(isinstance(paths, list) and paths, "missing implementation paths")
    for rel in paths:
        require(
            isinstance(rel, str) and not protocol.PRIVATE.search(rel),
            "unexpected implementation path",
        )
        bind(rel)
    return row["name"]


def _link_samples(root, own, rival, cert, bind):
    """Do not let a coincidentally equal score and denominator identify a run."""
    ordered = cert.get("input_order") or list(cert["inputs"])
    paths = [ev.local(root, x) for x in ordered]
    lock = loads(bind(".atlas-autopilot/EVAL_LOCK.json").read_bytes())["files"]
    panel = paths[0]
    locked = {
        ev.local(root, name): data.get("sha256") if isinstance(data, dict) else data
        for name, data in lock.items()
    }
    require(locked.get(panel) == ev.digest(panel), "replay panel is outside EVAL_LOCK")
    require(
        len({(p.stat().st_dev, p.stat().st_ino) for p in paths}) == len(paths),
        "panel and arm outputs must be separate files",
    )
    for index, row in enumerate([own] + ([rival] if rival is not None else []), 1):
        links = row.get("evidence_paths")
        require(
            isinstance(links, list) and links, "add panel and predictions to board evidence_paths"
        )
        present = set()
        for link in links:
            if not isinstance(link, str):
                continue
            # Resolve only known proof input names, never trust another board path.
            for target in (panel, paths[index]):
                if (root / link).absolute() == target:
                    present.add(target)
        require(
            present == {panel, paths[index]},
            "the replay panel and outputs must belong to the measured arm",
        )


def inspect(project, doc):
    root = project.resolve()
    paper_sources = _paper_sources(root)
    files = {str(path.relative_to(root)): ev.digest(path) for path in paper_sources}
    bindings = []

    def bind(path):
        require(
            isinstance(path, str) and not protocol.PRIVATE.search(path), "invalid evidence path"
        )
        p = ev.local(root, path)
        files[str(p.relative_to(root))] = ev.digest(p)
        return p

    def locate(ref, paper=False, printed=None):
        path = bind(ref["file"])
        if paper:
            require(
                path.is_relative_to(root / "paper") and path.suffix == ".tex",
                "expected paper source",
            )
        if paper:
            require(path in paper_sources, "orphan or unprinted manuscript source")
        lines = paper_sources[path] if paper else path.read_text().splitlines()
        i = ref["line"]
        require(type(i) is int and 1 <= i <= len(lines), "invalid line")
        text = lines[i - 1]
        if paper:
            text = re.split(r"(?<!\\)%", text)[0]
        require(ref["quote"].strip() and ref["quote"] in text, "quoted evidence changed")
        if printed is not None:
            span = number(text, *printed, quote=ref["quote"])
            return path, i, span
        return ref["quote"]

    def load(key):
        return loads(bind(".atlas-autopilot/" + key + ".json").read_bytes())

    bind("paper/main.tex")
    plan = load("BENCHMARK_ANCHOR")["plan"]
    ev.validate_plan(plan)
    require(ev.benchmark(root)["status"] == "pass", "invalid benchmark history")
    neighbors = {r["id"]: r for r in plan["neighbors"] if r["main"]}
    files.update(protocol.sources(root, plan))
    result = load("RESULTS_BOARD")
    rows = result.get("arms") or result.get("entries") or []
    if isinstance(rows, dict):
        rows = list(rows.values())
    checks = load("DL_LEAN_CERTIFICATES")["certificates"]
    by_id = {r.get("id", r["name"]): r for r in checks}
    require(len(by_id) == len(checks), "ambiguous check id")

    def arm(ref, role):
        matches = [
            r
            for r in rows
            if all(
                r.get(k) == ref.get(k) for k in ("arm_id", "track", "metric_name", "eval_panel_id")
            )
        ]
        require(len(matches) == 1 and matches[0]["role"] == role, "unknown/ambiguous arm or role")
        item = matches[0]
        require(
            all(
                isinstance(item.get(k), str) and item[k].strip()
                for k in ("arm_id", "track", "metric_name", "eval_panel_id", "protocol_fingerprint")
            ),
            "incomplete panel identity",
        )
        bind(item["metric_source"].split("#")[0])
        ev.metric(root, item)
        return item

    ids, covered, trace = set(), set(), []
    replayed = {}
    seen = set()
    proof_pairings = {c["check_id"] for c in doc["claims"] if c["track"] == "controlled"}
    for c in doc["claims"]:
        require(protocol.filled(c["id"]) and c["id"] not in ids, "missing or duplicate claim")
        ids.add(c["id"])
        own = arm(c["ours"], "candidate")
        require(own["direction"] in ("higher", "lower"), "unknown direction")
        direction = 1 if own["direction"] == "higher" else -1
        compare = neighbors[c["neighbor"]]
        key = (c["neighbor"], own["arm_id"], own["track"], own["eval_panel_id"], own["metric_name"])
        require(key not in seen, "same comparison listed more than once")
        seen.add(key)
        _frozen_match(compare, plan, own, c)
        require(
            _source_ref(c["statement"]) != _source_ref(c["counter"]),
            "counterevidence cannot be the claim itself",
        )
        covered.add(c["neighbor"])
        source = compare["track"]
        require(c["track"] == source, "comparison source differs from plan")
        require(c["boundary"].strip() and c["falsifier"].strip(), "state scope and falsifier")
        claim = locate(c["statement"], True)
        locate(c["counter"])
        unit = c["multiplier"]
        require(ev.typed(unit) and unit in (1, 100, 0.01), "declare score conversion")
        a = own["score"]
        cert = by_id[c["check_id"]]
        if plan.get("schema") == protocol.SCHEMA and cert["name"] in (
            "single_exact",
            "paired_exact",
            *ev.TEMPORAL,
        ):
            label = plan["panels"][compare["panel"]]["unit"]
            if label in ("percent", "fraction"):
                require(
                    unit == (100 if label == "percent" else 1),
                    "exact accuracy unit conversion mismatch",
                )
        ours_cell = locate(c["ours_cell"], True, (a, c["precision"]))
        if c["check_id"] not in replayed:
            replayed[c["check_id"]] = ev.replay(root, cert)
        proof = replayed[c["check_id"]]
        paired = proof["check"] in ("paired_exact", "paired_mean")
        single = proof["check"] in ("single_exact", "single_mean", *ev.TEMPORAL)
        linked_cert = cert
        if proof["check"] in ev.TEMPORAL:
            require(
                own["metric_name"] in proof["metrics"] and own["direction"] == "higher",
                "unknown temporal metric or direction",
            )
            proof = dict(proof, ours=proof["metrics"][own["metric_name"]])
            if source == "controlled":
                rival_cert = by_id[c["rival_check_id"]]
                other = ev.replay(root, rival_cert)
                require(
                    other["check"] == proof["check"]
                    and other["protocol"] == proof["protocol"]
                    and other["n"] == proof["n"],
                    "temporal comparison requires two full-range replays",
                )
                order = cert.get("input_order") or list(cert["inputs"])
                other_order = rival_cert.get("input_order") or list(rival_cert["inputs"])
                require(
                    ev.local(root, order[0]) == ev.local(root, other_order[0]),
                    "different temporal comparison panels",
                )
                bind(rival_cert["evidence_file"])
                for path in other_order:
                    bind(path)
                proof["rival"] = other["metrics"][own["metric_name"]]
                linked_cert = dict(cert, input_order=[*order, other_order[1]])
                paired = True
        require(
            (source == "controlled" and paired)
            or (source == "reported" and (single or paired and c["check_id"] in proof_pairings)),
            "controlled needs two measured arms; for reported-only use single_exact or single_mean",
        )
        tolerance = 1e-9 if plan.get("schema") == protocol.SCHEMA else 1e-4
        require(
            type(own["n_samples"]) is int
            and own["n_samples"] == proof["n"]
            and math.isclose(proof["ours"] * unit, a, abs_tol=tolerance, rel_tol=0),
            "candidate score/denominator differs from replay",
        )
        bind(cert["evidence_file"])
        for path in cert["inputs"]:
            bind(path)
        if source == "reported":
            _reported_only(c)
            b = c["reported_value"]
            require(
                ev.typed(b) and c["citation"] == compare["citation"],
                "reported value needs frozen citation",
            )
            source_file, quote = protocol.excerpt(root, c["excerpt"])
            bind(str(source_file.relative_to(root)))
            source_precision = compare.get("source_precision", c["precision"])
            number(quote, b, source_precision, quote=c["excerpt"]["quote"])
            require(b == round(b, source_precision), "reported score implies unpublished digits")
            require(
                c.get("rival_precision", c["precision"]) <= source_precision,
                "more precision than reported in the paper",
            )
        else:
            rival = arm(c["rival"], "rival")
            if plan.get("schema") == protocol.SCHEMA:
                require(
                    own.get("backbone_id") == rival.get("backbone_id"), "rival checkpoint differs"
                )
            fidelity_name = _controlled_card(root, compare, bind)
            if fidelity_name:
                require(
                    rival.get("fidelity_id", rival.get("arm_id"))
                    in (compare["fidelity_id"], fidelity_name),
                    "rival arm not linked to frozen implementation",
                )
            require(
                all(
                    own[k] == rival[k]
                    for k in (
                        "metric_name",
                        "direction",
                        "eval_panel_id",
                        "protocol_fingerprint",
                        "n_samples",
                        "track",
                    )
                ),
                "unmatched protocol or denominator",
            )
            b = rival["score"]
            require(
                math.isclose(proof["rival"] * unit, b, abs_tol=tolerance, rel_tol=0),
                "rival score differs from replay",
            )
        if plan.get("schema") == protocol.SCHEMA:
            _link_samples(root, own, rival if source == "controlled" else None, linked_cert, bind)
            verification = plan["panels"][compare["panel"]].get("verification")
            if verification:
                expected_paths = [verification["panel"], verification["predictions"]]
                if source == "controlled":
                    expected_paths.append(verification["controls"][compare["id"]])
                actual = linked_cert.get("input_order") or list(linked_cert["inputs"])
                expected_kind = verification["scorer"]
                require(
                    (
                        proof["check"] == expected_kind
                        or proof["check"] in ("paired_" + expected_kind, "single_" + expected_kind)
                    )
                    and [ev.local(root, k) for k in expected_paths]
                    == [ev.local(root, k) for k in actual[: len(expected_paths)]],
                    "claim does not use the frozen predictions and scoring rule",
                )
        precision = c.get("rival_precision", c["precision"])
        rival_cell = locate(c["rival_cell"], True, (b, precision))
        require(ours_cell != rival_cell, "distinct table cells required")
        delta = direction * (a - b)
        resolution = min(c["precision"], precision)
        shown = direction * (round(a, resolution) - round(b, resolution))
        require(
            c["relation"] == ("win" if shown > 0 else "loss" if shown < 0 else "tie"),
            "claim direction disagrees with comparable printed precision",
        )
        test = None
        if source == "controlled" and any(_inferential_fields(c)):
            require(
                plan.get("schema") == protocol.SCHEMA,
                "paired statistics need a frozen structured panel",
            )
            test = _controlled_statistics(root, plan["panels"][compare["panel"]], c, by_id, bind)
        agreement = proof.get("zero_degradation_audit") if source == "controlled" else None
        bindings.append((c, shown, own["direction"], ours_cell, rival_cell, test, agreement))
        trace.append(
            dict(
                id=c["id"],
                statement=claim,
                ours=a,
                other=b,
                source=source,
                neighbor=c["neighbor"],
                citation=compare["citation"],
                signed_advantage=delta,
                check=c["check_id"],
                panel=own["eval_panel_id"],
                displayed_relation=c["relation"],
                paired_statistics=test,
                zero_degradation_audit=agreement,
                evidence=(linked_cert.get("input_order") or list(linked_cert["inputs"]))[
                    : 2 if source == "reported" else 3
                ],
            )
        )
    require(
        covered == neighbors.keys(),
        "missing frozen comparisons: " + str(sorted(neighbors.keys() - covered)),
    )
    require(
        all(ev.digest(ev.local(root, key)) == val for key, val in files.items()),
        "evidence changed during claim check",
    )
    from . import statements

    coverage = statements.check(root, paper_sources, bindings)
    require(paper_sources == _paper_sources(root), "manuscript changed during inspection")
    return dict(files=files, trace=trace, statement_coverage=coverage)


@ev.checked
def audit(project, source=None):
    if source is not None:
        return ev.serialized(_audit)(project, source)
    return _audit(project)


def _audit(project, source=None):
    target = project / "paper/CLAIMS.json"
    doc = loads((source if source else ev.local(project, "paper/CLAIMS.json")).read_bytes())
    state = inspect(project, doc)
    if source:
        require(
            not target.exists() or target.resolve() != source.resolve(), "use separate source file"
        )
        require(not target.is_symlink(), "unexpected symlink")
        if target.exists():
            folder = project / ".atlas-autopilot/claim-history"
            require(not folder.is_symlink(), "linked claim history")
            folder.mkdir(exist_ok=True)
            old = folder / (ev.digest(target) + ".json")
            require(
                not old.is_symlink() and (not old.exists() or ev.digest(old) == ev.digest(target)),
                "claim history differs from original",
            )
            if not old.exists():
                with old.open("xb") as f:
                    f.write(target.read_bytes())
        ev.atomic(target, dict(claims=doc["claims"], **state))
    else:
        require(
            doc["files"] == state["files"]
            and doc["trace"] == state["trace"]
            and doc.get("statement_coverage") == state["statement_coverage"],
            "claim sources changed, redo review",
        )
    return ev.outcome(
        [],
        trace=state["trace"],
        bound_files=len(state["files"]),
        statement_coverage=state["statement_coverage"],
        sha256=ev.digest(target),
    )


def template(project):
    plan = loads(ev.local(project, ".atlas-autopilot/BENCHMARK_ANCHOR.json").read_bytes())["plan"]
    ev.validate_plan(plan)
    ref = dict(file="paper/main.tex", line=None, quote="")
    arm = dict.fromkeys(("arm_id", "track", "metric_name", "eval_panel_id"), "")
    claims = []
    for item in plan["neighbors"]:
        if not item["main"]:
            continue
        row = dict(
            id=item["id"],
            neighbor=item["id"],
            track=item["track"],
            statement=ref,
            ours_cell=ref,
            rival_cell=ref,
            counter=dict(file="", line=None, quote=""),
            boundary="",
            falsifier="",
            relation="",
            ours=arm,
            check_id="",
            precision=None,
            multiplier=None,
        )
        if item["track"] == "reported":
            row.update(
                citation=item["citation"],
                reported_value=item.get("reported_value"),
                excerpt=item.get("excerpt") or dict(file="", line=None, quote=""),
            )
            if item.get("source_precision") is not None:
                row.update(rival_precision=item["source_precision"])
        else:
            row.update(rival=arm)
            if (
                plan.get("panels", {})
                .get(item.get("panel"), {})
                .get("verification", {})
                .get("scorer")
                in ev.TEMPORAL
            ):
                row["rival_check_id"] = ""
        claims.append(row)
    return dict(claims=claims)
