"""Conservative comparison statements and unbound result detection.

A proof includes the complete claim line and table cells. We never infer a
positive verdict from an unparsed paraphrase. The scanner is a backstop for
unregistered results, not natural language entailment for arbitrary manuscripts.
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
import unicodedata

from .evidence import require

_VERBS = {
    "win": (
        "beat",
        "beats",
        "exceed",
        "exceeds",
        "outperform",
        "outperforms",
        "surpass",
        "surpasses",
        "lead",
        "leads",
        "improve over",
        "优于",
        "领先",
        "超过",
        "超越",
        "击败",
        "高于",
    ),
    "loss": (
        "trail",
        "trails",
        "lag behind",
        "lags behind",
        "underperform",
        "underperforms",
        "lose to",
        "loses to",
        "落后于",
        "落后",
        "逊于",
        "低于",
        "不及",
    ),
    "tie": ("match", "matches", "tie", "ties", "tie with", "ties with", "追平", "持平于"),
}
_SIGNIFICANCE = re.compile(
    r"\b(?:significant(?:ly)?|p\s*[=<>]|confidence interval|CI\s*95)\b|显著|置信区间", re.I
)
_REPORT = re.compile(
    r"\b(?:outperform\w*|surpass\w*|beat[s]?|achiev\w*|attain\w*|trail[s]?|exceed[s]?|"
    r"underperform\w*|outstrip\w*|state.of.the.art|sota|significant(?:ly)?|"
    r"accuracy|mAP|mIoU|R@?1|wins?|lags? behind|leads?|matches|gains?|improves?|"
    r"we (?:reach(?:ed)?|scor(?:e|ed)|obtain(?:ed)?|set))\b"
    r"|达到|取得|准确率|超越|优于|领先|落后|显著|提升|超过|击败|刷新|提高|胜过|追平|优胜",
    re.I,
)
_NUM = re.compile(
    r"(?<![\w.])[+\-−]?(?:\d+\.\d+|\d+(?=\s*(?:%|pp\b|points?\b|分)))|(?:\d+\.\d+|\d+%)"
)
_MARKUP = re.compile(
    r"\\(?:cite\w*|ref|eqref|label|pageref|url|includegraphics)(?:\[[^]]*\])?\{[^}]*\}"
)


def _plain(text):
    text = unicodedata.normalize("NFKC", text).replace(r"\%", "%").replace(r"\_", "_")
    text = re.sub(r"\\(?:textbf|textit|emph|texttt|mathrm|mathbf)\{([^{}]*)\}", r"\1", text)
    return " ".join(text.replace("$", "").split())


def _relation(clause, other, direction):
    """Return relation and literal point margin. Unknown prose stays unverified."""
    clause = re.sub(
        r"^(?:we|ours|our method|our model|our approach)\s+|^(?:我们的方法|我们|本方法)",
        "",
        clause.strip(),
        flags=re.I,
    ).strip()
    name = re.escape(_plain(other))
    for relation, verbs in _VERBS.items():
        for verb in verbs:
            v = re.escape(verb)
            gap = r"\s+" if verb.isascii() else r"\s*"
            pattern = (
                v + gap + name + r"(?:\s*(?:by\s+)?(\d+(?:\.\d+)?)\s*(?:points?|pp|分|个百分点))?"
            )
            hit = re.fullmatch(pattern, clause, re.I)
            if hit:
                if direction == "lower" and verb in ("高于", "低于", "exceed", "exceeds"):
                    relation = "loss" if relation == "win" else "win"
                return relation, float(hit[1]) if hit[1] else None
    if re.fullmatch(r"(?:与|和)\s*" + name + r"\s*持平", clause):
        return "tie", None
    return None


_ZERO = re.compile(
    r"\b(?:no|zero)[ -](?:regression|degradation|loss)\b|无退化|零退化|零损失|(?:输出|文本|逐字|回答)完全一致|一字不差",
    re.I,
)
_AGREEMENT = re.compile(
    r"\s*\((\d+)/(\d+)\s*(?:decision flips|翻转),\s*(\d+)/(\d+)\s*(?:identical raw outputs|原文一致)\)$",
    re.I,
)


def _statement(line, items, where):
    clauses = re.split(
        r"(?:\s*,?\s+\b(?:but|and|while)\b\s+|[,，]?\s*(?:但|并且|同时|且))",
        line.strip().rstrip(".。"),
        flags=re.I,
    )
    remaining = list(items)
    for clause in clauses:
        matches = []
        simple, significance = re.subn(
            r"^((?:we|ours|our method|our model|our approach)\s+)significantly\s+|^((?:我们的方法|我们|本方法)?)显著",
            lambda m: m[1] or m[2] or "",
            clause.strip(),
            count=1,
            flags=re.I,
        )
        require(not _SIGNIFICANCE.search(simple), f"{where}: unsupported statistical statement")
        agreement = _AGREEMENT.search(simple)
        if agreement:
            simple = simple[: agreement.start()].strip()
        for item in remaining:
            parsed = _relation(simple, item["neighbor"], item["direction"])
            if parsed:
                matches.append((item, parsed))
        require(
            len(matches) == 1,
            f"{where}: unverified comparison '{clause[:140]}'. Use one explicit claim e.g. We trail A.",
        )
        item, (relation, margin) = matches[0]
        if agreement:
            info = item.get("agreement") or {}
            require(
                tuple(map(int, agreement.groups()))
                == (
                    info.get("decision_flips"),
                    info.get("n"),
                    info.get("raw_text_identical_count"),
                    info.get("n"),
                ),
                f"{where}: decision flips or raw text agreement not supported by paired evidence",
            )
        require(
            item["relation"] == relation,
            f"{where}: prose reverses the printed comparison with {item['neighbor']}",
        )
        if significance:
            stat = item["test"]
            require(
                stat and stat["survives_holm_005"] and stat["ci95_excludes_zero"],
                f"{where}: claimed significance needs a replayed cluster interval and Holm test",
            )
            lower, upper = stat["cluster_ci95"]
            if item["direction"] == "lower":
                lower, upper = -upper, -lower
            require(
                (relation == "win" and lower > 0) or (relation == "loss" and upper < 0),
                f"{where}: significance does not agree with direction",
            )
        if margin is not None:
            require(
                math.isclose(margin, abs(item["shown"]), abs_tol=1e-9, rel_tol=0),
                f"{where}: margin differs from printed values",
            )
        remaining.remove(item)
    require(not remaining, f"{where}: comparison missing from prose")


def check(root, sources, bindings):
    statements = defaultdict(list)
    cells = defaultdict(set)
    # A correctly transcribed number on the wrong method row is not evidence.
    comparators = {_plain(c["neighbor"]).casefold() for c, *_ in bindings}

    def label(ref):
        file, i, span = ref
        prefix = _plain(sources[file][i - 1][: span[0]])
        first = prefix.split("&", 1)[0].strip(" :|").casefold()
        return (
            first
            if first in comparators or first in {"ours", "our method", "本文", "我们的方法"}
            else None
        )

    for claim, shown, direction, own, other, test, agreement in bindings:
        ours_label, other_label = label(own), label(other)
        require(
            ours_label not in comparators
            and (other_label is None or other_label == _plain(claim["neighbor"]).casefold()),
            "table row labels disagree with the bound comparison",
        )
        ref = claim["statement"]
        key = ((root / ref["file"]).resolve(), ref["line"])
        statements[key].append(
            dict(
                neighbor=claim["neighbor"],
                relation=claim["relation"],
                direction=direction,
                shown=shown,
                quote=ref["quote"],
                test=test,
                agreement=agreement,
            )
        )
        for path, i, span in (own, other):
            cells[path, i].add(tuple(span))
    for (path, i), group in statements.items():
        where = f"{path.relative_to(root)}:{i}"
        line = _plain(sources[path][i - 1])
        require(
            all(_plain(item["quote"]) == line for item in group),
            f"{where}: quote the entire statement line",
        )
        _statement(line, group, where)
    errors = []
    total = 0
    for path, lines in sources.items():
        table = False
        prior = ""
        for i, raw in enumerate(lines, 1):
            total += 1
            if (path, i) in statements:
                prior = ""
                continue
            if re.search(r"\\begin\{(?:tabular\*?|array|longtable)\}", raw):
                table = True
            residual = raw
            for start, end in sorted(cells.get((path, i), ()), reverse=True):
                residual = residual[:start] + " " + residual[end:]
            line = _plain(_MARKUP.sub(" ", residual))
            pair = prior + " " + line
            if _ZERO.search(pair):
                errors.append(
                    f"{path.relative_to(root)}:{i} (report decision flips and raw text agreement)"
                )
            in_cell = (path, i) in cells
            number = bool(_NUM.search(line))
            # A cited cell cannot conceal another quantitative result or a prose claim.
            numeric_row = (table or "&" in line or in_cell) and (
                number or bool(re.search(r"(?:^|&)\s*[+-]?\d+(?:\s*(?:&|\\\\|$))", line))
            )
            extra = _REPORT.search(line) and not (in_cell and line.casefold() in {"ours", "ours %"})
            if (
                not in_cell
                and number
                and re.search(r"\bours\b|我们的方法|\d\s*%|(?<![\w])(?:AP|F1|R[15])\b", line, re.I)
            ):
                extra = True
            full_statement = bool(re.search(r"\b(?:we|our|ours)\b|我们|本文", pair, re.I))
            if (
                numeric_row
                or (extra and (number or full_statement or _SIGNIFICANCE.search(line)))
                or (
                    not in_cell and (number or re.search(r"\b\d+\b", line)) and _REPORT.search(pair)
                )
                or (
                    not in_cell
                    and re.search(
                        r"\b(?:sota|state.of.the.art|outperforms?|surpasses?|beats?)\b|优于|领先|超过",
                        line,
                        re.I,
                    )
                )
            ):
                errors.append(f"{path.relative_to(root)}:{i}")
            prior = "" if in_cell or not line or line.endswith((".", "。")) else line
            if re.search(r"\\end\{(?:tabular\*?|array|longtable)\}", raw):
                table = False
    require(not errors, "unregistered or ambiguous result lines: " + ", ".join(errors[:16]))
    return {
        "files_checked": len(sources),
        "lines_checked": total,
        "statement_lines": len(statements),
        "cells": sum(len(s) for s in cells.values()),
        "profile": "explicit-comparisons@1",
    }
