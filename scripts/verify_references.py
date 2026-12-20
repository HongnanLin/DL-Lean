"""Offline public panel controls. Only digests and counts are reported."""

import argparse
import json
from pathlib import Path
import tempfile

from atlas_dl_lean import evidence as ev, obligations, reference_panels as ref
from atlas_dl_lean.documents import loads

PUBLIC = {
    "gsm8k-test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "qvhighlights-val": "f668a1eaea156ec5315e14718999cea043a8cf948d3cafbd8e8d655318c3cd02",
}


def check(name, source, target):
    key = "gsm8k-test" if name.startswith("gsm") else "qvhighlights-val"
    sha = ev.digest(source)
    if sha != PUBLIC[key]:
        raise ValueError(f"unexpected pinned input {key}")
    original = ref.check(name, source)
    rows = [loads(line) for line in source.read_bytes().splitlines() if line.strip()]

    def write(records):
        target.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))

    if key == "gsm8k-test":
        rows = [
            dict(
                id=i,
                question=r["question"],
                label=r["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
            )
            for i, r in enumerate(rows)
        ]
        changed = dict(rows[0], label="981237654")
        groups = len({r["question"] for r in rows})
    else:
        groups = obligations._independent(
            rows,
            "vid",
            dict(
                statistical_unit="video",
                verification=dict(scorer="temporal_hl" if name.endswith("hl") else "temporal_mr"),
            ),
        )
        if groups != 474:
            raise ValueError("unexpected video clusters")
        if name.endswith("mr"):
            changed = dict(rows[0], relevant_windows=[[0, 0.12345]])
        else:
            ratings = rows[0]["saliency_scores"]
            changed = dict(
                rows[0], saliency_scores=[[(n + 1) % 5 for n in ratings[0]], *ratings[1:]]
            )
    write(reversed(rows))
    if ref.check(name, target) != original:
        raise ValueError("reference unexpectedly depends on JSONL order or formatting")
    for variant in (
        rows[:-1],
        [rows[1], *rows[1:]],
        [changed, *rows[1:]],
        [dict(rows[0], weight=2), *rows[1:]],
    ):
        write(variant)
        try:
            ref.check(name, target)
        except ValueError:
            continue
        raise ValueError("altered panel passed")
    return dict(
        panel=name,
        n=len(rows),
        units=groups,
        source_sha256=sha,
        canonical_sha256=original["content_sha256"],
        intact=True,
        reordered=True,
        rejected_variants=4,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gsm8k", type=Path)
    parser.add_argument("qvhighlights", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        results = [
            check(
                name,
                args.gsm8k if name.startswith("gsm") else args.qvhighlights,
                Path(tmp) / "panel.jsonl",
            )
            for name in ref.PANELS
        ]
    print(json.dumps(dict(status="pass", panels=results), indent=2))
