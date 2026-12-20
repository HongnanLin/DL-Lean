"""A fixed synthetic comparison with one versus twenty recorded attempts."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas_dl_lean import track_eval
from atlas_dl_lean.core.stats import run_stats_check


def run(project: Path) -> dict:
    # Each item is its own independent cluster. B wins all eight paired comparisons.
    panel = project / "panel.jsonl"
    panel.write_text("".join(json.dumps({"id": i, "label": 1}) + "\n" for i in range(8)))
    items = [{"cluster_id": i, "ours": 1, "base": 0} for i in range(8)]
    spec = project / "family.json"
    spec.write_text(json.dumps({
        "panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(),
        "comparisons": [{"name": "selected run", "items": items}],
    }))

    rows = []
    for trial in range(1, 21):
        with track_eval(project, panel=panel.name, config={"trial": trial}) as result:
            result["metric"] = 1.0 if trial == 1 else 0.5
        if trial in (1, 20):
            report = run_stats_check(spec, n_boot=100)
            pair = report["comparisons"][0]
            rows.append({
                "attempts": report["k_ledger"],
                "raw_p": pair["p_unrounded"],
                "holm_p": pair["p_holm"],
                "significant": report["all_significant"],
            })
    return {"synthetic": True, "clusters": 8, "results": rows}


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(run(Path(folder).resolve()), indent=2))
