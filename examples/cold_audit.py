"""Synthetic four-row CPU dry run. No agent is contacted. No review is supplied."""
from __future__ import annotations

import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

from atlas_dl_lean import truth_check
from atlas_dl_lean.engines.l4_cold_audit import FILE
from atlas_dl_lean.plugins.atlas_platform import cold


def demo(folder):
    # Use the adjacent, bundled example even when Python omits the script directory (-I or -P).
    run = run_path(str(Path(__file__).resolve().with_name("record_eval.py")))["run"]
    receipt = run(folder)
    result = cold.create(folder)
    bundle = cold.read_current(folder, "submission")
    brief = truth_check.build_bounty_brief(folder, scope="submission", target_id="paper", inputs=[FILE])
    assert receipt["unanswered"] == 1 and receipt["n"] == 4
    assert "[DEV_ONLY]" in result["alerts"] and not result["verified"]
    assert bundle["L3"]["panels"][0]["history"]["k_ledger"] == 1
    assert "cold_bundle=" + bundle["bundle_sha256"] in brief["bounty_brief"]
    assert len(result["review_template"]["top_3_kill_reasons"]) == 3
    return dict(receipt_score=receipt["score"], n=receipt["n"], unanswered=receipt["unanswered"],
                trials=bundle["L3"]["panels"][0]["history"]["k_ledger"], alerts=result["alerts"],
                review_template=result["review_template"], verified=result["verified"])


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(demo(Path(tmp)), indent=2))
