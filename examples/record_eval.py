"""A complete CPU example with explicit single-source provenance and one abstention."""
from pathlib import Path
import json
import tempfile

import atlas_dl_lean as dl_lean


def prepare(project):
    (project/"dev.jsonl").write_text('{"id":0,"label":"b"}\n')
    (project/"panel.jsonl").write_text("".join(json.dumps(dict(id=i,label="a"))+"\n" for i in range(1,5)))
    (project/"score.py").write_text("def exact(a,b): return a == b\n")
    (project/"reference.txt").write_text("Table 1. Public example\nStrong 0.75\nSimple 0.50\n")
    return dict(task="Classification",protocol="Same protocol for every method",cutoff="2026-12-01",
                search="Synthetic comparator cards",dataset="sample",split="validation",backbone="model-a",
                train_data="none",budget="one pass",prompt_decode="fixed-input",evaluator="exact",
                statistical_unit="item",metric_name="accuracy",unit="fraction",direction="higher",unit_key="id",
                scorer="exact",eval_panel_id="sample-validation",protocol_fingerprint="sample-validation-1",
                publication="Public example",table="Table 1",source="reference.txt",header_line=1,matched=True,
                development="dev.jsonl",panel="panel.jsonl",evaluator_path="score.py",arena_class="synthetic_or_dev",
                published_strong=dict(id="Strong",work_id="method-a",line=2,reason="Closest candidate"),
                minimal=dict(id="Simple",work_id="method-b",line=3,reason="Simple external alternative"))


def run(project):
    recipe = prepare(project)
    with dl_lean.record_eval(project, recipe, "predictions.jsonl") as path:
        with path.open("x") as f:
            for i in range(1,5):
                print(json.dumps(dict(id=i,prediction="a" if i<4 else None)),file=f)
    return json.loads((project/"run_receipt.json").read_text())


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(run(Path(folder)),indent=2))
