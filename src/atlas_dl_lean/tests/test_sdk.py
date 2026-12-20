"""Functional extension, integrity and software compatibility tests. CPU only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from atlas_dl_lean import arena, evidence as ev, obligations, record_eval, truth_check
from atlas_dl_lean.core import documents, gate
from atlas_dl_lean.core.plugin_api import Registry, PolicyHook, ScorerPlugin, TaskPlugin
from atlas_dl_lean.core.obligations import derive
from atlas_dl_lean.plugins.legacy_proofs import PREVIOUS, PUBLIC_022, STATS_100, comparable
from atlas_dl_lean.tests import test_arena


class SDK(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = p = Path(tmp.name).resolve()
        self.d = p/".atlas-autopilot"
        (p/"dev").write_text('{"id":0,"label":"z","video_id":"dev-video"}\n')
        (p/"panel.jsonl").write_text("".join(json.dumps(dict(id=i,label="z",video_id=str(i//2)))+"\n"
                                                 for i in range(1,5)))
        (p/"eval.py").write_text("def compare(a,b): return a==b\n")
        (p/"source.txt").write_text("Table 1. Source\nStrong 70.00\nNaive 50.00\n")
        self.cfg = dict(task="Classification",protocol="Matched",cutoff="2026-12-01",search="two baselines",
                dataset="sample",split="dev",backbone="m",train_data="none",budget="one pass",
                prompt_decode="fixed-input",evaluator="exact",statistical_unit="video",metric_name="accuracy",
                unit="percent",direction="higher",unit_key="video_id",scorer="exact",
                eval_panel_id="demo",protocol_fingerprint="demo-1",publication="Source",table="Table 1",
                source="source.txt",header_line=1,matched=True,development="dev",panel="panel.jsonl",
                evaluator_path="eval.py",arena_class="synthetic_or_dev",
                published_strong=dict(id="Strong",work_id="s",line=2,reason="closest"),
                minimal=dict(id="Naive",work_id="n",line=3,reason="simplest"))

    @staticmethod
    def write(path, preds=("z","z",None,"y")):
        path.write_text("".join(json.dumps(dict(id=i,prediction=x,raw=str(x)))+"\n"
                                for i,x in enumerate(preds,1)))

    def test_success_cluster_and_pair(self):
        self.write(self.p/"other",("y","z","z","y"))
        ev.atomic(self.p/"recipe.json",self.cfg)
        with record_eval(self.p,"recipe.json","out",baseline_path="other") as path:
            self.write(path)
        r = documents.loads((self.p/"run_receipt.json").read_bytes())
        self.assertEqual((r["score"], r["unanswered"],r["n_clusters"],r["n"]), (50,1,3,4))
        self.assertEqual((r["counts"]["win"],r["counts"]["loss"]), (1,1))
        self.assertEqual(r["watermark"],"[DEV_ONLY]")
        self.assertFalse(r["verified"])
        self.assertEqual(obligations.inspect(self.p)["status"],"pass")
        self.write(path, ("z",)*3)
        self.assertEqual(obligations.inspect(self.p)["status"],"fail")

    def test_interruption_consumes_access_and_cannot_restart(self):
        with self.assertRaises(RuntimeError):
            with record_eval(self.p,self.cfg,"failed"):
                raise RuntimeError("aborted")
        self.assertEqual(documents.loads((self.d/"EVAL_ATTEMPT.json").read_bytes())["status"],"failed")
        with self.assertRaises(ValueError):
            with record_eval(self.p,self.cfg,"later"):
                self.fail()
        self.assertFalse((self.d/"RESULTS_BOARD.json").exists())

    def test_tamper_inflight(self):
        with self.assertRaises(ValueError):
            with record_eval(self.p,self.cfg,"out") as path:
                self.write(path)
                (self.p/"dev").write_text('{"id":1}\n')
        self.assertFalse((self.p/"run_receipt.json").exists())

    def test_refuse_symlinks_occupied_and_escape(self):
        (self.p/"here").symlink_to(self.p)
        for output in ("../oops","here/ok","panel.jsonl","run_receipt.json",".invalid"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                with record_eval(self.p,self.cfg,output):
                    self.fail()
        self.assertFalse(self.d.exists())

    def test_no_silent_origin_inference(self):
        for kw in (dict(matched=False),dict(arena_class="unknown"),dict(unexpected=1)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                with record_eval(self.p,dict(self.cfg,**kw),"out"):
                    self.fail()
        self.assertFalse(self.d.exists())

    def test_pinned_legacy_result_still_requires_full_recompute(self):
        self.write(self.p/"out")
        truth_check.certify(self.p,"single_exact",["panel.jsonl","out"])
        row=ev.cert_rows(self.p)[0]
        p=self.p/row["evidence_file"]
        data=documents.loads(p.read_bytes())
        for digest,score,valid in ((PREVIOUS["single_exact"],.5,True),
                                    (PREVIOUS["single_exact"],.75,False),
                                    (PUBLIC_022["single_exact"],.5,True),
                                    (PUBLIC_022["single_exact"],.75,False),
                                    (PUBLIC_022["paired_exact"],.5,False),("1"*64,.5,False)):
            ev.atomic(p,dict(data,scorer_sha256=digest,ours=score))
            row["sha256"]=ev.digest(p)
            if valid:
                self.assertEqual(ev.replay(self.p,row)["ours"],.5)
            else:
                with self.assertRaises(ValueError):
                    ev.replay(self.p,row)

    def test_archived_statistics_normalize_only_the_known_scorer(self):
        current = dict(scorer_sha256="0"*64, p_holm=.15625)
        old = dict(scorer_sha256=STATS_100, p_holm=.15625)
        self.assertEqual(comparable("stats_check", current, old), old)
        self.assertNotEqual(comparable("stats_check", current, dict(old, p_holm=.01)),
                            dict(old, p_holm=.01))
        self.assertEqual(comparable("single_exact", current, old), current)
        self.assertEqual(comparable("stats_check", current, dict(old, scorer_sha256="1"*64)), current)

    def test_registry_separation_and_input_changes(self):
        r=Registry().register(TaskPlugin("basic",("development","panel")))
        self.assertEqual(derive(r,["basic"],fixed=["lock"]),{"development","panel","lock"})
        r.register(PolicyHook("limit", lambda x: {"status":"fail","detail":"budget"}))
        self.assertEqual(gate.evaluate({"a":{"status":"pass"}},registry=r,policies=["limit"])[0],
                         ["limit: budget"])
        bad=ScorerPlugin("evil",1,lambda path:path.write_text("mutated") and {"status":"pass"})
        r.register(bad)
        with self.assertRaises(ValueError):
            r.register(bad)
        r.seal()
        with self.assertRaises(ValueError):
            r.register(PolicyHook("more",lambda _:{}))
        with self.assertRaises(ValueError):
            r.score("evil",[self.p/"dev"])
        self.assertNotIn("evil",ev.REGISTRY)

    def test_paths(self):
        for value in ("api_token/path.py","token/f.py","base/refresh-token/ok","confidential/access_token/test.py",
                      "auth.toml","password.txt","code/id_rsa","file/token.json"):
            self.assertTrue(ev.PRIVATE.search(value),value)
        for value in ("word_level_token/measure.py","tokenize/algorithm.py"):
            self.assertFalse(ev.PRIVATE.search(value),value)


class Policies(unittest.TestCase):
    def test_policy_is_explicit_and_bounded(self):
        f=test_arena.Arena()
        self.addCleanup(f.doCleanups)
        f.setUp()
        f.pred("upper",61,fire=12)
        header=dict(schema=arena.CURRENT["ceiling_probe"])
        base=f.probe_check(**header)
        self.assertEqual(base["status"],"pass")
        self.assertEqual(base["headroom_pp"],1)
        warn=f.probe_check(**header,policy=dict(min_headroom_pp=1.5))
        self.assertTrue(warn["diagnostics"])
        self.assertEqual(warn["status"],"pass")
        hard=f.probe_check(**header,policy=dict(min_headroom_pp=1.5,action="block"))
        self.assertEqual(hard["status"],"fail")
        s=dict(schema=arena.CURRENT["template_shift"])
        self.assertEqual(f.shift_check(**s)["status"],"pass")
        self.assertEqual(f.shift_check(**s,policy=dict(min_fire_rate=.2,action="block"))["status"],"fail")
        for val in (None,True,-1,1.5,"1"):
            with self.subTest(val=val),self.assertRaises(ValueError):
                f.shift_check(**s,policy=dict(min_fire_rate=val))
