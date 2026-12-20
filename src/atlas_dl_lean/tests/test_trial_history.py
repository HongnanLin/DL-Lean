"""Try to lose failed attempts, alter a family, or reuse a stale statistical receipt."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest

from atlas_dl_lean import evidence as ev, track_eval, truth_check as tc
from atlas_dl_lean.core import ledger, stats
from atlas_dl_lean.tests.test_prior_art import command


class TrialHistory(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p=Path(d.name).resolve()
        (self.p/"panel").write_text("frozen measured dataset")
        self.sha=ev.digest(self.p/"panel")
        self.signature="a"*40

    def record(self,i):
        return ledger.append_trial(self.p,panel_sha256=self.sha,config={"index":i},
                                   commit=self.signature,exit_code=int(i%3==0),metric=i*.01)

    def family(self,n=8):
        return dict(panel_sha256=self.sha,comparisons=[dict(name="winning trial",items=[
            dict(cluster_id=i,ours=1,base=0) for i in range(n)])])

    def test_counts_failed_and_abandoned(self):
        self.record(1)
        with self.assertRaises(RuntimeError):
            with track_eval(self.p,panel="panel",config={}):
                raise RuntimeError("no score")
        with self.assertRaises(ValueError):
            with track_eval(self.p,panel="panel",config={}):
                pass
        ticket=ledger.begin_trial(self.p,panel_sha256=self.sha,config={})
        info=ledger.summary(self.p,self.sha)
        self.assertEqual((info["k_ledger"],info["pending_trials"],info["failed_trials"]),(4,1,2))
        ledger.finish_trial(self.p,ticket["trial_id"],exit_code=-9)
        with self.assertRaises(ValueError):
            ledger.finish_trial(self.p,ticket["trial_id"],exit_code=0,metric=1)
        self.assertEqual(ledger.summary(self.p,self.sha)["failed_trials"],3)

    def test_serialized_concurrent_append(self):
        with ThreadPoolExecutor(max_workers=8) as executor:
            rows=list(executor.map(self.record,range(24)))
        self.assertEqual(sorted(r["sequence"] for r in rows),list(range(1,25)))
        self.assertEqual(ledger.summary(self.p,self.sha)["k_ledger"],24)

    def test_tip_truncation_partial_records_aliases_and_rewrite(self):
        self.record(1)
        self.record(2)
        file=self.p/ledger.FILE
        data=file.read_bytes()
        for bad in (b"",data[:-4],data.splitlines(keepends=True)[0],data.replace(b'"metric":0.01',b'"metric":0.99')):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                file.write_bytes(bad)
                ledger.summary(self.p,self.sha)
        file.write_bytes(data)
        (self.p/"alias").hardlink_to(file)
        with self.assertRaises(ValueError):
            self.record(3)
        d=self.p/"other"
        d.mkdir()
        (d/ledger.FILE).symlink_to(file)
        with self.assertRaises(ValueError):
            ledger.summary(d,self.sha)

    def test_automatic_adjustment_and_stale_proof(self):
        self.record(1)
        path=self.p/"data"/"spec"
        path.parent.mkdir()
        ev.atomic(path,self.family())
        self.assertTrue(stats.run_stats_check(path,n_boot=100)["all_significant"])
        self.assertTrue(tc.certify(self.p,"stats_check",["data/spec"])["certified"])
        for i in range(2,21):
            self.record(i)
        ledger.append_trial(self.p,panel_sha256="f"*64,config={},commit=self.signature,exit_code=0,metric=1.)
        self.assertEqual(ev.certificates(self.p)["status"],"fail")
        result=stats.run_stats_check(path,n_boot=100)
        self.assertEqual((result["k_ledger"],result["undisclosed_trials"]),(20,19))
        t=result["comparisons"][0]
        self.assertEqual((t["p_unrounded"],t["p_holm"],t["p_bh_fdr"]),(.0078125,.15625,.15625))
        self.assertFalse(result["all_significant"])
        ev.atomic(path,dict(self.family(),k_claimed=32))
        self.assertEqual(stats.run_stats_check(path,n_boot=100)["comparisons"][0]["p_holm"],.25)
        for fields in ({"k_claimed":False},{"panel_sha256":"0"*64},{"panel_sha256":None}):
            ev.atomic(path,{**self.family(),**fields})
            with self.assertRaises(ValueError):
                stats.run_stats_check(path,n_boot=100)

    def test_batched_bootstrap_matches_every_draw_and_following_permutation(self):
        for n in (2,3,7,8,15,16,17,31,32,33,100,129,257,513,2049):
            with self.subTest(groups=n):
                a,b=random.Random(2026),random.Random(2026)
                sums=[(-1)**j * (j+.37)/(n-j) for j in range(n)]
                weights=[(j+.1)/(j+1) for j in range(n)]
                expected=stats._scalar_bootstrap(sums,weights,603,a)
                actual=stats._bootstrap(sums,weights,603,b)
                self.assertEqual(expected,actual)
                self.assertEqual(a.getstate(),b.getstate())
                self.assertEqual([a.random() for _ in range(19)],[b.random() for _ in range(19)])

    def test_implicit_p_one_matches_explicit_family(self):
        rng=random.Random(7)
        for i in range(1,20):
            data=[rng.random()*.02 for _ in range(i)]
            for f in (stats._holm_bonferroni,stats._bh_fdr):
                self.assertEqual(f(data,i+17),f(data+[1.]*17)[:i])
                self.assertEqual(len(f(data,10**8)),i)
                with self.assertRaises(ValueError):
                    f(data,i-1)

    def test_cli_and_fresh_metric(self):
        ev.atomic(self.p/"config",dict(epochs=10))
        base=["track-eval","--project",self.p,"--config","config","--panel","panel","--metric","m.json#/scores/0",
              "--",sys.executable,"-B","-c"]
        self.assertEqual(command(*base,"raise SystemExit(17)",expected=2)["exit_code"],17)
        result=command(*base,"import json;json.dump(dict(scores=[17.5]),open('m.json','w'))")
        self.assertEqual(result["trial"]["metric"],17.5)
        self.assertEqual(result["trial"]["event"],"finish")
        with self.assertRaises(ValueError):
            command(*base,"pass")
        self.assertEqual(ledger.summary(self.p,self.sha)["failed_trials"],1)

    def test_invalid_metric_and_changed_panel(self):
        with self.assertRaises(ValueError):
            with track_eval(self.p,panel="panel",config={}) as result:
                result["metric"]=float("nan")
        with self.assertRaises(ValueError):
            with track_eval(self.p,panel="panel",config={}) as result:
                (self.p/"panel").write_text("changed")
                result["metric"]=1.
        info=ledger.summary(self.p,self.sha)
        self.assertEqual((info["k_ledger"],info["failed_trials"]),(2,2))
