"""Local optimizer boundaries, cross-shard checks, real autograd and closed event slices."""
import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from atlas_dl_lean import training, evidence as ev, obligations, truth_check
from atlas_dl_lean.engines import l1_property, l1_train_trace as monitor
from atlas_dl_lean.tests import training_case
from atlas_dl_lean.tests.test_prior_art import command

try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch,"CPU torch needed")
class Trace(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(8)

    def collect(self, fault="", *, project=None, shard="local", ema=False, dtype=None, total=12):
        model=torch.nn.Linear(8,3,device="cpu",dtype=dtype or torch.float32)
        model.bias.requires_grad_(False)
        opt=torch.optim.SGD([model.weight],lr=.01)
        shadow=copy.deepcopy(model) if ema else None
        trace=training.LightweightTrainTrace(model,total_steps=total,optimizer=opt,
            expected_lr=lambda n:.01,ema_model=shadow,ema_decay=.5 if ema else None,shard_id=shard,
            project=project,max_grad_norm=50.)
        for step in range(1,total+1):
            opt.zero_grad(set_to_none=True)
            x=torch.ones((2,8),dtype=model.weight.dtype)
            loss=model(x).sum()
            loss.backward()
            now=fault if step==10 else ""
            if now=="zero":
                model.weight.grad.zero_()
            if now=="nan":
                model.weight.grad[0,0]=float("nan")
            if now=="inf":
                model.weight.grad[0,0]=float("inf")
            if now=="explosion":
                model.weight.grad.mul_(10)
            opt.param_groups[0]["lr"]=.02 if now=="lr" else .01
            with trace.step(loss):
                if now not in ("dead","inf","nan"):
                    opt.step()
                with torch.no_grad():
                    if now=="frozen":
                        model.bias.add_(.25)
                    if shadow:
                        for a,b in zip(shadow.parameters(),model.parameters()):
                            a.lerp_(b,.5)
                        if now=="ema":
                            shadow.weight.add_(1.)
        return trace

    def test_real_ema_and_late_anomalies(self):
        self.assertEqual(monitor.milestones(60),[1,2,3,10,30,50,60])
        clean=self.collect(ema=True,total=60).report()
        self.assertEqual(clean["checkpoints"],monitor.milestones(60))
        self.assertEqual(clean["status"],"pass")
        for fault,expected in (("zero","INVALID_GRAD"),("lr","LR_SCHEDULE"),("frozen","FROZEN_WEIGHT"),
                               ("nan","NONFINITE"),("inf","NONFINITE"),("dead","DEAD_OPTIMIZER"),
                               ("explosion","EXPLODING"),("ema","EMA_CONTAMINATION")):
            with self.subTest(fault=fault):
                doc=self.collect(fault,ema=fault=="ema").report()
                self.assertEqual(doc["status"],"fail")
                self.assertIn(expected,str(doc["failures"]))
                self.assertIn("step 10",str(doc["failures"]))
                json.dumps(doc,allow_nan=False)

    def test_transient_scheduler_error_and_one_paused_group(self):
        for fault in (False,True):
            m=torch.nn.Linear(4,2)
            opt=torch.optim.SGD([dict(params=[m.weight],lr=.1),dict(params=[m.bias],lr=0.)])
            trace=monitor.LightweightTrainTrace(m,total_steps=20,optimizer=opt,expected_lr=lambda s:(.1,0.))
            for i in range(1,21):
                opt.zero_grad()
                loss=m(torch.ones(2,4)).sum()
                loss.backward()
                opt.param_groups[0]["lr"]=.3 if fault and i==7 else .1
                with trace.step(loss):
                    opt.step()
            result=trace.report()
            self.assertNotIn(7,result["checkpoints"])
            self.assertEqual(result["lr_checks"],20)
            self.assertEqual(result["failures"],["step 7: LR_SCHEDULE group 0"] if fault else [])
            self.assertEqual(result["active_tensors"],1)
            self.assertEqual(monitor.assess(result)["status"],"fail" if fault else "pass")
            result["parameter_groups"]=[0,0]
            with self.assertRaises(ValueError):
                monitor.assess(result)

    def test_equal_norm_permutation_outside_blocks(self):
        for legacy in (True,False):
            model=torch.nn.Linear(256,1)
            model.weight.requires_grad_(False)
            model.weight.zero_()
            model.weight[0,40]=2
            model.weight[0,41]=1
            opt=torch.optim.SGD([model.bias],lr=.1)
            trace=(training.OptimizerTrace(model) if legacy else
                   monitor.LightweightTrainTrace(model,total_steps=3,optimizer=opt,expected_lr=.1))
            for i in range(3):
                opt.zero_grad()
                loss=model.bias.sum()
                loss.backward()
                with trace.step(loss):
                    opt.step()
                    if i==1:
                        model.weight[0,40]=1
                        model.weight[0,41]=2
            with TemporaryDirectory() as t:
                p=Path(t)/"observed"
                ev.atomic(p,trace.report())
                result=ev.recompute("traincheck",[p])
                self.assertEqual(result["status"],"fail")
                self.assertIn("FROZEN_WEIGHT_CORRUPTION",str(result["failures"]))

    def test_sparse_and_non_contiguous(self):
        for sparse in (True,False):
            if sparse:
                m=torch.nn.Embedding(400,12,sparse=True)
            else:
                m=torch.nn.Linear(400,12,bias=False)
                m.weight=torch.nn.Parameter(m.weight.detach().t())
            opt=torch.optim.SGD(m.parameters(),lr=.1)
            trace=monitor.LightweightTrainTrace(m,optimizer=opt,total_steps=3)
            self.assertLess(trace.snapshot_bytes,trace.model_bytes)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss=m(torch.tensor([1,2,1,399])).sum() if sparse else m(torch.ones(2,12)).sum()
                loss.backward()
                with trace.step(loss):
                    opt.step()
            self.assertEqual(trace.report()["status"],"pass")

    def test_dtypes_and_shards(self):
        a=self.collect(shard=0,dtype=torch.bfloat16).report()
        b=self.collect(shard=1).report()
        doc=monitor.merge_shards([a,b],expected_shards=[0,1])
        self.assertEqual(doc["status"],"pass")
        self.assertAlmostEqual(doc["steps"][0]["groups"]["0"]["grad_l2"],
                               math.hypot(*(r["steps"][0]["groups"]["0"]["grad_l2"] for r in (a,b))))
        for records in ([a],[a,a]):
            with self.assertRaises(ValueError):
                monitor.merge_shards(records,expected_shards=[0,1])

    def test_invalid_measurements_and_report_isolation(self):
        trace=self.collect()
        doc=trace.report()
        doc["steps"][0]["groups"]["0"]["active"]=10
        with self.assertRaises(ValueError):
            monitor.assess(doc)
        doc=trace.report()
        self.assertEqual(doc["status"],"pass")
        doc["steps"].pop(3)
        with self.assertRaises(ValueError):
            monitor.assess(doc)
        doc=self.collect("lr").report()
        doc["failures"]=[]
        doc["status"]="pass"
        with TemporaryDirectory() as temp:
            path=Path(temp)/"telemetry.json"
            ev.atomic(path,doc)
            with self.assertRaises(ValueError):
                ev.recompute("traincheck",[path])

    def test_save_and_certify_without_executing_implementation(self):
        base = dict(track="R1", metric_name="R1", direction="higher", eval_panel_id="official")
        arms=[dict(base,role=role,arm_id=k,score=v) for role,k,v in
              (("candidate","adapter",.84),("native","frozen",.70),("rival","rival",.80))]
        with TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            training_case.prepare(root,arms)
            trace=self.collect(project=root)
            with self.assertRaises(FileExistsError):
                trace.save()
            (root/"trace.json").rename(root/"previous")
            self.assertEqual(trace.save(),root/"trace.json")
            self.assertTrue(truth_check.certify(root,"traincheck",["trace.json"])["certified"])
            self.assertEqual(obligations.inspect(root)["missing"],[])

    def test_declared_warmup_and_lr_groups(self):
        m=torch.nn.Linear(2,1)
        opt=torch.optim.SGD([dict(params=[m.bias],lr=.05),dict(params=[m.weight],lr=.1)])
        trace=monitor.LightweightTrainTrace(m,total_steps=5,optimizer=opt,
                                          expected_lr=lambda n: [0,0] if n==1 else [.05,.1])
        for i in range(5):
            m.zero_grad()
            loss=m(torch.ones(3,2)).sum()
            loss.backward()
            for g,r in zip(opt.param_groups,([.05,.1] if i else [0,0])):
                g["lr"]=r
            with trace.step(loss):
                opt.step()
        self.assertEqual(trace.report()["status"],"pass")


@unittest.skipUnless(torch,"CPU torch needed")
class Properties(unittest.TestCase):
    def test_mask_forward_backward_and_off(self):
        def fn(x,mask):
            return x.masked_fill(~mask,0)*2
        def leak(x,mask):
            return fn(x,mask)+(x-x.detach())*(~mask)
        def off(x):
            return x
        for candidate,disabled,expected in ((fn,off,None),(leak,off,"MASK_GRADIENT_LEAK"),
                                            (fn,lambda x:x+1.1e-6,"OFF_SWITCH_DRIFT")):
            with self.subTest(expected=expected):
                state=torch.get_rng_state()
                doc=l1_property.property_check(fn,candidate,disabled=disabled,native=off,suffix=(3,),require_mask=True)
                self.assertTrue(torch.equal(state,torch.get_rng_state()))
                self.assertTrue(doc["covers_registered_lengths"] and doc["mask_checked"])
                self.assertEqual(doc["status"],"fail" if expected else "pass")
                if expected:
                    self.assertIn(expected,str(doc["failures"]))
        with self.assertRaises(ValueError):
            l1_property.property_check(off,off,disabled=off,native=off,require_mask=True)

    def test_wrong_derivative_with_right_output(self):
        def correct(x):
            return x*3
        def wrong(x):
            return x*2+x.detach() if x.shape[-1]>128 else x*3
        doc=l1_property.property_check(correct,wrong,disabled=correct,native=correct)
        self.assertEqual({c["length"] for c in doc["checks"] if c["failures"]},{129,257})
        self.assertTrue(all("INPUT_GRADIENT" in k for k in doc["failures"]))
        self.assertFalse(doc["mask_checked"])

    def test_modules_match_and_perturbed_parameters(self):
        ref=torch.nn.Linear(5,3)
        layer=copy.deepcopy(ref)
        doc=l1_property.property_check(ref,layer,disabled=ref,native=ref,suffix=(5,))
        self.assertEqual(doc["status"],"pass")
        self.assertTrue(all(c["compared_parameters"]==2 for c in doc["checks"]))
        self.assertTrue(all(p.grad is None for p in ref.parameters()))
        with torch.no_grad():
            layer.bias.add_(.1)
        doc=l1_property.property_check(ref,layer,disabled=ref,native=ref,suffix=(5,))
        self.assertIn("FORWARD_MISMATCH",str(doc["failures"]))

    def test_stateful_modules_keep_original_buffers_and_rng(self):
        base=torch.nn.BatchNorm1d(3,device="cpu")
        peers=[copy.deepcopy(base) for _ in range(3)]
        before={k:v.clone() for k,v in base.state_dict().items()}
        rng=torch.get_rng_state().clone()
        report=l1_property.property_check(base,peers[0],disabled=peers[1],native=peers[2],prefix=(2,3))
        self.assertEqual(report["status"],"pass",report["failures"])
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        for model in (base,*peers):
            for key,data in model.state_dict().items():
                self.assertTrue(torch.equal(data,before[key]),key)
        class Fails(torch.nn.BatchNorm1d):
            def forward(self,x):
                super().forward(x)
                raise RuntimeError("synthetic failure after buffer update")
        broken=Fails(3)
        report=l1_property.property_check(base,broken,disabled=base,native=base,prefix=(2,3))
        self.assertEqual(report["status"],"fail")
        self.assertEqual(int(broken.num_batches_tracked),0)

    def test_explicit_cli_trust_only(self):
        with TemporaryDirectory() as temp:
            p=Path(temp).resolve()
            (p/"trusted.py").write_text("def f(x,mask): return x*mask\nreference=candidate=native=disabled=f\n")
            r=command("property-check","--trusted-file",p/"trusted.py","--require-mask","--output",p/"out")
            self.assertTrue(r["mask_checked"])
            self.assertFalse(r["verified"])
            self.assertNotIn("property_check",ev.REGISTRY)
            self.assertEqual(r,json.loads((p/"out").read_bytes()))


class Relations(unittest.TestCase):
    def test_closed_interval_and_workers(self):
        a,b=[{"api_full_name":key} for key in ("outer","child")]
        first=dict(function="outer",type="function_call (pre)",func_call_id="a",process_id=1)
        last=dict(first,type="function_call (post)")
        inner=dict(first,function="child",func_call_id="b")
        for name,yes,no in (("APIContainRelation",[first,inner,last],[first,last,inner]),
                            ("FunctionCoverRelation",[first,inner],[inner,first]),
                            ("FunctionLeadRelation",[first,inner],[inner,first])):
            for events,ok in ((yes,True),(no,False),([first,dict(inner,process_id=2),last],False)):
                with self.subTest(name=name,ok=ok):
                    r=monitor.replay_witness(dict(relation=name,params=[a,b],events=events))
                    self.assertEqual(r["status"],"pass" if ok else "fail")

    def test_typed_threshold_and_missing_witness(self):
        p=dict(api_name="encode",is_input=True,name="limit")
        r=dict(api_name="encode",is_input=False,index=0,additional_path=["length"])
        e=dict(function="encode",kwargs={"limit":{"int":2}})
        for actual,status in ((1,"pass"),(3,"fail"),(None,"warn")):
            events=[e]+([dict(function="encode",return_values=[{"tensor":{"length":actual}}])] if actual else [])
            got=monitor.replay_witness(dict(relation="ThresholdRelation",params=[p,r],events=events))
            self.assertEqual(got["status"],status)

    def test_consistency_and_distinctness(self):
        for relation,expected in (("consistent","pass"),("distinct","fail")):
            out=monitor.check_observations({"relation":relation},[{"a":2,"b":0},{"b":0,"a":2}])
            self.assertEqual(out["status"],expected)
        p={"api_full_name":"sample"}
        e={"function":"sample","args":[2]}
        for second,status in (([2],"fail"),([3],"pass")):
            got=monitor.replay_witness(dict(relation="DistinctArgumentRelation",params=[p],
                                            events=[e,dict(e,args=second)]))
            self.assertEqual(got["status"],status)


class OptionalImageAudit(unittest.TestCase):
    def test_perceptual_overlap_and_invalid_source(self):
        import importlib.util
        from atlas_dl_lean import checks_l3_l4 as split
        with TemporaryDirectory() as temp:
            p=Path(temp).resolve()
            # Two tiny numeric ramps in the portable graymap format, no downloaded assets.
            (p/"rise.pgm").write_bytes(b"P5\n9 8\n255\n"+bytes(range(9))*8)
            (p/"fall.pgm").write_bytes(b"P5\n9 8\n255\n"+bytes(reversed(range(9)))*8)
            ev.atomic(p/"a", [{"id":0,"image_path":"rise.pgm"}])
            def compare(name):
                ev.atomic(p/"b", [{"id":1,"image_path":name}])
                return split.run_split_audit(p/"a",p/"b",check_dhash=True)
            self.assertIn("DHASH_UNVERIFIED",str(compare("../outside.pgm")["failures"]))
            if importlib.util.find_spec("PIL"):
                self.assertIn("IMAGE_DHASH_LEAKAGE",str(compare("rise.pgm")["failures"]))
                self.assertEqual(compare("fall.pgm")["status"],"pass")
            else:
                self.assertEqual(compare("fall.pgm")["status"],"fail")
