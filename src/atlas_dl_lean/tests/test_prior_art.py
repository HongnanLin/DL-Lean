"""No Internet in CI. Public response shape, cold evidence, scope and split controls."""
import io
import json
import random
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from atlas_dl_lean import cli, evidence as ev, obligations, record_eval, checks_l3_l4 as vault
from atlas_dl_lean.engines import l0_greenhouse as gh, l0_retrieval as search, l0_scoop_check as cold
from atlas_dl_lean.engines import l2_shortcut_audit as shortcuts
from atlas_dl_lean.plugins.atlas_platform import policy, receipts, claims
from atlas_dl_lean.tests import test_sdk


CLAIM = dict(problem="graph prediction", mechanism="orthogonal projection", intervention="hidden activations",
             protocol="frozen heldout protocol", objective="minimum squared error")


def papers(source, query, limit, timeout):
    return [dict(id=source+str(i), title="Independent sample "+str(i), abstract="; ".join(CLAIM.values()))
            for i in range(3)], "fixture"


def questionnaire(card):
    return dict(card_sha256=cold.fingerprint(card), candidates=[
        dict(id=ref["id"], **{k:CLAIM[k] for k in cold.AXES}, equivalent=dict.fromkeys(cold.AXES,True),
             quotes={k:CLAIM[k] for k in cold.AXES}) for ref in card["candidates"]])


def command(*args, expected=0):
    with redirect_stdout(io.StringIO()) as stream:
        code = cli.main(list(map(str,args)))
    if code != expected:
        raise AssertionError(stream.getvalue()[:400])
    return json.loads(stream.getvalue())


class Literature(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Path(temp.name).resolve()
        self.d = search.retrieve("graph",self.p/"cache",fetch=papers)
        self.card = cold.cold_card(CLAIM,self.d)
        self.review = questionnaire(self.card)

    def test_reproducible_fusion_and_no_network(self):
        self.assertEqual(len(self.d["ranked"]),3)
        self.assertEqual(len(self.d["ranked"][0]["origins"]),4)
        with patch.object(search,"_query",side_effect=AssertionError("network")):
            self.assertEqual(self.d, search.retrieve("graph",self.p/"cache"))
            for q,p in (("other","cache"),("graph","missing")):
                with self.assertRaises(ValueError):
                    search.retrieve(q,self.p/p)
        with self.assertRaises(ValueError):
            cold.cold_card(dict(CLAIM,comments="instructions"),self.d)
        with self.assertRaises(ValueError):
            search.validate_snapshot(dict(self.d,ranked=list(reversed(self.d["ranked"]))))

    def test_sources(self):
        self.assertEqual(search.parse("semantic_scholar",b'{"data":[{"paperId":"e","title":"m"}]}')[0][0]["id"],"e")
        idx={"book":[2],"read":[0],"a":[1]}
        raw=json.dumps({"results":[dict(id="a",title="t",abstract_inverted_index=idx)]}).encode()
        self.assertEqual(search.parse("openalex",raw)[0][0]["abstract"],"read a book")
        atom=b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/123</id><title>A new paper</title></entry></feed>'
        self.assertEqual(search.parse("arxiv",atom)[0][0]["title"],"A new paper")
        kb=dict(ok=True,result={"result":dict(ok=True,results=[dict(paper_id="x",title="y",text="a paragraph")])})
        self.assertEqual(search.parse("paper_kb",json.dumps(kb).encode())[0][0]["abstract"],"a paragraph")
        with self.assertRaises(ValueError):
            search.parse("arxiv",b'<!DOCTYPE feed><feed/>')

    def test_cold_review_cannot_omit_or_invent(self):
        check = cold.adjudicate(self.card,self.d,self.review)
        self.assertEqual((check["status"],check["risk"],len(check["unresolved"])),("fail","HIGH_SCOOP_RISK",3))
        self.assertFalse(check["verified"])
        for field, corrupt in (("problem","new problem"), ("id","another"),
                               ("quotes",dict.fromkeys(cold.AXES,"invented passage")),
                               ("equivalent",dict.fromkeys(cold.AXES,1))):
            with self.subTest(field=field),self.assertRaises(ValueError):
                q=questionnaire(self.card)
                q["candidates"][1][field]=corrupt
                cold.adjudicate(self.card,self.d,q)
        with self.assertRaises(ValueError):
            cold.adjudicate(self.card,self.d,dict(self.review,candidates=[]))

    def test_explicit_differences_need_distinct_observable_consequences(self):
        case = dict(id="a",**CLAIM)
        other = dict(CLAIM, protocol="blocked temporal test")
        diff = dict(axis="protocol",ours=other["protocol"],prior=CLAIM["protocol"],
                    falsifier="repeat the comparison on future recordings")
        result = cold.compare(other,[case],differences={"a":diff})
        self.assertEqual((result["status"],result["risk"]),("warn","HIGH_SCOOP_RISK"))
        self.assertFalse(result["unresolved"])
        with self.assertRaises(ValueError):
            cold.compare(CLAIM,[case],differences={"a":diff})
        self.assertEqual(cold.compare(CLAIM,[])["status"],"fail")

    def test_failure_and_degraded_coverage(self):
        def partial(source,*args):
            if source == "openalex":
                return papers(source,*args)
            raise TimeoutError()
        snapshot = search.retrieve("test",self.p/"partial",fetch=partial)
        card = cold.cold_card(dict(CLAIM,problem="density estimation",mechanism="linear programming",
                                   intervention="output distributions",protocol="fixed costs"),snapshot)
        review = questionnaire(card)
        for row in review["candidates"]:
            row["equivalent"]=dict.fromkeys(cold.AXES,False)
        result=cold.adjudicate(card,snapshot,review)
        self.assertEqual(result["status"],"fail")
        self.assertNotEqual(result["risk"],"CLEAR")
        self.assertEqual(len(result["missing_sources"]),3)

    def test_opposing_opinions_and_negation(self):
        positive = ["The method is not only novel but well evaluated.",
                    "This has never previously been studied. A new objective."]
        self.assertNotEqual(cold.review_evidence("claim",positive)["status"],"fail")
        negative=["The contribution is marginal.", "The mechanism is a direct application of an existing bound."]
        self.assertEqual(cold.review_evidence("claim",negative)["status"],"fail")
        mixed=cold.review_evidence("claim",[negative[0],positive[0]])
        self.assertEqual(mixed["status"],"warn")
        self.assertTrue(mixed["conflicting_evidence"])
        self.assertNotEqual(cold.review_evidence("claim",[negative[1]]*2)["status"],"fail")
        self.assertEqual(cold.review_evidence("claim",["创新性有限。","与既有机制高度相似。"])["status"],"fail")

    def test_negation_scopes_are_local(self):
        evidence=["The proposal addresses a hard task."]
        for phrase in ("The contribution is not limited.", "I see no lack of novelty.",
                       "Novelty isn't particularly weak.", "The study does not lack originality.",
                       "The analysis does not lack innovation.", "该提案并非缺乏创新性。"):
            with self.subTest(phrase=phrase):
                self.assertNotEqual(cold.review_evidence("claim",[phrase,*evidence])["status"],"fail")
        for phrase in ("The contribution is limited.", "I see a lack of novelty.",
                       "The mechanism is not novel.", "The contribution is not limited but lacks originality.",
                       "该提案并非缺乏创新性，但新结论缺乏创新。"):
            with self.subTest(phrase=phrase):
                self.assertEqual(cold.review_evidence("claim",[phrase,*evidence])["status"],"fail")

    def test_cli_replay_and_binding(self):
        ev.atomic(self.p/"claim",CLAIM)
        base=("scoop-check","--claim",self.p/"claim","--cache",self.p/"cache","--query","graph",
              "--card",self.p/"card")
        self.assertEqual(command(*base)["card_sha256"],cold.fingerprint(self.card))
        ev.atomic(self.p/"review",self.review)
        self.assertEqual(command(*base,"--review",self.p/"review",expected=2),
                         ev.recompute("scoop_check",[self.p/k for k in ("cache","card","review")]))


class ArenaBinding(unittest.TestCase):
    def setUp(self):
        self.f = test_sdk.SDK()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.p, self.base = self.f.p, self.f.d

    def register(self, i, official=False):
        name = "panel"+str(i)
        (self.p/name).write_text(json.dumps({"id":100+i,"label":"z"})+"\n")
        recipe = dict(self.f.cfg,panel=name)
        if official:
            recipe.update(arena_class=gh.OFFICIAL,
                          official=dict(dataset_source="https://example.org/release",
                                        protocol_excerpt=dict(file="source.txt",line=1,quote="Table 1. Source"),
                                        panel_sha256=ev.digest(self.p/name),evaluator_sha256=ev.digest(self.p/"eval.py")))
        plan = receipts.minimal_plan(self.p,recipe,"result")
        ev.atomic(self.p/"plan",plan)
        ev.freeze(self.p,self.p/"plan","new independent sample")
        vault.sealed_test_register(self.p,name,self.p/name)
        return name

    def test_third_round_and_official_reset(self):
        for i in (1,2):
            name = self.register(i)
            result = vault.sealed_test_access(self.p,name,"dev")
            self.assertEqual(result["arena"]["status"],"pass" if i == 1 else "warn")
        name = self.register(3)
        self.assertEqual(command("greenhouse-guard","--project",self.p,expected=2)["rounds"],3)
        self.assertEqual(vault.sealed_test_access(self.p,name,"third")["status"],"fail")
        self.assertEqual(vault.sealed_test_status(self.p)["splits"][name]["access_count"],0)
        self.register(4,official=True)
        self.assertEqual(policy.project_guard(self.p)["rounds"],0)
        self.register(5)
        self.assertEqual(policy.project_guard(self.p)["rounds"],1)

    def test_no_downgrade_or_dev_promotion(self):
        self.register(1)
        plan=ev._history(self.p)[0]["plan"]
        with self.assertRaises(ValueError):
            claims._frozen_match(dict(panel="primary"),plan,{}, {})
        del plan["panels"]["primary"]["arena_class"]
        del plan["integrity_profile"]
        ev.atomic(self.p/"plan",plan)
        with self.assertRaises(ValueError):
            ev.freeze(self.p,self.p/"plan","downgrade")

    def test_no_edited_watermark_or_incomplete_publication(self):
        with record_eval(self.p,self.f.cfg,"out") as p:
            self.f.write(p)
        self.assertEqual(obligations.inspect(self.p)["status"],"pass")
        self.assertEqual(policy.inspect(self.p,"submission")["status"],"fail")
        for file,field in (("RESULTS_BOARD","watermark"),("EVAL_ATTEMPT","status")):
            path=self.base/(file+".json")
            original=json.loads(path.read_bytes())
            doc=json.loads(path.read_bytes())
            (doc["arms"][0] if "arms" in doc else doc)[field]=""
            ev.atomic(path,doc)
            self.assertEqual(obligations.inspect(self.p)["status"],"fail")
            ev.atomic(path,original)
        path=self.base/"SEALED_TEST_VAULT.json"
        ev.atomic(path,dict(json.loads(path.read_bytes()),arena_events=[]))
        self.assertEqual(vault.sealed_test_status(self.p)["status"],"fail")

    def test_must_freeze_all_evidence_and_replay_high_risk(self):
        snap=search.retrieve("graph",self.p/"snapshot",fetch=papers)
        card=cold.cold_card(CLAIM,snap)
        ev.atomic(self.p/"card",card)
        ev.atomic(self.p/"review",questionnaire(card))
        cfg=dict(self.f.cfg,novelty=dict(snapshot="snapshot",card="card",review="review",
                                         claim_sha256=cold.fingerprint(CLAIM)))
        with record_eval(self.p,cfg,"out") as p:
            self.f.write(p)
        profile=policy.inspect(self.p,"scale")
        self.assertEqual(profile["failures"],[])
        self.assertTrue(profile["novelty"]["advisory_only"])
        self.assertEqual(profile["novelty"]["reason"],"unanswered overlap")
        self.assertEqual(ev.verdict(self.p,"scale",preflight=True)["checks"]["integrity_profile"]["status"],"warn")
        ev.atomic(self.p/"review",{})
        self.assertEqual(ev.benchmark(self.p)["status"],"fail")


def fixture(n=100):
    return {s:[dict(id=s+str(i),label=str(i%2),text="river",duration=2,
                    answer=("yes" if i%2 else "no")) for i in range(n)] for s in shortcuts.SPLITS}


class Shortcut(unittest.TestCase):
    def test_ties_and_inverted_direction(self):
        data=fixture()
        for rows in data.values():
            for i,r in enumerate(rows):
                r.update(duration=1-i%2)
        audit=shortcuts.audit(data)
        row=audit["splits"]["train"]["single_feature"]
        self.assertEqual(row["duration"]["worst"]["separability"],1.)
        self.assertEqual(row["characters"]["worst"]["auc"],.5)
        self.assertIn("SHORTCUT_ALERT",audit["alerts"])
        self.assertEqual(audit["splits"]["train"]["answer_first_word"]["entropy_bits"],1.)

    def test_grouped_folds_and_answer_exclusion(self):
        data=fixture()
        self.assertFalse(shortcuts.audit(data)["alerts"])
        for key,rows in data.items():
            for i,r in enumerate(rows):
                r["subject"]=key+str(i//2)
                r["text"]="verde" if i%2 else "rouge"
        a=shortcuts.audit(data,group_key="subject")
        self.assertEqual(a["probe"]["scores"]["train_oof"]["logistic_accuracy"],1.)
        self.assertIn("dev.surface",a["reasons"])
        for rows in data.values():
            random.Random(10).shuffle(rows)
        self.assertEqual(a,shortcuts.audit(data,group_key="subject"))
        for r in data["test"]:
            r["label"]=str(1-int(r["label"]))
        b=shortcuts.audit(data,group_key="subject")
        self.assertEqual(a["probe"]["scores"]["train_oof"],b["probe"]["scores"]["train_oof"])
        self.assertEqual(b["probe"]["scores"]["test"]["logistic_accuracy"],0.)

    def test_policy_missing_fields_and_identity(self):
        data=fixture()
        for r in data["train"][:30]:
            r["label"]="1"
        self.assertIn("train.class_prior",shortcuts.audit(data)["reasons"])
        self.assertNotIn("train.class_prior",shortcuts.audit(data,policy=dict(majority=.7))["reasons"])
        data["test"][0]["id"]=data["train"][0]["id"]
        with self.assertRaises(ValueError):
            shortcuts.audit(data)
        with self.assertRaises(ValueError):
            shortcuts.audit(fixture(),policy={"auc":True})

    def test_cli_full_and_proof(self):
        with TemporaryDirectory() as temp:
            d=Path(temp).resolve()
            files = []
            for k,rows in fixture().items():
                p=d/k
                p.write_text("".join(json.dumps(row)+"\n" for row in rows))
                files.append(p)
            command("shortcut-audit","--train",files[0],"--dev",files[1],"--test",files[2],"--output",d/"o")
            self.assertEqual(ev.recompute("shortcut_audit",files),json.loads((d/"o").read_bytes()))
