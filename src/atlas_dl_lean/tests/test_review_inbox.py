"""Registered positive vs independently returned negative on a fixed artifact digest."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_dl_lean import evidence as ev


class ReviewInbox(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.meta = self.p / ".atlas-autopilot"
        self.meta.mkdir()
        self.inbox = self.p / "agents/tasks"
        self.inbox.mkdir(parents=True)
        self.bridge = self.p / "bridge/dispatches"
        self.bridge.mkdir(parents=True)
        ctx = patch.dict(
            os.environ,
            ATLAS_AGENTS_DIR=str(self.inbox.parent),
            CODEX_BRIDGE_DIR=str(self.bridge.parent),
        )
        ctx.start()
        self.addCleanup(ctx.stop)
        (self.p / "a.txt").write_text("a")
        self.revision = ev.review_id(self.p, ["a.txt"])
        self.header = f"target=phase\nscope=scale\nrevision={self.revision}"
        self.register()

    def send(self, ref="agt-b", vote="FAIL", **kw):
        packet = dict(
            task_id=ref,
            specialist_id="red-team-skeptic",
            worker_sid="reviewer" + ref,
            cwd=str(self.p),
            parent_sid="lead",
            created_at=3,
            finished_at=4,
            status="completed",
            parent_model="gpt-fixture",
            model_used="gemini-fixture",
            cross_model_verified=True,
            brief=self.header,
            receipt=dict(summary="VERDICT=" + vote + "\nEvidence."),
        )
        packet.update(kw)
        ev.atomic(self.inbox / (ref + ".json"), packet)

    def register(self, ref="agt-a", start=1):
        self.send(ref, "PASS", created_at=start, finished_at=start + 1)
        path = self.inbox / (ref + ".json")
        fields = "claim_code_match confounder_free global_board_verified mechanism_consistent prior_art_clean".split()
        r = dict(
            target_id="phase",
            scope="scale",
            updated_at=99,
            verdict="pass",
            auditor_verified=True,
            checks=dict.fromkeys(fields, "pass"),
            receipt_path=str(path),
            auditor_ref=ref,
            receipt_sha256=ev.digest(path),
            review_paths=["a.txt"],
            reviewed=ev.snapshot(self.p, ["a.txt"]),
        )
        ev.atomic(self.meta / "SKEPTIC_AUDIT.json", dict(audits=dict(phase=r)))

    def check(self, value):
        r = ev.skeptic(self.p, "phase", "scale")
        self.assertEqual(r["status"], value, r)
        return r

    def test_old_pass_cannot_override_new_fail(self):
        self.check("pass")
        self.send()
        self.assertEqual(self.check("fail")["conflicts"][0]["ref"], "agt-b")
        self.register()
        self.check("fail")
        self.send("agt-c", "PASS", created_at=5, finished_at=6)
        self.check("fail")
        self.register("agt-c", 5)
        self.check("pass")

    def test_overlap_ties_and_unverified(self):
        for params in [
            dict(finished_at=1),
            dict(finished_at=None),
            dict(vote="UNVERIFIED"),
            dict(vote="PASS", receipt=dict(summary="VERDICT=PASS", blockers=["issue"])),
            dict(receipt=dict(summary="finished")),
        ]:
            self.send(**params)
            self.check("fail")
        self.register("agt-c", 4)
        self.check("fail")

    def test_unrelated(self):
        for params in [
            dict(brief=self.header.replace("phase", "other")),
            dict(cwd=str(self.p.parent)),
            dict(brief=self.header.replace("scale", "submission")),
            dict(brief=self.header.replace(self.revision, "0" * 64)),
            dict(status="running"),
            dict(worker_reused=True),
            dict(cross_model_verified=False),
            dict(specialist_id="writer"),
            dict(vote="PASS"),
        ]:
            self.send(**params)
            self.check("pass")

    def test_bridge_and_duplicate(self):
        packet = dict(
            dispatch_id="d-123",
            prompt=self.header,
            reply_summary="VERDICT=FAIL",
            agy_session_id="lead",
            thread_id="other",
            cross_model_verified=True,
            status="completed",
            created_at=3,
            finished_at=4,
        )
        ev.atomic(self.bridge / "d-123.json", packet)
        self.assertEqual(self.check("fail")["conflicts"][0]["ref"], "d-123")
        self.send(codex_dispatch_id="d-123")
        self.assertEqual(len(self.check("fail")["conflicts"]), 1)

    def test_immutable_negative_survives_rewrite_and_never_grants(self):
        from concurrent.futures import ThreadPoolExecutor
        from atlas_dl_lean import review_events

        self.send("agt-cc", receipt={"summary": "VERDICT=FAIL\nPRIVATE_FIGURE_X"})
        path = self.inbox / "agt-cc.json"
        receipt = json.loads(path.read_bytes())
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(
                pool.map(
                    lambda _: review_events.record(self.inbox.parent, receipt, path.stem), range(8)
                )
            )
        items = list(review_events.entries(self.inbox.parent, self.revision))
        self.assertEqual(len(items), 1)
        self.assertNotIn("PRIVATE_FIGURE_X", json.dumps(items))
        self.assertNotIn(str(self.p), json.dumps(items))
        self.send("agt-cc", "PASS")
        self.assertEqual(self.check("fail")["conflicts"][0]["ref"], "agt-cc")
        self.register("agt-dd", 6)
        self.check("pass")
        # A stored positive cannot recover a missing or mismatched live receipt.
        self.send("agt-dd", "FAIL")
        self.check("fail")

    def test_semantic_digest_only_tolerates_delivery_metadata(self):
        from atlas_dl_lean import review_events

        packet = self.inbox / "agt-a.json"
        data = json.loads(packet.read_bytes())
        p = self.meta / "SKEPTIC_AUDIT.json"
        doc = json.loads(p.read_bytes())
        doc["audits"]["phase"]["review_payload_sha256"] = review_events.semantic_digest(data)
        ev.atomic(p, doc)
        ev.atomic(packet, dict(data, callback_delivered=True, notified_at=4, updated_at=4))
        self.check("pass")
        ev.atomic(packet, dict(data, receipt={"summary": "VERDICT=PASS\nSubstantively changed."}))
        self.check("fail")

    def test_bridge_follows_bound_project_and_respects_other_projects(self):
        from atlas_dl_lean import review_events

        sid = "11111111-1111-4111-8111-111111111111"
        packet = dict(
            dispatch_id="d-c4",
            prompt=self.header,
            reply_summary="VERDICT=FAIL",
            agy_session_id=sid,
            thread_id="review",
            cross_model_verified=True,
            status="completed",
            created_at=3,
            finished_at=4,
        )
        path = self.bridge / "d-c4.json"
        ev.atomic(path, packet)
        self.check("pass")
        review_events.bind(self.inbox.parent, sid, self.p)
        self.check("fail")
        ev.atomic(path, dict(packet, cwd=str(self.p.parent)))
        self.check("pass")
        ev.atomic(path, dict(packet, cwd=str(self.p / "experiments" / "a")))
        self.check("fail")
        with self.assertRaises(ValueError):
            review_events.bind(self.inbox.parent, sid, self.p.parent)

    def test_attestation_does_not_override_contradictory_identity_or_vote(self):
        for fields in [
            dict(cwd=str(self.p.parent)),
            dict(specialist_id="planner"),
            dict(parent_model="gpt-test", model_used="codex-test"),
            dict(receipt={"summary": "VERDICT=PASS\nVERDICT=FAIL"}),
            dict(reply_full="VERDICT=FAIL"),
            dict(reply_full="  VERDICT: unverified"),
            dict(brief=self.header + "\nscope=submission"),
            dict(blockers=["counterevidence"]),
            dict(brief=self.header.replace("revision=", "notrevision=")),
        ]:
            self.register()
            path = self.inbox / "agt-a.json"
            ev.atomic(path, {**json.loads(path.read_bytes()), **fields})
            p = self.meta / "SKEPTIC_AUDIT.json"
            doc = json.loads(p.read_bytes())
            doc["audits"]["phase"]["receipt_sha256"] = ev.digest(path)
            ev.atomic(p, doc)
            self.check("fail")

    def test_changed_audit_observation_is_never_a_green_signal(self):
        from atlas_dl_lean import review_events

        self.send()
        path = self.inbox / "agt-b.json"
        review_events.record(self.inbox.parent, json.loads(path.read_bytes()), path.stem)
        observation = next((self.inbox.parent / "audit-observations").rglob("*.json"))
        ev.atomic(observation, {**json.loads(observation.read_bytes()), "vote": "pass"})
        self.send(vote="PASS")
        self.check("fail")
