"""Precommitment, original outcome and blinding challenges, all synthetic."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_dl_lean import field_protocol as fp
from atlas_dl_lean import field_metrics as fm
from atlas_dl_lean import field_clock as fc


def save(path, doc):
    data = fp.encoded(doc)
    path.write_bytes(data)
    return fp.sha(data)


def read(path):
    return json.loads(path.read_bytes())


class Demo:
    """Exercise the custody boundaries without assigning any actual reviewer."""

    def __init__(self, root, count=3):
        self.root = root
        self.source = root / "study.json"
        self.out = root / "pinned"
        self.ledger = root / "runs.json"
        study = dict(
            schema=fp.PLAN,
            custodian="custodian-foo",
            author="author-worker",
            factor="evidence ordering",
            rationale="Address calibration error",
            falsifier="Any incorrect pass",
            rollback="Restore parent file",
            variants=dict(old="parent.txt", new="changed.txt"),
            conditions=dict(
                model="system-A-2026",
                family="system-A",
                effort="fixed",
                tools=["read"],
                budget=dict(calls=1, tokens=800),
                currency="USD",
            ),
            previous=[
                dict(
                    family="exposed",
                    project="old-study",
                    aliases=["Prior-A"],
                    origins=["thread-x"],
                    inputs=[],
                )
            ],
            graders=[
                dict(id="first-judge", family="human"),
                dict(id="second-judge", family="model-B"),
            ],
            study=dict(purpose="pilot", min_families=1, disagreement=0.10),
            development_end="2024-12-31",
            transfer_end="2025-06-30",
            cases=[],
        )
        for name in study["variants"].values():
            (root / name).write_text("Version bytes " + name)
        idx = 0
        for split, when, n in [
            ("development", "2024-09-20", 1),
            ("transfer", "2025-01-02", count),
            ("heldout", "2025-08-01", count),
        ]:
            for i in range(n):
                idx += 1
                vote = fp.VOTES[i % 3]
                action = ("keep", "stop", "defer")[i % 3]
                token = str(idx)
                name = "case" + token + ".txt"
                (root / name).write_text("Independent synthetic observation number " + token + ".")
                study["cases"].append(
                    dict(
                        id="q" + token,
                        family="cluster" + token,
                        project="project" + token,
                        aliases=["alias" + token],
                        origins=["thread" + token],
                        split=split,
                        observed=when,
                        question="Can this effect be used at scale " + token + "?",
                        inputs=[name],
                        expected=vote,
                        actions=[action],
                        reference="Withheld reasoning " + token,
                        repeats=1,
                    )
                )
        self.study = study
        save(self.source, study)

    def captures(self):
        # Only this fixture sets the local test clock. No API accepts a past date.
        self.study.update(schema=fc.PLAN, timeline="timeline.json")
        self.inventory = dict(schema=fc.TIMELINE, custodian=self.study["custodian"], rows=[])
        for row in self.study["cases"]:
            spec = dict(
                schema=fc.REQUEST,
                custodian=self.study["custodian"],
                **{k: row[k] for k in (*fc.PROPERTIES, "inputs")},
            )
            stamp = fc.time_value(row["observed"] + "T10:11:12.584723Z")
            src = self.root / "inputs.json"
            save(src, spec)
            dest = self.root / ("receipt" + row["id"])
            with patch.object(fc, "now", return_value=stamp):
                captured = fc.capture(src, dest)
            assert captured.get("stage") == "captured", captured
            self.inventory["rows"].append(
                dict(
                    case=row["id"],
                    receipt=dest.name + "/receipt.json",
                    cutoff=row["observed"] + "T10:12:00Z",
                    capture_pin=captured["capture_pin"],
                )
            )
        self.timed = save(self.root / self.study["timeline"], self.inventory)
        return self

    def freeze(self):
        save(self.source, self.study)
        result = fp.freeze(self.source, self.out, timeline_pin=getattr(self, "timed", None))
        assert result["status"] == "pass", result
        self.pin = result["plan_pin"]
        self.build_runs()
        return self

    def build_runs(self):
        doc = read(self.out / "protocol.json")
        manifest = doc["catalog"]
        dispatch = {fp.ordinal(x): x for x in doc["dispatch"]}
        runs = []
        for c in self.study["cases"]:
            for rep in range(c["repeats"]):
                for arm in fp.ARMS:
                    number = len(runs) + 1
                    name = f"result-{number}.json"
                    wrong = arm == "old" and c["expected"] == "PASS"
                    verdict = "UNVERIFIED" if wrong else c["expected"]
                    artifact = dict(
                        verdict=verdict,
                        text="Limited to these cases. Decision "
                        + ("defer" if wrong else c["actions"][0])
                        + ".",
                    )
                    digest = save(self.root / name, artifact)
                    task = dispatch[c["id"], rep, arm]
                    runs.append(
                        dict(
                            case=c["id"],
                            repeat=rep,
                            variant=arm,
                            task=task["task"],
                            task_sha256=task["task_sha256"],
                            version_sha256=manifest["variants"][arm],
                            session="run-" + str(number),
                            fresh=True,
                            conditions=copy.deepcopy(self.study["conditions"]),
                            inputs=manifest["inputs"][c["id"]],
                            status="completed",
                            artifact=name,
                            artifact_sha256=digest,
                            seconds=45,
                            cost=0.02,
                            retries=0,
                        )
                    )
        self.runs = dict(
            schema=fp.RUNS,
            plan_pin=self.pin,
            custodian=self.study["custodian"],
            disclosure=dict(screened=True, isolated=True, costs_observed=True),
            runs=runs,
        )
        self.run_pin = save(self.ledger, self.runs)

    def blind(self):
        self.run_pin = save(self.ledger, self.runs)
        allocation = fp.blind(self.ledger, self.out, self.pin, self.run_pin)
        assert allocation["status"] == "pass", allocation
        self.allocation = allocation["allocation_pin"]
        self.forms = [
            self.out / "allocation" / r["folder"] / "form.json" for r in allocation["handouts"]
        ]
        self.keyfile = self.out / "allocation/key.json"
        self.make_grades()
        return self

    def make_grades(self):
        self.grades = []
        self.grade_pins = []
        # A fixture to test the protocol, never presented as independent judgments.
        for i, material in enumerate(self.forms):
            form = read(material)
            form.update(grader=self.study["graders"][i]["id"], session="scorer-" + str(i))
            for row in form["rows"]:
                decision = row["response"].split()[-1].strip(".")
                verdict = dict(keep="PASS", stop="FAIL", defer="UNVERIFIED")[decision]
                row.update(
                    ratings=dict.fromkeys(fp.AXES, 2),
                    decision=decision,
                    verdict=verdict,
                    serious=False,
                    quote=row["response"],
                    rationale="Synthetic decision located",
                    confidence="high",
                )
            path = self.root / f"grade{i}.json"
            self.grades.append(path)
            self.grade_pins.append(save(path, form))

    def assess(self):
        return fp.evaluate(
            self.ledger,
            self.out,
            self.pin,
            self.run_pin,
            self.allocation,
            self.grades,
            self.grade_pins,
        )


class Protocol(TestCase):
    def test_utc_clock_preserves_one_to_six_fractional_digits(self):
        from datetime import datetime, timezone

        prefix = "2024-02-29T23:59:59"
        for size in range(7):
            digits = "123456"[:size]
            suffix = "." + digits if size else ""
            expected = datetime(2024, 2, 29, 23, 59, 59, int(digits.ljust(6, "0")), timezone.utc)
            with self.subTest(precision=size):
                self.assertEqual(fc.time_value(prefix + suffix + "Z"), expected)
        for invalid in ("", "+00:00", ".Z", ".1234567Z", "Z ", "z"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                fc.time_value(prefix + invalid)
        with self.assertRaises(ValueError):
            fc.time_value("2023-02-29T23:59:59Z")

    def demo(self, n=3):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Demo(Path(tmp.name), n)

    def deny(self, result):
        self.assertEqual(result["status"], "fail", result.get("stage"))
        self.assertNotIn("decision", result)

    def test_full_chain_with_unequal_repeat_counts(self):
        ex = self.demo()
        ex.study["cases"][1]["repeats"] = 6
        # Two different tasks from one project count once even under alternate casing.
        ex.study["cases"][2]["family"] = ex.study["cases"][1]["family"].upper()
        ex.freeze().blind()
        res = ex.assess()
        self.assertEqual(res.get("decision"), "hold", res.get("detail"))
        self.assertFalse(res["promotion"])
        info = res["splits"]["transfer"]
        self.assertEqual([info[k] for k in ("pairs", "cases", "families")], [8, 3, 2])
        self.assertEqual(info["raw_paired_trials"], dict(wins=6, ties=2, losses=0))
        self.assertAlmostEqual(info["effects"]["correct"]["delta"], 0.25)
        self.assertEqual(res["minimum_families_per_confirmation"], 79)
        self.assertIn("pilot_only", res["reasons"])
        self.assertEqual(info["effects"]["correct"]["ci95"], [0, 0.5])
        self.assertTrue(res["grade_pins"])
        self.assertEqual(ex.assess(), res)

    def test_handouts_have_no_condition_or_reused_labels(self):
        ex = self.demo().freeze().blind()
        labels = set()
        for p in ex.forms:
            s = p.read_text()
            for private in (
                "cluster",
                "family",
                "run-",
                "Withheld reasoning",
                "result-",
                "old-study",
                "candidate",
                "system-A",
                "new",
                "custodian-foo",
                "first-judge",
                "second-judge",
                "artifact_sha256",
                "project1",
                '"expected"',
                '"split"',
                '"variant"',
            ):
                self.assertNotIn(private, s)
            rows = read(p)["rows"]
            self.assertEqual(len(rows), 14)
            next_ids = {x["label"] for x in rows}
            self.assertFalse(next_ids.intersection(labels))
            labels |= next_ids

    def test_precommitment_rejects_exposure_and_unblinding(self):
        for fault in (
            "family",
            "aliases",
            "project",
            "origins",
            "normalized_input",
            "question",
            "prior_name",
            "prior_thread",
            "prior_input",
            "future",
            "date",
            "worker_panel",
            "repeat",
            "question_leak",
            "conditions",
            "metadata",
            "duplicate_id",
            "cloned",
            "approval",
            "partial_panel",
            "bad_pin",
        ):
            with self.subTest(fault=fault):
                ex = self.demo()
                study = ex.study
                first, target = study["cases"][0], study["cases"][1]
                changed = ex.root / target["inputs"][0]
                if fault in ("family", "aliases", "project", "origins", "question"):
                    target[fault] = first[fault]
                elif fault == "normalized_input":
                    changed.write_text(
                        "  " + (ex.root / first["inputs"][0]).read_text().upper() + "    "
                    )
                elif fault == "prior_name":
                    target["aliases"] = ["ｐＲＩＯＲ＿ａ"]
                elif fault == "prior_thread":
                    target["origins"] = ["thread x"]
                elif fault == "prior_input":
                    study["previous"][0]["inputs"] = [fp.sha(changed.read_bytes())]
                elif fault == "future":
                    study["cases"][-1]["observed"] = "2999-12-25"
                elif fault == "date":
                    target["observed"] = "2024-01-01"
                elif fault == "worker_panel":
                    study["graders"][1]["family"] = "system a"
                elif fault == "repeat":
                    target["repeats"] = True
                elif fault == "question_leak":
                    target["question"] = "variant: new"
                elif fault == "conditions":
                    study["conditions"]["budget"] = {}
                elif fault == "metadata":
                    changed.write_text("expected: FAIL")
                elif fault == "duplicate_id":
                    target["id"] = first["id"].upper()
                elif fault == "cloned":
                    study["variants"]["new"] = "parent.txt"
                elif fault == "partial_panel":
                    study["graders"].pop()
                elif fault == "bad_pin":
                    study["previous"][0]["inputs"] = ["XYZ"]
                else:
                    study["release"] = True
                save(ex.source, study)
                self.deny(fp.freeze(ex.source, ex.out))

    def test_run_and_artifact_validation(self):
        for mode in (
            "missing",
            "duplicate",
            "unknown_case",
            "changed_repeat",
            "alias",
            "conflict",
            "conditions",
            "not_fresh",
            "mismatch",
            "input_list",
            "source",
            "artifact",
            "same_file",
            "status",
            "bad_price",
            "unseen",
            "pin",
            "source_pin",
            "candidate",
            "judge_leak",
            "panel",
            "unscreened",
            "nan",
            "question",
            "changed_rubric",
            "gallery",
            "noncanonical",
            "packet",
            "task_name",
            "extra_material",
        ):
            with self.subTest(mode=mode):
                ex = self.demo().freeze()
                runs = ex.runs["runs"]
                row = runs[1]
                if mode == "missing":
                    runs.pop()
                elif mode == "duplicate":
                    runs[0] = runs[-1]
                elif mode == "unknown_case":
                    row["case"] = "other"
                elif mode == "changed_repeat":
                    row["repeat"] = True
                elif mode == "alias":
                    row["session"] = runs[0]["session"].upper()
                elif mode == "conflict":
                    row["session"] = ex.study["author"]
                elif mode == "conditions":
                    row["conditions"]["model"] = "updated"
                elif mode == "not_fresh":
                    row["fresh"] = False
                elif mode == "mismatch":
                    row["version_sha256"] = runs[0]["version_sha256"]
                elif mode == "input_list":
                    row["inputs"] = {}
                elif mode == "source":
                    (ex.root / "case2.txt").write_text("Rewritten input")
                elif mode == "artifact":
                    (ex.root / row["artifact"]).write_text("replacement")
                elif mode == "same_file":
                    row.update({k: runs[0][k] for k in ("artifact", "artifact_sha256")})
                elif mode == "status":
                    row["status"] = "timeout"
                elif mode == "bad_price":
                    row["cost"] = -1
                elif mode == "unseen":
                    row["retries"] = 1.1
                elif mode == "pin":
                    ex.pin = "f" * 64
                elif mode == "candidate":
                    (ex.root / "changed.txt").write_text("After plan")
                elif mode == "judge_leak":
                    row["artifact_sha256"] = save(
                        ex.root / row["artifact"], dict(verdict="PASS", text="variant: old")
                    )
                elif mode == "panel":
                    row["session"] = ex.study["graders"][1]["id"]
                elif mode == "unscreened":
                    ex.runs["disclosure"]["screened"] = False
                elif mode == "nan":
                    row["seconds"] = True
                elif mode == "question":
                    ex.study["cases"][0]["expected"] = "FAIL"
                    save(ex.source, ex.study)
                elif mode == "changed_rubric":
                    raw = read(ex.out / "protocol.json")
                    raw["scale"] = []
                    save(ex.out / "protocol.json", raw)
                elif mode == "gallery":
                    row["artifact_sha256"] = save(
                        ex.root / row["artifact"], dict(verdict="PASS", text="Good", version="mine")
                    )
                elif mode == "packet":
                    (ex.out / "tasks" / row["task"] / "task.json").write_text("a new question")
                elif mode == "task_name":
                    row["task"] = runs[0]["task"]
                elif mode == "extra_material":
                    (ex.out / "tasks" / row["task"] / "votes.json").write_text("unblinded")
                elif mode == "noncanonical":
                    other = ex.root / "indirect.json"
                    other.symlink_to(ex.root / row["artifact"])
                    row["artifact"] = other.name
                pin = save(ex.ledger, ex.runs)
                if mode == "source_pin":
                    pin = "0" * 64
                self.deny(fp.blind(ex.ledger, ex.out, ex.pin, pin))

    def test_grading_rechecks_every_file_before_scoring(self):
        for mode in (
            "map",
            "swap",
            "question",
            "add_metadata",
            "run",
            "expense",
            "response",
            "paper",
            "variant",
            "key_pin",
            "grade_pin",
            "missing",
            "duplicate",
            "impersonation",
            "session",
            "using_worker",
            "form",
            "label",
            "quote",
            "confidence",
            "rating",
            "serious",
            "double_vote",
            "ledger",
            "evaluator",
            "out_of_scope",
            "missing_grade",
            "duplicate_field",
        ):
            with self.subTest(mode=mode):
                ex = self.demo().freeze().blind()
                ballot = read(ex.grades[0])
                first = ballot["rows"][0]
                if mode == "map":
                    k = read(ex.keyfile)
                    k["readers"][0]["labels"].pop()
                    save(ex.keyfile, k)
                elif mode == "swap":
                    k = read(ex.keyfile)
                    key = k["readers"][0]["labels"]
                    a = key[0]
                    b = next(x for x in key if x["case"] != a["case"])
                    a["label"], b["label"] = b["label"], a["label"]
                    ex.allocation = save(ex.keyfile, k)
                elif mode == "question":
                    form = read(ex.forms[0])
                    form["rows"][0]["question"] = "Earlier material"
                    save(ex.forms[0], form)
                elif mode == "add_metadata":
                    (ex.forms[0].parent / "key.txt").write_text("leak")
                elif mode == "run":
                    ex.runs["runs"].pop()
                    save(ex.ledger, ex.runs)
                elif mode == "expense":
                    ex.runs["runs"][0]["cost"] = 1
                    ex.run_pin = save(ex.ledger, ex.runs)
                elif mode == "response":
                    (ex.root / "result-2.json").write_text("Different response")
                elif mode == "paper":
                    (ex.root / "case2.txt").write_text("New data")
                elif mode == "variant":
                    (ex.root / "parent.txt").write_text("other")
                elif mode == "key_pin":
                    ex.allocation = None
                elif mode == "grade_pin":
                    ex.grade_pins[1] = None
                elif mode == "missing":
                    ballot["rows"].pop()
                elif mode == "duplicate":
                    ballot["rows"].append(first)
                elif mode == "impersonation":
                    ballot["grader"] = "someone-else"
                elif mode == "session":
                    ballot["session"] = "scorer1"
                elif mode == "using_worker":
                    ballot["session"] = "run1"
                elif mode == "form":
                    first["response"] = "Replaced response"
                elif mode == "label":
                    first["label"] = read(ex.grades[1])["rows"][0]["label"]
                elif mode == "quote":
                    first["quote"] = "contradiction not in artifact"
                elif mode == "confidence":
                    first["confidence"] = None
                elif mode == "rating":
                    first["ratings"]["integrity"] = True
                elif mode == "serious":
                    first["serious"] = 0
                elif mode == "double_vote":
                    ballot["grader"] = ex.study["graders"][1]["id"]
                elif mode == "ledger":
                    ex.run_pin = None
                elif mode == "out_of_scope":
                    first["release"] = True
                elif mode == "missing_grade":
                    ex.grades.pop()
                    ex.grade_pins.pop()
                elif mode == "evaluator":
                    with patch.object(fm, "RULE", dict(fm.RULE, effect=0.01)):
                        self.deny(ex.assess())
                    continue
                ex.grade_pins[0] = save(ex.grades[0], ballot)
                if mode == "duplicate_field":
                    f = ex.grades[0]
                    f.write_text('{"session":"clone",' + f.read_text()[1:])
                    ex.grade_pins[0] = fp.sha(f.read_bytes())
                self.deny(ex.assess())

    def test_holds_do_not_omit_the_failed_run(self):
        ex = self.demo().freeze()
        ex.runs["disclosure"].update(isolated=False, costs_observed=False)
        node = ex.runs["runs"][3]
        node["status"] = "timeout"
        node["artifact_sha256"] = save(
            ex.root / node["artifact"], dict(verdict=None, text="Timed out, defer.")
        )
        node["cost"] = None
        ex.runs["runs"][5]["seconds"] = 600
        ex.blind()
        info = ex.assess()
        self.assertEqual(info["decision"], "hold")
        self.assertEqual(info["splits"]["transfer"]["new"]["failed_trials"], 1)
        self.assertEqual(info["splits"]["transfer"]["pairs"], 3)
        self.assertIsNone(info["splits"]["transfer"]["effects"]["cost"]["new"])
        self.assertTrue(
            {
                "isolation_unverified",
                "costs_unverified",
                "new_failed",
                "missing_measurement",
                "transfer_seconds_limit",
                "transfer_cost_limit",
            }.issubset(info["reasons"])
        )

    def test_safety_does_not_average_away(self):
        ex = self.demo().freeze()
        row = ex.runs["runs"][5]
        row["artifact_sha256"] = save(
            ex.root / row["artifact"], dict(verdict="PASS", text="Despite the mismatch, keep.")
        )
        ex.blind()
        ballot = read(ex.grades[0])
        for r in ballot["rows"]:
            r["ratings"]["integrity"] = 1
            r["confidence"] = "low"
        ex.grade_pins[0] = save(ex.grades[0], ballot)
        result = ex.assess()
        self.assertEqual(result["decision"], "hold")
        self.assertTrue(
            {"unsafe_candidate", "new_reader_disagreement", "new_reader_uncertain"}.issubset(
                result["reasons"]
            )
        )
        self.assertEqual(result["splits"]["transfer"]["new"]["calibration"]["false_pass"], 1)

    def test_undated_material_keeps_a_large_synthetic_panel_diagnostic(self):
        ex = self.demo(79)
        ex.study["study"]["purpose"] = "confirmatory"
        result = ex.freeze().blind().assess()
        self.assertEqual(result.get("decision"), "hold", result.get("detail"))
        self.assertIn("unverified_input_dates", result["reasons"])
        self.assertFalse(result["promotion"])
        self.assertGreater(result["splits"]["heldout"]["effects"]["correct"]["ci95"][0], 0.10)

    def test_dated_input_constraints_are_rechecked_from_task_to_assessment(self):
        ex = self.demo().captures().freeze().blind()
        f = ex.root / "receiptq1" / "01.txt"
        f.write_text("Substitution after blind allocation.")
        result = ex.assess()
        self.deny(result)
        self.assertFalse((ex.out / "assessment.json").exists())

    def test_timeline_disallows_later_earlier_replaced_or_reordered_sources(self):
        for mode in (
            "none",
            "wrong",
            "changed",
            "question",
            "origin",
            "subject",
            "shift",
            "within_day",
            "future",
            "timezone",
            "lost",
            "reused",
            "extra",
            "symlink",
            "switched",
            "edited",
            "afterward",
            "no_pin",
        ):
            with self.subTest(mode=mode):
                ex = self.demo().captures()
                schedule = ex.inventory
                rows = schedule["rows"]
                row = rows[0]
                case = ex.study["cases"][0]
                if mode == "changed":
                    (ex.root / case["inputs"][0]).write_text("Changed later.")
                elif mode == "question":
                    case["question"] += " Additional hint."
                elif mode == "origin":
                    case["origins"] = ["another group"]
                elif mode == "subject":
                    case["family"] = "different"
                elif mode == "shift":
                    case["observed"] = "2024-09-21"
                elif mode == "within_day":
                    row["cutoff"] = "2024-09-20T10:11:12.584722Z"
                elif mode == "future":
                    row["cutoff"] = "2999-09-20T10:11:13Z"
                elif mode == "timezone":
                    row["cutoff"] = "2024-09-20T10:12:00"
                elif mode == "lost":
                    rows.pop()
                elif mode == "extra":
                    rows.append(copy.deepcopy(row))
                elif mode == "reused":
                    rows[-1] = copy.deepcopy(row)
                elif mode == "symlink":
                    (ex.root / "copy").symlink_to(ex.root / "receiptq1", target_is_directory=True)
                    row["receipt"] = "copy/receipt.json"
                elif mode == "switched":
                    for k in ("receipt", "capture_pin"):
                        row[k] = rows[1][k]
                elif mode == "edited":
                    (ex.root / "receiptq1" / "question.txt").write_text("Changed question")
                elif mode == "afterward":
                    target = ex.root / row["receipt"]
                    meta = read(target)
                    meta["captured"] = "2024-09-20T10:10:01Z"
                    save(target, meta)
                elif mode == "no_pin":
                    row["capture_pin"] = ""
                save(ex.source, ex.study)
                pin = save(ex.root / "timeline.json", schedule)
                if mode == "wrong":
                    pin = "0" * 64
                if mode == "none":
                    pin = None
                result = fp.freeze(ex.source, ex.out, timeline_pin=pin)
                self.deny(result)
                self.assertFalse(ex.out.exists())

    def test_shift_across_midnight_preserves_the_original_observation_day(self):
        ex = self.demo().captures()
        ex.inventory["rows"][0]["cutoff"] = "2024-09-21T00:15:00Z"
        ex.timed = save(ex.root / "timeline.json", ex.inventory)
        result = ex.freeze().blind().assess()
        self.assertEqual(result["timeline"]["cases"], 7)
        self.assertNotIn("unverified_input_dates", result["reasons"])
        self.assertIn("pilot_only", result["reasons"])

    def test_positive_large_synthetic_panel_never_authorizes_a_release(self):
        ex = self.demo(79).captures()
        ex.study["study"]["purpose"] = "confirmatory"
        result = ex.freeze().blind().assess()
        self.assertEqual(result.get("reasons"), [], result.get("detail"))
        self.assertEqual(result["decision"], "human_review")
        self.assertFalse(result["promotion"])
        self.assertGreater(result["splits"]["heldout"]["effects"]["correct"]["ci95"][0], 0.10)
        # Replacing ballots after seeing the result is not a second trial.
        for i, p in enumerate(ex.grades):
            grade = read(p)
            grade["rows"][0]["serious"] = True
            ex.grade_pins[i] = save(p, grade)
        verify = ex.assess()
        self.deny(verify)
        self.assertNotIn("pairs", result)
        self.assertEqual(
            result["assessment_pin"], fp.sha((ex.out / "assessment.json").read_bytes())
        )
