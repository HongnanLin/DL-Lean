"""Capture an unanswered question and its byte-exact, screened inputs.

Local wall time is an observation, not a trusted external timestamp. An independent
custodian keeps the initial receipt hashes, attests the real decision cutoff and
supplies a separately preserved timeline hash. No authority to evaluate an answer.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
import re

from .evidence import checked, require
from . import field_protocol as fp

REQUEST = "atlas.field-input@1"
RECEIPT = "atlas.field-capture@1"
TIMELINE = "atlas.field-timeline@1"
PLAN = "atlas.field-plan@3"
PROPERTIES = ("id", "family", "project", "origins", "aliases", "question")


def now():
    return datetime.now(timezone.utc)


def time_value(value):
    require(
        isinstance(value, str)
        and re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z", value
        ),
        "precise UTC timestamp ending in Z required",
    )
    # Python 3.10 fromisoformat cannot read Z or arbitrary fractional precision.
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in value else "%Y-%m-%dT%H:%M:%SZ"
    return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)


def signature(custodian, case):
    fp.identity(custodian)
    for key in ("id", "family", "project"):
        fp.identity(case[key])
    fp.distinct(case["origins"])
    require(isinstance(case["aliases"], list), "list of case aliases required")
    if case["aliases"]:
        fp.distinct(case["aliases"])
    fp.clean(case["question"])
    return fp.sha(fp.encoded({"custodian": custodian, **{k: case[k] for k in PROPERTIES}}))


def _write_private(path, data):
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


@checked
def capture(source, out):
    """No supplied timestamp, answer key or live retriever is accepted."""
    raw = fp.read_bytes(source)
    payload = fp.decode(raw)
    fp.fields(payload, "schema custodian id family project origins aliases question inputs")
    require(payload["schema"] == REQUEST, "malformed capture request")
    subject = signature(payload["custodian"], payload)
    names = payload["inputs"]
    require(
        isinstance(names, list) and 1 <= len(names) <= 12 and len(names) == len(set(names)),
        "expected one to twelve evidence inputs",
    )
    data = [fp.material(source.parent, name) for name in names]
    pins = [entry[0] for entry in data]
    require(len(set(pins)) == len(pins), "duplicate input bytes")
    require(
        out.absolute() == out.resolve() and not fp.PRIVATE.search(str(out)),
        "untrusted capture path",
    )
    out.mkdir(mode=0o700, exist_ok=False)
    for n, (digest, text) in enumerate(data, 1):
        name = f"{n:02}.txt"
        _write_private(out / name, text.encode())
        require(fp.material(out, name)[0] == digest, "copy differs from input")
    _write_private(out / "question.txt", payload["question"].encode())
    require(
        fp.read_bytes(source) == raw
        and all(fp.material(source.parent, k)[0] == h for k, h in zip(names, pins)),
        "evidence changed while capturing",
    )
    stamp = now().isoformat(timespec="microseconds").replace("+00:00", "Z")
    rec = dict(schema=RECEIPT, subject=subject, captured=stamp, inputs=pins)
    pin = fp.save(out / "receipt.json", rec)
    return dict(
        schema="atlas.field-result@2",
        status="pass",
        stage="captured",
        capture_pin=pin,
        captured=stamp,
        files=len(pins),
        promotion=False,
    )


def validate(root, plan, inputs, pin):
    """Match every case to one private record, not just one declared day."""
    if plan.get("schema") != PLAN:
        require(not pin and "timeline" not in plan, "unexpected evidence timeline")
        return None
    manifest = fp.bound(fp.member(root, plan["timeline"]), pin)
    fp.fields(manifest, "schema custodian rows")
    require(
        manifest["schema"] == TIMELINE and plan["custodian"] == manifest["custodian"],
        "mismatched evidence custodian",
    )
    cases = {row["id"]: row for row in plan["cases"]}
    rows = manifest["rows"]
    require(isinstance(rows, list) and len(rows) == len(cases), "timeline must cover all cases")
    used = set()
    latest = now()
    for item in rows:
        fp.fields(item, "case receipt capture_pin cutoff")
        cid = item["case"]
        require(isinstance(cid, str) and cid in cases, "extra or repeated capture")
        case = cases.pop(cid)
        path = fp.member(root, item["receipt"])
        require(path.name == "receipt.json" and path not in used, "invalid or reused input receipt")
        used.add(path)
        record = fp.bound(path, item["capture_pin"])
        fp.fields(record, "schema subject captured inputs")
        require(
            record["schema"] == RECEIPT and record["subject"] == signature(plan["custodian"], case),
            "different case, question, origin or custodian",
        )
        when = time_value(record["captured"])
        stop = time_value(item["cutoff"])
        require(when <= stop <= latest, "future cutoff or post-decision capture")
        require(
            when.date().isoformat() == case["observed"],
            "input capture and case date must agree in UTC",
        )
        expected = [inputs[cid][name] for name in case["inputs"]]
        require(record["inputs"] == expected, "new or reordered inputs after capture")
        require(
            fp.material(path.parent, "question.txt")[1] == case["question"],
            "captured question changed",
        )
        for n, digest in enumerate(expected, 1):
            require(fp.material(path.parent, f"{n:02}.txt")[0] == digest, "captured bytes changed")
    require(not cases, "missing input receipt")
    return dict(timeline_pin=pin, cases=len(rows), basis="custodian pins and local capture clock")
