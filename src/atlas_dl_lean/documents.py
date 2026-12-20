"""Shared strict readers for evidence. Reject ambiguity before validating a value."""

import json
import math


def fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _invalid(value):
    raise ValueError(f"nonfinite JSON value {value}")


def _finite(value):
    result = float(value)
    if not math.isfinite(result):
        _invalid(value)
    return result


def loads(raw):
    return json.loads(raw, object_pairs_hook=fields, parse_constant=_invalid, parse_float=_finite)


def metric_pointer(*parts):
    """RFC 6901 URI fragment without '#'. Encode path parts, never a dotted string."""
    from urllib.parse import quote

    if not parts:
        raise ValueError("name a metric, not a whole document")
    pointer = "".join("/" + str(s).replace("~", "~0").replace("/", "~1") for s in parts)
    return quote(pointer, safe="/~")


def metric_parts(key):
    """Keep legacy dotted references. A leading slash selects explicit JSON Pointer."""
    import re
    from urllib.parse import unquote

    if key.startswith("/"):
        if "#" in key or re.search(r"%(?![0-9A-Fa-f]{2})", key):
            raise ValueError("invalid percent-encoding or fragment delimiter")
        decoded = unquote(key, encoding="utf-8", errors="strict")
        if re.search(r"~(?![01])", decoded):
            raise ValueError("invalid JSON Pointer escape")
        return tuple(s.replace("~1", "/").replace("~0", "~") for s in decoded[1:].split("/"))
    clean = key.lstrip("$.")
    if not re.fullmatch(r"[^.\[\]]+(?:\[\d+\])*(?:\.[^.\[\]]+(?:\[\d+\])*)*", clean):
        raise ValueError("bad metric path")
    return tuple(re.findall(r"[^.\[\]]+", clean))
