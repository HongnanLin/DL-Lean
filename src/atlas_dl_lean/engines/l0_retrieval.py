"""Four independent read-only search adapters. Offline replay never opens the network."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from ..core.documents import loads
from ..core.integrity import atomic, require, typed
from ..core.protocol import filled
from .l0_scoop_check import _text, fingerprint

SOURCES = ("semantic_scholar", "openalex", "arxiv", "paper_kb")
MAX_BYTES = 8 * 1024 * 1024
SCHEMA = "dl-lean.search-snapshot@1"


def _row(identifier, title, abstract):
    require(filled(identifier) and len(identifier) <= 1024 and filled(title) and len(title) <= 2048,
            "missing paper identity")
    require(abstract is None or isinstance(abstract, str), "invalid abstract")
    return dict(id=identifier, title=" ".join(title.split()),
                abstract=" ".join((abstract or "").split())[:16000])


def _abstract(index):
    pairs = [(i, word) for word, indices in (index or {}).items() for i in indices]
    require(all(type(i) is int and i >= 0 for i, _ in pairs), "invalid word alignment")
    return " ".join(word for _, word in sorted(pairs))


def parse(source, raw):
    if source == "arxiv":
        require(b"<!DOCTYPE" not in raw.upper() and b"<!ENTITY" not in raw.upper(), "unsafe XML")
        items = ET.fromstring(raw).findall("{http://www.w3.org/2005/Atom}entry")
        parsed = [_row(e.findtext("{*}id"), e.findtext("{*}title"), e.findtext("{*}summary"))
                  for e in items]
        require(all("/abs/" in entry["id"] for entry in parsed), "invalid identifier in feed")
        return parsed, "public_index"
    doc = loads(raw)
    if source == "semantic_scholar":
        return [_row(d["paperId"], d["title"], d.get("abstract")) for d in doc["data"]], "public_index"
    if source == "openalex":
        return [_row(d["id"], d["title"], _abstract(d.get("abstract_inverted_index")))
                for d in doc["results"]], "public_index"
    require(source == "paper_kb" and doc["ok"] is True, "local index unavailable")
    result = doc["result"]["result"]
    require(result["ok"] is True, "local search failed")
    mode = result.get("index_status", {}).get("mode", "local_index")
    return [_row(d["paper_id"], d["title"], d.get("text")) for d in result["results"]], mode


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("unexpected search redirect")


def _query(source, query, limit, timeout):
    if source == "paper_kb":
        args = json.dumps(dict(command="search", query=query, limit=limit))
        raw = subprocess.run(["local-tools", "call", "--read-only", "--deny-external-effects",
                              "paper_query", "--args", args], check=True, timeout=timeout,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    else:
        url, options = {
            "arxiv": ("https://export.arxiv.org/api/query",
                      dict(search_query=" AND ".join('all:"' + term + '"' for term in query.replace('"', " ").split()),
                           max_results=limit, start=0)),
            "openalex": ("https://api.openalex.org/works",
                         {"search": query, "per_page": limit, "select": "id,title,abstract_inverted_index"}),
            "semantic_scholar": ("https://api.semanticscholar.org/graph/v1/paper/search",
                                 dict(query=query, limit=limit, fields="title,abstract")),
        }[source]
        request = urllib.request.Request(url + "?" + urllib.parse.urlencode(options),
                                         headers={"User-Agent": "DL-Lean/1.0 literature-audit"})
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        with client.open(request, timeout=timeout) as response:
            raw = response.read(MAX_BYTES+1)
    require(len(raw) <= MAX_BYTES, "oversize search response")
    return parse(source, raw)


def _collect(source, query, limit, timeout, fetch):
    try:
        papers, mode = fetch(source, query, limit, timeout)
        bounded = [_row(r["id"], r["title"], r["abstract"]) for r in papers[:limit]]
        return dict(status="ok" if bounded else "empty", count=len(bounded), mode=mode), bounded
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, AttributeError,
            TypeError, ET.ParseError, RecursionError, ArithmeticError) as exc:
        # A transient failure stays visible, without persisting URLs, stderr or environment data.
        code = ("HTTP-" + str(exc.code)) if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__
        return dict(status="error", count=0, mode=code), []


def _rank(results):
    # Reciprocal rank fusion uses each index once per title. Preserve the exact source
    # with the richest passage and retain all identifiers for later manual verification.
    seen = {}
    for source in SOURCES:
        titles = set()
        for rank, row in enumerate(results[source], 1):
            key = re.sub(r"[^\w]+", "", _text(row["title"]))
            require(key, "empty normalized title")
            if key in titles:
                continue
            titles.add(key)
            r = seen.setdefault(key, dict(id=fingerprint(key), origins=[], score=0, title=row["title"],
                                          source=source, abstract=row["abstract"]))
            r["origins"].append(dict(index=source, id=row["id"], rank=rank))
            r["score"] += 1 / (60 + rank)
            if len(row["abstract"]) > len(r["abstract"]):
                r.update(abstract=row["abstract"], title=row["title"], source=source)
    return sorted(seen.values(), key=lambda x: (-x["score"], x["id"]))


def _config(query, limit):
    require(filled(query) and len(query) <= 400 and query == " ".join(query.split()),
            "use a single normalized public search phrase")
    require(type(limit) is int and 1 <= limit <= 40, "limit must be in [1,40]")


def validate_snapshot(data):
    _config(data["query"], data["limit"])
    require(data["schema"] == SCHEMA and set(data) == {"schema", "query", "limit", "results",
            "availability", "ranked", "sha256"}, "invalid search snapshot")
    require(set(data["results"]) == set(data["availability"]) == set(SOURCES), "missing search provider")
    for name in SOURCES:
        rows, state = data["results"][name], data["availability"][name]
        require(type(rows) is list and type(state["count"]) is int and state["count"] == len(rows)
                and len(rows) <= data["limit"] and all(_row(r["id"], r["title"], r["abstract"]) == r for r in rows)
                and state["status"] in ({"ok"} if rows else {"empty", "error"})
                and set(state) == {"count", "mode", "status"} and filled(state["mode"]),
                "inconsistent search results")
    require(_rank(data["results"]) == data["ranked"]
            and data["sha256"] == fingerprint({k: v for k, v in data.items() if k != "sha256"}),
            "search snapshot changed")


def retrieve(query, cache, *, limit=8, online=False, timeout=7, fetch=None):
    """Create a new immutable cache or validate one offline. Send only the explicit query."""
    _config(query, limit)
    require(typed(timeout) and 0 < timeout <= 25, "invalid timeout")
    path = Path(cache).absolute()
    require(path == path.resolve() and not path.is_symlink(), "cache must be direct")
    if path.exists():
        require(path.is_file() and path.stat().st_nlink == 1 and path.stat().st_size <= 32*MAX_BYTES,
                "invalid cache file")
        snapshot = loads(path.read_bytes())
        validate_snapshot(snapshot)
        require(snapshot["query"] == query and snapshot["limit"] == limit, "different cached query")
        return snapshot
    require(online or fetch is not None, "offline cache absent, no requests issued")
    results, availability = {}, {}
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        tasks = {s: pool.submit(_collect, s, query, limit, timeout, fetch or _query) for s in SOURCES}
        for s, task in tasks.items():
            availability[s], results[s] = task.result()
    snapshot = dict(schema=SCHEMA, query=query, limit=limit, availability=availability, results=results,
                    ranked=_rank(results))
    snapshot["sha256"] = fingerprint(snapshot)
    validate_snapshot(snapshot)
    from ..core.integrity import directory_lock
    with directory_lock(path.parent, writer=True):
        require(not path.exists() and not path.is_symlink(), "cache already exists")
        atomic(path, snapshot)
    return snapshot
