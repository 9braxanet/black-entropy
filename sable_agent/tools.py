"""
sable_agent/tools.py
Read-only tool registry. THE security boundary: no tool in this module
can write to the ledger, the DB, or any queue — writes exist only in
gates.py and are executed by the harness after validation. A hostile
fetched page can influence text; it cannot reach a write capability.

Each tool returns a JSON-serialisable dict. fetch_url logs a content
hash into the run's fetch log so citations can be cross-checked against
what was actually seen.
"""
from __future__ import annotations
import ast
import html
import json
import logging
import operator
import re
from typing import Callable, Optional

import requests

from sable.signals.collectors import provenance_hash

log = logging.getLogger(__name__)

FETCH_TIMEOUT   = 20.0
MAX_CONTENT     = 8_000     # chars of page text handed to the model
USER_AGENT      = "black-entropy-agent/0.1 (+research)"


def _strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    return re.sub(r"\s+", " ", raw).strip()


def fetch_url(args: dict, ctx: "RunContext") -> dict:
    """GET a URL (allowlist-checked), return readable text + content hash."""
    url = args.get("url", "")
    if not url.startswith(("http://", "https://")):
        return {"error": "only http(s) URLs"}
    domain = url.split("/")[2].lower()
    if ctx.domain_allowlist is not None and not any(
        domain == d or domain.endswith("." + d) for d in ctx.domain_allowlist
    ):
        return {"error": f"domain '{domain}' not in mission allowlist"}
    if len(ctx.fetch_log) >= ctx.max_fetches:
        return {"error": "fetch budget exhausted"}
    try:
        r = requests.get(url, timeout=FETCH_TIMEOUT,
                         headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        text  = _strip_html(r.text)[:MAX_CONTENT]
        chash = provenance_hash(text)
        ctx.fetch_log[chash] = {"url": url, "domain": domain}
        return {"url": url, "content": text, "content_hash": chash}
    except Exception as e:
        return {"error": f"fetch failed: {e}"}


GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"


def search_web(args: dict, ctx: "RunContext") -> dict:
    """
    News-archive search via the GDELT DOC API (free, keyless, built for
    programmatic use — and already part of this stack's collector roadmap).
    Returns candidate URLs only — pages must still be fetched with
    fetch_url to be citable (search snippets are never evidence).
    Optional args: start_date / end_date as YYYYMMDD for historical events.
    """
    query = args.get("query", "")
    if not query:
        return {"error": "empty query"}
    params = {
        "query":      query,
        "mode":       "artlist",
        "format":     "json",
        "maxrecords": 10,
        "sort":       "hybridrel",
        "startdatetime": f"{args.get('start_date', '20170101')}000000",
    }
    if args.get("end_date"):
        params["enddatetime"] = f"{args['end_date']}235959"
    try:
        r = requests.get(GDELT_DOC, params=params, timeout=FETCH_TIMEOUT,
                         headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        articles = r.json().get("articles", [])
        seen, results = set(), []
        for a in articles:
            url, domain = a.get("url", ""), a.get("domain", "")
            if url and domain and domain not in seen:
                seen.add(domain)      # one result per domain → source diversity
                results.append({"url": url, "domain": domain,
                                "title": a.get("title", ""),
                                "date":  a.get("seendate", "")})
            if len(results) >= 8:
                break
        return {"query": query, "results": results}
    except json.JSONDecodeError:
        return {"error": "search returned no parseable results — try different terms"}
    except Exception as e:
        return {"error": f"search failed: {e}"}


def search_markets(args: dict, ctx: "RunContext") -> dict:
    """Search open Manifold markets (public API, no key)."""
    from calibration_engine.ingest.market_poller import search_manifold_markets
    query   = args.get("query", "")
    results = search_manifold_markets(query, limit=int(args.get("limit", 8)))
    slim = [{
        "contract_id": m.get("id"),
        "question":    m.get("question"),
        "probability": m.get("probability"),
        "volume":      m.get("volume"),
        "url":         m.get("url"),
    } for m in results if m.get("outcomeType") == "BINARY"]
    return {"query": query, "markets": slim}


CALIBRATION_QUERIES = {
    "open_past_target": """
        SELECT contract_id, event_type, p_sable, t_forecast,
               json_extract(metadata, '$.question') AS question
        FROM predictions WHERE outcome IS NULL
        ORDER BY t_forecast LIMIT 20
    """,
    "resolved_counts": """
        SELECT event_type, COUNT(*) AS n, AVG(outcome) AS base_rate
        FROM resolved GROUP BY event_type
    """,
}


def read_calibration(args: dict, ctx: "RunContext") -> dict:
    """Pre-canned read-only queries — the model never writes SQL."""
    name = args.get("query", "")
    sql  = CALIBRATION_QUERIES.get(name)
    if sql is None:
        return {"error": f"unknown query '{name}'",
                "available": sorted(CALIBRATION_QUERIES)}
    from calibration_engine.store.db import get_conn
    conn = get_conn()
    try:
        rows = [dict(r) for r in conn.execute(sql).fetchall()]
    finally:
        conn.close()
    return {"query": name, "rows": rows}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def compute(args: dict, ctx: "RunContext") -> dict:
    """AST-based arithmetic. No eval, no names, no calls."""
    expr = args.get("expr", "")
    try:
        return {"expr": expr, "result": _safe_eval(ast.parse(expr, mode="eval").body)}
    except Exception as e:
        return {"error": f"bad expression: {e}"}


TOOLS: dict[str, Callable] = {
    "fetch_url":        fetch_url,
    "search_web":       search_web,
    "search_markets":   search_markets,
    "read_calibration": read_calibration,
    "compute":          compute,
}

TOOL_SPECS = {
    "fetch_url":        'fetch_url {"url": "https://…"} — fetch a page, returns text + content_hash',
    "search_web":       'search_web {"query": "…", "start_date": "YYYYMMDD?", "end_date": "YYYYMMDD?"} — news-archive search; NEVER guess URLs, search first',
    "search_markets":   'search_markets {"query": "…"} — search open Manifold binary markets',
    "read_calibration": 'read_calibration {"query": "open_past_target" | "resolved_counts"}',
    "compute":          'compute {"expr": "0.62 * 100"} — arithmetic only',
}


class RunContext:
    """Per-run mutable state the tools may touch: fetch log + budgets."""

    def __init__(self, domain_allowlist: Optional[list[str]], max_fetches: int):
        self.domain_allowlist = domain_allowlist
        self.max_fetches      = max_fetches
        self.fetch_log: dict[str, dict] = {}    # content_hash → {url, domain}
