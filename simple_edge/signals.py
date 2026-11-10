"""signals.py — fetch Metaculus questions, poll market data, read prices.

Standard-library HTTP only (urllib). No API keys required for these endpoints.

Quick reference:
- Metaculus public API:   https://www.metaculus.com/api2/questions/{id}/
- Manifold public API:    https://api.manifold.markets/v0/market/{slug}
- Kalshi public API:      https://api.elections.kalshi.com/trade-api/v2/markets/{ticker}
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional


USER_AGENT = "simple_edge/0.1 (+research)"
TIMEOUT = 15.0


@dataclass
class Quote:
    venue: str          # "metaculus" | "manifold" | "kalshi"
    id: str             # venue-native identifier
    question: str
    price_yes: float    # implied probability of YES in (0,1)
    volume: Optional[float] = None
    fetched_at: float = 0.0
    raw: Optional[dict] = None


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Metaculus
# ---------------------------------------------------------------------------

def fetch_metaculus(question_id: int) -> Quote:
    """Fetch a Metaculus binary question by numeric id."""
    url = f"https://www.metaculus.com/api2/questions/{question_id}/"
    data = _get_json(url)
    title = data.get("title") or data.get("question", {}).get("title", "")
    # Community prediction location varies by API version; try common paths.
    p = None
    cp = data.get("community_prediction") or {}
    if isinstance(cp, dict):
        full = cp.get("full") or {}
        p = full.get("q2") if isinstance(full, dict) else None
    if p is None:
        # newer schema: data["question"]["aggregations"]["recency_weighted"]["latest"]["centers"][0]
        try:
            p = data["question"]["aggregations"]["recency_weighted"]["latest"]["centers"][0]
        except (KeyError, IndexError, TypeError):
            p = None
    if p is None:
        raise RuntimeError(f"could not extract community prediction for q{question_id}")
    return Quote(
        venue="metaculus",
        id=str(question_id),
        question=title,
        price_yes=float(p),
        fetched_at=time.time(),
        raw=data,
    )


# ---------------------------------------------------------------------------
# Manifold
# ---------------------------------------------------------------------------

def fetch_manifold(slug: str) -> Quote:
    """Fetch a Manifold market by URL slug (the part after /<user>/)."""
    url = f"https://api.manifold.markets/v0/slug/{urllib.parse.quote(slug)}"
    data = _get_json(url)
    if data.get("outcomeType") != "BINARY":
        raise ValueError(f"market {slug} is not BINARY (got {data.get('outcomeType')})")
    return Quote(
        venue="manifold",
        id=data.get("id", slug),
        question=data.get("question", ""),
        price_yes=float(data["probability"]),
        volume=data.get("volume"),
        fetched_at=time.time(),
        raw=data,
    )


# ---------------------------------------------------------------------------
# Kalshi (public read-only quote)
# ---------------------------------------------------------------------------

def fetch_kalshi(ticker: str) -> Quote:
    """Fetch a Kalshi market by ticker. Uses public read endpoint (no auth)."""
    url = f"https://api.elections.kalshi.com/trade-api/v2/markets/{urllib.parse.quote(ticker)}"
    data = _get_json(url)
    m = data.get("market", data)
    yes_bid = m.get("yes_bid")
    yes_ask = m.get("yes_ask")
    if yes_bid is None or yes_ask is None:
        raise RuntimeError(f"no bid/ask for {ticker}")
    # Kalshi quotes in cents (0-100). Midpoint as implied YES probability.
    mid_cents = (float(yes_bid) + float(yes_ask)) / 2.0
    return Quote(
        venue="kalshi",
        id=ticker,
        question=m.get("title", ""),
        price_yes=mid_cents / 100.0,
        volume=m.get("volume"),
        fetched_at=time.time(),
        raw=data,
    )


# ---------------------------------------------------------------------------
# Polling helper
# ---------------------------------------------------------------------------

def poll(targets: list[tuple[str, str]], interval_sec: float = 60.0, cycles: Optional[int] = None):
    """Yield Quote objects on a fixed interval.

    `targets` is a list of (venue, id) pairs, where venue is one of
    {"metaculus", "manifold", "kalshi"} and id is the venue-native key
    (int question id, slug, or ticker, respectively).
    Stops after `cycles` iterations, or runs forever if None.
    """
    dispatch = {
        "metaculus": lambda x: fetch_metaculus(int(x)),
        "manifold": fetch_manifold,
        "kalshi": fetch_kalshi,
    }
    n = 0
    while cycles is None or n < cycles:
        for venue, ident in targets:
            try:
                yield dispatch[venue](ident)
            except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, ValueError) as e:
                yield Quote(venue=venue, id=str(ident), question="<error>", price_yes=float("nan"), raw={"error": str(e)})
        n += 1
        if cycles is None or n < cycles:
            time.sleep(interval_sec)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="fetch a single market quote")
    ap.add_argument("venue", choices=["metaculus", "manifold", "kalshi"])
    ap.add_argument("id", help="question id, slug, or ticker")
    args = ap.parse_args()

    fn = {"metaculus": lambda x: fetch_metaculus(int(x)), "manifold": fetch_manifold, "kalshi": fetch_kalshi}[args.venue]
    q = fn(args.id)
    print(json.dumps({
        "venue": q.venue, "id": q.id, "question": q.question,
        "price_yes": q.price_yes, "volume": q.volume,
    }, indent=2))
