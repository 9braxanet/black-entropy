"""
calibration_engine/ingest/market_poller.py
Polls Manifold Markets (free, no auth) and Kalshi (API key) for:
  - current market prices on tracked contracts
  - resolved contract outcomes
"""
from __future__ import annotations
import time
import logging
import requests
from typing import Optional

log = logging.getLogger(__name__)

MANIFOLD_BASE = "https://api.manifold.markets/v0"
KALSHI_BASE   = "https://trading-api.kalshi.com/trade-api/v2"


# ── Manifold ──────────────────────────────────────────────────────────────────

def fetch_manifold_market(market_id: str) -> Optional[dict]:
    """Returns {id, question, probability, isResolved, resolution}"""
    try:
        r = requests.get(f"{MANIFOLD_BASE}/market/{market_id}", timeout=10)
        r.raise_for_status()
        d = r.json()
        return {
            "contract_id":  market_id,
            "venue":        "manifold",
            "p_market":     d.get("probability"),
            "is_resolved":  d.get("isResolved", False),
            "outcome":      1 if d.get("resolution") == "YES" else (
                            0 if d.get("resolution") == "NO" else None),
            "question":     d.get("question", ""),
        }
    except Exception as e:
        log.warning(f"Manifold fetch failed for {market_id}: {e}")
        return None


def search_manifold_markets(query: str, limit: int = 20) -> list[dict]:
    """Search for open markets matching a query string."""
    try:
        r = requests.get(
            f"{MANIFOLD_BASE}/search-markets",
            params={"term": query, "limit": limit, "filter": "open"},
            timeout=10,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        log.warning(f"Manifold search failed: {e}")
        return []


# ── Kalshi ───────────────────────────────────────────────────────────────────

class KalshiPoller:
    def __init__(self, api_key: str):
        self.headers = {
            "Authorization": f"Token {api_key}",
            "Content-Type":  "application/json",
        }

    def fetch_market(self, ticker: str) -> Optional[dict]:
        try:
            r = requests.get(
                f"{KALSHI_BASE}/markets/{ticker}",
                headers=self.headers, timeout=10,
            )
            r.raise_for_status()
            m = r.json().get("market", {})
            yes_bid = m.get("yes_bid", 0) / 100
            yes_ask = m.get("yes_ask", 0) / 100
            p_mid   = (yes_bid + yes_ask) / 2 if yes_bid and yes_ask else None
            return {
                "contract_id": ticker,
                "venue":       "kalshi",
                "p_market":    p_mid,
                "is_resolved": m.get("status") == "finalized",
                "outcome":     1 if m.get("result") == "yes" else (
                               0 if m.get("result") == "no" else None),
                "question":    m.get("title", ""),
            }
        except Exception as e:
            log.warning(f"Kalshi fetch failed for {ticker}: {e}")
            return None

    def list_markets(self, event_ticker: str) -> list[dict]:
        try:
            r = requests.get(
                f"{KALSHI_BASE}/markets",
                params={"event_ticker": event_ticker, "status": "open"},
                headers=self.headers, timeout=10,
            )
            r.raise_for_status()
            return r.json().get("markets", [])
        except Exception as e:
            log.warning(f"Kalshi list failed: {e}")
            return []


# ── Resolution watcher ────────────────────────────────────────────────────────

class ResolutionWatcher:
    """
    Polls for resolution of all open predictions in the calibration DB.
    Call watch() on a schedule (e.g., every 30 minutes).
    """
    def __init__(self, conn, kalshi_key: Optional[str] = None):
        self.conn         = conn
        self.kalshi       = KalshiPoller(kalshi_key) if kalshi_key else None

    def watch(self) -> list[dict]:
        """Returns list of newly resolved contracts."""
        open_preds = self.conn.execute(
            "SELECT DISTINCT contract_id, venue FROM predictions WHERE outcome IS NULL"
        ).fetchall()

        resolved = []
        for row in open_preds:
            cid, venue = row["contract_id"], row["venue"]
            data = None

            if venue == "manifold":
                data = fetch_manifold_market(cid)
            elif venue == "kalshi" and self.kalshi:
                data = self.kalshi.fetch_market(cid)

            if data and data.get("is_resolved") and data.get("outcome") is not None:
                from ..store.db import resolve_prediction
                resolve_prediction(self.conn, cid, data["outcome"],
                                   p_market_close=data.get("p_market"))
                resolved.append({"contract_id": cid, "outcome": data["outcome"]})
                log.info(f"Resolved {venue}:{cid} → {data['outcome']}")

            time.sleep(0.2)   # rate limit courtesy

        if resolved:
            from ..notify import notify
            notify("Resolutions", ", ".join(
                f"{r['contract_id']} → {r['outcome']}" for r in resolved))
        return resolved
