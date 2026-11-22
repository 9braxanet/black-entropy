"""
calibration_engine/ingest/contract_seeder.py
Searches Manifold Markets for open contracts matching configured keywords,
writes them to sable/data/contracts.json, and keeps the list current.
Also handles manual Kalshi contract registration.
"""
from __future__ import annotations
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

log = logging.getLogger(__name__)

MANIFOLD_BASE    = "https://api.manifold.markets/v0"
CONTRACTS_PATH   = Path(__file__).parent.parent.parent / "sable" / "data" / "contracts.json"

# ── Event type keyword mapping ────────────────────────────────────────────────

KEYWORD_MAP: dict[str, list[str]] = {
    # Maritime / supply-chain (primary vertical)
    "chokepoint_closure":          ["Suez", "Hormuz", "Panama Canal", "Bab el-Mandeb", "strait", "canal blocked"],
    "port_disruption":             ["port strike", "dockworkers", "port closure", "port congestion"],
    "shipping_rates_shock":        ["freight rates", "container rates", "Baltic Dry", "tanker rates"],
    # Macro / finance (the machinery is domain-agnostic)
    "fed_rate_decision":           ["Fed rate", "FOMC", "federal funds", "interest rate cut", "interest rate hike"],
    "economic_indicator_surprise": ["CPI", "inflation", "GDP", "unemployment rate", "NFP", "jobs report", "PCE"],
    "geopolitical_escalation":     ["war", "sanctions", "military", "conflict", "NATO", "invasion"],
    "corporate_earnings_surprise": ["earnings beat", "earnings miss", "revenue surprise"],
    "regulatory_action":           ["SEC", "FTC", "antitrust", "FINMA", "regulation", "enforcement"],
    "election_outcome":            ["election", "president", "senate", "congress", "vote", "poll"],
    "central_bank_communication":  ["Fed chair", "Powell", "ECB", "Lagarde", "central bank statement"],
    "macro_regime_shift":          ["recession", "soft landing", "stagflation", "bear market", "credit crisis"],
}

MIN_LIQUIDITY       = 50      # minimum total liquidity in USD
MIN_TRADERS         = 10      # minimum number of traders
MAX_CONTRACTS       = 5       # max contracts per keyword to avoid overload at seed stage


# ── Manifold search ───────────────────────────────────────────────────────────

def search_manifold(keyword: str, limit: int = MAX_CONTRACTS) -> list[dict]:
    """Returns open Manifold markets matching keyword."""
    try:
        r = requests.get(
            f"{MANIFOLD_BASE}/search-markets",
            params={
                "term":   keyword,
                "limit":  limit * 2,   # fetch extra, filter below
                "filter": "open",
                "sort":   "liquidity",
            },
            timeout=10,
        )
        r.raise_for_status()
        markets = r.json()
        # Filter: binary only, sufficient liquidity and traders
        filtered = [
            m for m in markets
            if m.get("outcomeType") == "BINARY"
            and m.get("totalLiquidity", 0) >= MIN_LIQUIDITY
            and m.get("uniqueBettorCount", 0) >= MIN_TRADERS
        ]
        return filtered[:limit]
    except Exception as e:
        log.warning(f"Manifold search failed for '{keyword}': {e}")
        return []


def manifold_to_contract(market: dict, event_type: str) -> dict:
    """Converts a Manifold market dict to a Black Entropy contract record."""
    return {
        "contract_id": market["id"],
        "venue":       "manifold",
        "event_type":  event_type,
        "p_market":    round(float(market.get("probability", 0.5)), 4),
        "question":    market.get("question", ""),
        "url":         market.get("url", ""),
        "close_time":  market.get("closeTime", ""),
        "liquidity":   round(float(market.get("totalLiquidity", 0)), 2),
        "traders":     int(market.get("uniqueBettorCount", 0)),
        "seeded_at":   datetime.now(timezone.utc).isoformat(),
    }


# ── Manual Kalshi registration ────────────────────────────────────────────────

def register_kalshi_contract(
    ticker:     str,
    event_type: str,
    question:   str,
    p_market:   float,
) -> dict:
    """
    Manually register a Kalshi contract.
    Use when you've identified a high-value Kalshi market to track.
    """
    return {
        "contract_id": ticker,
        "venue":       "kalshi",
        "event_type":  event_type,
        "p_market":    round(p_market, 4),
        "question":    question,
        "url":         f"https://kalshi.com/markets/{ticker}",
        "close_time":  "",
        "liquidity":   0.0,
        "traders":     0,
        "seeded_at":   datetime.now(timezone.utc).isoformat(),
    }


# ── Seed runner ───────────────────────────────────────────────────────────────

class ContractSeeder:
    """
    Maintains contracts.json with a live set of open contracts.
    Call seed() on startup and refresh() daily to keep current.
    """

    def __init__(self, path: Path = CONTRACTS_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[dict]:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return []

    def _save(self, contracts: list[dict]) -> None:
        self.path.write_text(json.dumps(contracts, indent=2))
        log.info(f"Saved {len(contracts)} contracts to {self.path}")

    def seed(self) -> list[dict]:
        """
        Full seed: search all keywords, deduplicate, write contracts.json.
        Run once on first startup.
        """
        existing = {c["contract_id"] for c in self._load()}
        new_contracts = []
        total_searched = 0

        for event_type, keywords in KEYWORD_MAP.items():
            for kw in keywords[:2]:   # 2 keywords per type at seed stage
                markets = search_manifold(kw)
                for m in markets:
                    if m["id"] not in existing:
                        new_contracts.append(manifold_to_contract(m, event_type))
                        existing.add(m["id"])
                total_searched += 1
                time.sleep(0.3)   # rate limit

        all_contracts = self._load() + new_contracts
        # Deduplicate by contract_id
        seen = set()
        deduped = []
        for c in all_contracts:
            if c["contract_id"] not in seen:
                deduped.append(c)
                seen.add(c["contract_id"])

        self._save(deduped)
        log.info(f"Seeded {len(new_contracts)} new contracts ({total_searched} searches)")
        return deduped

    def refresh(self) -> dict:
        """
        Incremental refresh: update p_market for existing contracts,
        remove closed ones, add new ones found since last seed.
        """
        contracts = self._load()
        if not contracts:
            return {"added": 0, "updated": 0, "removed": 0, "total": 0}

        updated = 0
        to_remove = []

        for c in contracts:
            if c["venue"] != "manifold":
                continue
            try:
                r = requests.get(
                    f"{MANIFOLD_BASE}/market/{c['contract_id']}",
                    timeout=8,
                )
                r.raise_for_status()
                d = r.json()
                if d.get("isResolved") or d.get("closeTime", 9e18) < time.time() * 1000:
                    to_remove.append(c["contract_id"])
                    continue
                new_p = round(float(d.get("probability", c["p_market"])), 4)
                if abs(new_p - c["p_market"]) > 0.005:
                    c["p_market"] = new_p
                    updated += 1
            except Exception as e:
                log.warning(f"Refresh failed for {c['contract_id']}: {e}")
            time.sleep(0.2)

        contracts = [c for c in contracts if c["contract_id"] not in to_remove]

        # Try to add a small number of fresh contracts
        added = self._add_fresh(contracts)

        self._save(contracts)
        return {
            "added":   added,
            "updated": updated,
            "removed": len(to_remove),
            "total":   len(contracts),
        }

    def _add_fresh(self, existing: list[dict]) -> int:
        """Adds up to 3 new contracts not already tracked."""
        existing_ids = {c["contract_id"] for c in existing}
        added = 0
        # Sample one keyword per type
        for event_type, keywords in list(KEYWORD_MAP.items())[:3]:
            markets = search_manifold(keywords[0], limit=3)
            for m in markets:
                if m["id"] not in existing_ids and added < 3:
                    existing.append(manifold_to_contract(m, event_type))
                    existing_ids.add(m["id"])
                    added += 1
            time.sleep(0.3)
        return added

    def add_kalshi(self, ticker: str, event_type: str, question: str, p_market: float) -> None:
        """Register a Kalshi contract manually."""
        contracts = self._load()
        if any(c["contract_id"] == ticker for c in contracts):
            log.info(f"Kalshi contract {ticker} already registered")
            return
        contracts.append(register_kalshi_contract(ticker, event_type, question, p_market))
        self._save(contracts)
        log.info(f"Registered Kalshi contract: {ticker}")

    def status(self) -> dict:
        """Returns summary of current contract list."""
        contracts = self._load()
        by_type   = {}
        by_venue  = {}
        for c in contracts:
            by_type[c["event_type"]]  = by_type.get(c["event_type"], 0) + 1
            by_venue[c["venue"]]      = by_venue.get(c["venue"], 0) + 1
        return {
            "total":    len(contracts),
            "by_type":  by_type,
            "by_venue": by_venue,
            "path":     str(self.path),
        }


# ── Seed with fallback examples if network unavailable ───────────────────────

FALLBACK_CONTRACTS = [
    {
        "contract_id": "suez-canal-7day-closure-2027",
        "venue":       "manifold",
        "event_type":  "chokepoint_closure",
        "p_market":    0.08,
        "question":    "Will the Suez Canal be closed to transit for 7+ consecutive days in 2027?",
        "url":         "https://manifold.markets",
        "close_time":  "2027-12-31T00:00:00Z",
        "liquidity":   500.0,
        "traders":     85,
        "seeded_at":   datetime.now(timezone.utc).isoformat(),
        "fallback":    True,
    },
    {
        "contract_id": "hormuz-transit-disruption-2027",
        "venue":       "manifold",
        "event_type":  "chokepoint_closure",
        "p_market":    0.12,
        "question":    "Will Strait of Hormuz tanker transits fall 25%+ below seasonal average in any month of 2027?",
        "url":         "https://manifold.markets",
        "close_time":  "2027-12-31T00:00:00Z",
        "liquidity":   800.0,
        "traders":     120,
        "seeded_at":   datetime.now(timezone.utc).isoformat(),
        "fallback":    True,
    },
    {
        "contract_id": "us-recession-2027",
        "venue":       "manifold",
        "event_type":  "macro_regime_shift",
        "p_market":    0.25,
        "question":    "Will the US enter a recession in 2027?",
        "url":         "https://manifold.markets",
        "close_time":  "2027-12-31T00:00:00Z",
        "liquidity":   300.0,
        "traders":     45,
        "seeded_at":   datetime.now(timezone.utc).isoformat(),
        "fallback":    True,
    },
]


def seed_fallback(path: Path = CONTRACTS_PATH) -> None:
    """Write fallback contracts when network is unavailable. No-op if the file already exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(FALLBACK_CONTRACTS, indent=2))
        log.info(f"Wrote {len(FALLBACK_CONTRACTS)} fallback contracts to {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    seeder = ContractSeeder()
    try:
        contracts = seeder.seed()
        print(json.dumps(seeder.status(), indent=2))
    except Exception as e:
        log.warning(f"Live seed failed ({e}), writing fallback contracts")
        seed_fallback()
