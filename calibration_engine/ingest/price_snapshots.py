"""
calibration_engine/ingest/price_snapshots.py
Snapshots market prices at fixed offsets after each forecast (T+48h, T+7d)
so closing-line-value can be computed without waiting for resolution.

Run snapshot() on a schedule (e.g. hourly via APScheduler, alongside
ResolutionWatcher). Idempotent: the (prediction, label) UNIQUE constraint
makes repeat runs harmless.
"""
from __future__ import annotations
import time
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from .market_poller import fetch_manifold_market, KalshiPoller
from ..store.db import insert_price_snapshot

log = logging.getLogger(__name__)

# label → offset from t_forecast
SNAPSHOT_SCHEDULE = [
    ("t+48h", timedelta(hours=48)),
    ("t+7d",  timedelta(days=7)),
]


class SnapshotWatcher:

    def __init__(self, conn, kalshi_key: Optional[str] = None):
        self.conn   = conn
        self.kalshi = KalshiPoller(kalshi_key) if kalshi_key else None

    def _fetch_price(self, venue: str, contract_id: str) -> Optional[float]:
        data = None
        if venue == "manifold":
            data = fetch_manifold_market(contract_id)
        elif venue == "kalshi" and self.kalshi:
            data = self.kalshi.fetch_market(contract_id)
        return data.get("p_market") if data else None

    def due_snapshots(self, now: Optional[datetime] = None) -> list[dict]:
        """
        Open predictions whose snapshot offset has elapsed and that don't
        have that snapshot yet. Only forecasts with a recorded p_market are
        eligible — CLV is undefined without an entry price.
        """
        now = now or datetime.now(timezone.utc)
        rows = self.conn.execute("""
            SELECT id, contract_id, venue, t_forecast FROM predictions
            WHERE outcome IS NULL AND p_market IS NOT NULL
        """).fetchall()

        # One bulk read instead of a query per prediction
        existing = {
            (r["prediction_id"], r["label"])
            for r in self.conn.execute(
                "SELECT prediction_id, label FROM price_snapshots"
            ).fetchall()
        }

        due = []
        for row in rows:
            t_forecast = datetime.fromisoformat(row["t_forecast"])
            if t_forecast.tzinfo is None:
                t_forecast = t_forecast.replace(tzinfo=timezone.utc)
            for label, offset in SNAPSHOT_SCHEDULE:
                if (row["id"], label) not in existing and now >= t_forecast + offset:
                    due.append({
                        "prediction_id": row["id"],
                        "contract_id":   row["contract_id"],
                        "venue":         row["venue"],
                        "label":         label,
                    })
        return due

    def snapshot(self, now: Optional[datetime] = None) -> list[dict]:
        """Fetches and stores all due snapshots. Returns what was written."""
        written = []
        price_cache: dict[tuple[str, str], Optional[float]] = {}
        for item in self.due_snapshots(now):
            key = (item["venue"], item["contract_id"])
            if key not in price_cache:
                price_cache[key] = self._fetch_price(*key)
                time.sleep(0.2)   # rate limit courtesy — network fetches only
            p = price_cache[key]
            if p is None:
                log.warning(f"No price for {item['venue']}:{item['contract_id']} — skipped")
                continue
            if insert_price_snapshot(
                self.conn, item["prediction_id"], item["label"], p
            ):
                written.append({**item, "p_market": p})
                log.info(f"Snapshot {item['label']} {item['venue']}:{item['contract_id']} p={p:.3f}")
        return written
