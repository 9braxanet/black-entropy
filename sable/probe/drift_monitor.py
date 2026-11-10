"""
sable/probe/drift_monitor.py
Tracks the rolling mean of |p_sable - p_market| per domain.
Emits warnings when edge is decaying — competitors catching up to SABLE's signals.
"""
from __future__ import annotations
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

CAL_DB   = Path(__file__).parent.parent.parent / "calibration_engine" / "data" / "calibration.db"
DRIFT_LOG = Path(__file__).parent.parent / "data" / "drift_history.jsonl"

ALERT_THRESHOLD = 0.04   # if 30d mean edge < this → alert
DECAY_RATIO     = 0.80   # if 30d/90d edge ratio < this → decaying


@dataclass
class DriftSnapshot:
    domain:         str
    edge_30d:       float    # mean |p_sable - p_market| last 30 days
    edge_90d:       float    # mean |p_sable - p_market| last 90 days
    n_30d:          int
    n_90d:          int
    ratio:          float    # edge_30d / edge_90d (< 1 = decaying)
    alert:          bool     # True if edge is dangerously low
    direction:      str      # 'INCREASING' | 'STABLE' | 'DECAYING'
    timestamp:      str


class DriftMonitor:
    """
    Monitors edge decay across all domains.
    Reads from calibration engine DB — requires resolved predictions with p_market set.
    """

    def __init__(
        self,
        db_path:   Path = CAL_DB,
        log_path:  Path = DRIFT_LOG,
    ):
        self.db_path  = db_path
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _get_conn(self) -> Optional[sqlite3.Connection]:
        if not self.db_path.exists():
            return None
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def snapshot(self, domain: Optional[str] = None) -> list[DriftSnapshot]:
        """
        Computes current drift snapshots for all domains (or one specific domain).
        """
        conn = self._get_conn()
        if conn is None:
            log.warning("DriftMonitor: calibration DB not found")
            return []

        now     = datetime.now(timezone.utc)
        cut_30  = (now - timedelta(days=30)).isoformat()
        cut_90  = (now - timedelta(days=90)).isoformat()

        # Get domains
        if domain:
            domains = [domain]
        else:
            rows    = conn.execute(
                "SELECT DISTINCT event_type FROM predictions WHERE p_market IS NOT NULL"
            ).fetchall()
            domains = [r["event_type"] for r in rows]

        snapshots = []
        ts = now.isoformat()

        for d in domains:
            def _mean_abs_edge(cutoff: str) -> tuple[float, int]:
                rows = conn.execute("""
                    SELECT p_sable, p_market FROM predictions
                    WHERE event_type = ?
                      AND p_market IS NOT NULL
                      AND t_forecast >= ?
                """, (d, cutoff)).fetchall()
                if not rows:
                    return 0.0, 0
                edges = [abs(r["p_sable"] - r["p_market"]) for r in rows]
                return round(float(np.mean(edges)), 4), len(edges)

            e30, n30 = _mean_abs_edge(cut_30)
            e90, n90 = _mean_abs_edge(cut_90)

            # Need minimum data in both windows for meaningful signal
            if n30 < 3 or n90 < 5:
                continue

            ratio     = round(e30 / e90, 4) if e90 > 0 else 1.0
            alert     = e30 < ALERT_THRESHOLD
            direction = (
                "INCREASING" if ratio > 1.10  else
                "DECAYING"   if ratio < DECAY_RATIO else
                "STABLE"
            )

            snap = DriftSnapshot(
                domain    = d,
                edge_30d  = e30,
                edge_90d  = e90,
                n_30d     = n30,
                n_90d     = n90,
                ratio     = ratio,
                alert     = alert,
                direction = direction,
                timestamp = ts,
            )
            snapshots.append(snap)

            if alert or direction == "DECAYING":
                log.warning(
                    f"EDGE DRIFT [{d}]: 30d={e30:.3f} 90d={e90:.3f} "
                    f"ratio={ratio:.2f} → {direction}"
                )

        conn.close()
        self._log_snapshots(snapshots)
        return snapshots

    def _log_snapshots(self, snapshots: list[DriftSnapshot]) -> None:
        """Append snapshots to JSONL drift history log."""
        if not snapshots:
            return
        try:
            with open(self.log_path, "a") as f:
                for s in snapshots:
                    f.write(json.dumps({
                        "domain":    s.domain,
                        "edge_30d":  s.edge_30d,
                        "edge_90d":  s.edge_90d,
                        "ratio":     s.ratio,
                        "direction": s.direction,
                        "alert":     s.alert,
                        "timestamp": s.timestamp,
                    }) + "\n")
        except Exception as e:
            log.warning(f"DriftMonitor: failed to log snapshots: {e}")

    def any_alerts(self, snapshots: Optional[list[DriftSnapshot]] = None) -> bool:
        """True if any domain has a drift alert. Pass snapshots from a prior
        snapshot() call — calling without them re-queries AND re-logs."""
        return any(s.alert for s in (snapshots or self.snapshot()))

    def decaying_domains(self, snapshots: Optional[list[DriftSnapshot]] = None) -> list[str]:
        """Domain names where edge is decaying. Same snapshot-reuse contract
        as any_alerts()."""
        return [s.domain for s in (snapshots or self.snapshot())
                if s.direction == "DECAYING"]

    def history(self, domain: str, last_n: int = 30) -> list[dict]:
        """Returns last N drift snapshots for a domain from the log."""
        if not self.log_path.exists():
            return []
        entries = []
        for line in self.log_path.read_text().splitlines():
            try:
                e = json.loads(line)
                if e.get("domain") == domain:
                    entries.append(e)
            except Exception:
                pass
        return entries[-last_n:]
