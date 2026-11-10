"""
calibration_engine/analysis/analyzer.py
Domain breakdown, overconfidence flags, and edge drift detection.
Operates purely on resolved prediction records.
"""
from __future__ import annotations
import numpy as np
import sqlite3
from dataclasses import dataclass
from typing import Optional
from ..scoring.metrics import (
    brier_score, log_score, expected_calibration_error,
    murphy_decompose, overconfidence_index, edge_stats,
    reliability_diagram,
)


@dataclass
class DomainReport:
    domain:           str
    n:                int
    brier:            float
    log_score:        float
    ece:              float
    overconfidence:   float
    directional_acc:  float
    mean_edge:        float
    bias:             float
    resolution:       float
    flag:             str          # 'OK' | 'OVERCONFIDENT' | 'UNDERCONFIDENT' | 'LOW_EDGE' | 'THIN'


@dataclass
class EdgeDriftReport:
    domain:           str
    window_30d:       float        # mean abs edge last 30 days
    window_90d:       float        # mean abs edge last 90 days
    drift_direction:  str          # 'INCREASING' | 'DECREASING' | 'STABLE'
    alert:            bool


def analyse_domain(rows: list[sqlite3.Row]) -> DomainReport:
    """Compute full report for a single domain from resolved rows."""
    if len(rows) < 5:
        return DomainReport(
            domain=rows[0]["event_type"] if rows else "unknown",
            n=len(rows), brier=0.0, log_score=0.0, ece=0.0,
            overconfidence=0.0, directional_acc=0.0, mean_edge=0.0,
            bias=0.0, resolution=0.0, flag="THIN"
        )

    from ..store.db import resolved_arrays
    p_s, p_m, y = resolved_arrays(rows)

    murphy   = murphy_decompose(p_s, y)
    edges    = edge_stats(p_s, p_m, y)
    oc       = overconfidence_index(p_s, y)

    flag = "OK"
    if len(rows) < 15:
        flag = "THIN"
    elif abs(oc) > 0.08:
        flag = "OVERCONFIDENT" if oc > 0 else "UNDERCONFIDENT"
    elif abs(edges["mean_edge"]) < 0.02:
        flag = "LOW_EDGE"

    return DomainReport(
        domain          = rows[0]["event_type"],
        n               = len(rows),
        brier           = round(brier_score(p_s, y), 4),
        log_score       = round(log_score(p_s, y), 4),
        ece             = round(expected_calibration_error(p_s, y), 4),
        overconfidence  = round(oc, 4),
        directional_acc = round(edges["directional_accuracy"], 4),
        mean_edge       = round(edges["mean_edge"], 4),
        bias            = round(murphy.reliability, 6),
        resolution      = round(murphy.resolution, 6),
        flag            = flag,
    )


def full_domain_breakdown(conn: sqlite3.Connection) -> list[DomainReport]:
    """Returns a DomainReport for every event_type in the resolved view."""
    domains = [
        r["event_type"]
        for r in conn.execute("SELECT DISTINCT event_type FROM resolved").fetchall()
    ]
    reports = []
    for d in sorted(domains):
        rows = conn.execute(
            "SELECT * FROM resolved WHERE event_type = ?", (d,)
        ).fetchall()
        reports.append(analyse_domain(rows))
    return sorted(reports, key=lambda r: r.brier)


def detect_edge_drift(
    conn: sqlite3.Connection,
    domain: Optional[str] = None,
    alert_threshold: float = 0.15,
) -> list[EdgeDriftReport]:
    """
    Compares mean abs edge over last 30 days vs last 90 days.
    Flags domains where edge is decaying (competitors catching up to signals).
    """
    q_base = """
        SELECT p_sable, p_market, outcome, t_forecast, event_type
        FROM resolved
        WHERE p_market IS NOT NULL
        {domain_filter}
        ORDER BY t_forecast DESC
    """
    domain_filter = f"AND event_type = '{domain}'" if domain else ""
    rows = conn.execute(q_base.format(domain_filter=domain_filter)).fetchall()

    if not rows:
        return []

    from datetime import datetime, timezone, timedelta
    now    = datetime.now(timezone.utc)
    cutoff_30 = (now - timedelta(days=30)).isoformat()
    cutoff_90 = (now - timedelta(days=90)).isoformat()

    domains = set(r["event_type"] for r in rows)
    reports = []

    for d in domains:
        d_rows = [r for r in rows if r["event_type"] == d]
        r30 = [r for r in d_rows if r["t_forecast"] >= cutoff_30]
        r90 = [r for r in d_rows if r["t_forecast"] >= cutoff_90]

        def mean_abs_edge(rs):
            if not rs:
                return 0.0
            return float(np.mean([
                abs((r["p_sable"] or 0.5) - (r["p_market"] or 0.5))
                for r in rs
            ]))

        w30 = mean_abs_edge(r30)
        w90 = mean_abs_edge(r90)

        if w90 == 0:
            direction = "STABLE"
        elif w30 > w90 * 1.1:
            direction = "INCREASING"
        elif w30 < w90 * 0.85:
            direction = "DECREASING"
        else:
            direction = "STABLE"

        reports.append(EdgeDriftReport(
            domain          = d,
            window_30d      = round(w30, 4),
            window_90d      = round(w90, 4),
            drift_direction = direction,
            alert           = direction == "DECREASING" and w30 < alert_threshold,
        ))

    return sorted(reports, key=lambda r: r.window_30d, reverse=True)
