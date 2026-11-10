"""
calibration_engine/analysis/credibility.py
The credibility protocol in one call: everything a skeptical buyer would
ask for, computed from the DB, with ESS-adjusted honesty built in.

    report = credibility_report(conn)

Combines:
  - outcome-based scores (Brier, ECE, log score) on resolved binaries
  - closing line value per snapshot label (resolution-free skill)
  - WIS on resolved continuous targets, per target
  - the anytime-valid e-value ticker (rebuilt from resolution history)
  - effective sample sizes, published next to nominal n
"""
from __future__ import annotations
import json
import numpy as np
from typing import Optional

from ..store.db import (
    fetch_resolved, fetch_clv_pairs, fetch_resolved_quantile, resolved_arrays,
)
from ..scoring.metrics import (
    brier_score, log_score, expected_calibration_error,
    clv_stats, effective_sample_size,
)
from ..scoring.sequential import TickerBook


def credibility_report(conn, hedge: float = 0.0) -> dict:
    report: dict = {}

    # ── Outcome-based scores on resolved binaries ────────────────────────────
    rows = fetch_resolved(conn)
    if rows:
        p, _, y = resolved_arrays(rows)
        report["binary"] = {
            "n":         len(rows),
            "n_effective": round(effective_sample_size(
                (p - y) ** 2), 1),
            "brier":     round(brier_score(p, y), 4),
            "log_score": round(log_score(p, y), 4),
            "ece":       round(expected_calibration_error(p, y), 4),
        }
    else:
        report["binary"] = {"n": 0}

    # ── Closing line value, per snapshot label ───────────────────────────────
    # Labels come from what was actually captured, not from ingest policy —
    # a schedule change can never silently vanish from this report.
    report["clv"] = {}
    labels = [r["label"] for r in conn.execute(
        "SELECT DISTINCT label FROM price_snapshots ORDER BY label"
    ).fetchall()]
    for label in labels:
        pairs = fetch_clv_pairs(conn, label=label)
        report["clv"][label] = clv_stats(
            np.array([r["p_sable"]         for r in pairs], dtype=float),
            np.array([r["p_market_open"]   for r in pairs], dtype=float),
            np.array([r["p_market_later"]  for r in pairs], dtype=float),
        )

    # ── Continuous targets (WIS) ─────────────────────────────────────────────
    qrows = fetch_resolved_quantile(conn)
    by_target: dict[str, list[float]] = {}
    for r in qrows:
        by_target.setdefault(r["target_id"], []).append(r["wis"])
    report["continuous"] = {
        target: {
            "n":           len(scores),
            "n_effective": round(effective_sample_size(np.array(scores)), 1),
            "mean_wis":    round(float(np.mean(scores)), 4),
        }
        for target, scores in sorted(by_target.items())
    }

    # ── Anytime-valid evidence ticker ────────────────────────────────────────
    # Rebuilt from history in resolution order: benchmark = market price at
    # forecast time. Forecasts without a market benchmark are excluded (a
    # pre-registered base-rate benchmark can widen coverage later).
    book = TickerBook(hedge=hedge)
    for r in sorted(rows, key=lambda r: r["t_resolution"] or ""):
        if r["p_market"] is None:
            continue
        book.record(r["p_sable"], r["p_market"], int(r["outcome"]),
                    domain=r["event_type"])
    report["evidence_ticker"] = book.report()

    return report


def print_report(conn) -> None:
    print(json.dumps(credibility_report(conn), indent=2))
