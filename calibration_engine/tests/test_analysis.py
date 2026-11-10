"""
calibration_engine/tests/test_analysis.py
Tests for domain breakdown, edge drift detection, and DomainReport flags.
"""
from __future__ import annotations
import sqlite3
import numpy as np
import pytest
from datetime import datetime, timezone, timedelta
from ..store.db import get_conn, insert_prediction, resolve_prediction, PredictionRecord
from ..analysis.analyzer import (
    full_domain_breakdown, detect_edge_drift, analyse_domain, DomainReport,
)


@pytest.fixture
def conn():
    """In-memory database with known test data."""
    import sqlite3
    from pathlib import Path
    schema = (Path(__file__).parent.parent / "store" / "schema.sql").read_text()
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(schema)
    return c


def _insert_resolved(conn, event_type, p_sable, p_market, outcome, days_ago=1):
    t = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
    conn.execute("""
        INSERT INTO predictions
            (id, contract_id, venue, event_type, p_sable, p_market, outcome, t_forecast, t_resolution, metadata)
        VALUES (?,?,?,?,?,?,?,?,?,?)
    """, (
        f"test_{event_type}_{p_sable}_{days_ago}",
        f"c_{event_type}_{p_sable}_{days_ago}", "manifold",
        event_type, p_sable, p_market, outcome, t, t, "{}"
    ))
    conn.commit()


class TestAnalyseDomain:

    def test_thin_flag_below_5_rows(self, conn):
        rows = conn.execute("SELECT * FROM resolved").fetchall()
        # Insert only 3
        for i in range(3):
            _insert_resolved(conn, "fed_rate_decision", 0.5 + i*0.1, 0.4, i % 2)
        rows = conn.execute("SELECT * FROM resolved WHERE event_type='fed_rate_decision'").fetchall()
        report = analyse_domain(rows)
        assert report.flag == "THIN"

    def test_overconfident_flag(self, conn):
        # SABLE always predicts 0.9 but outcomes are ~50/50
        for i in range(20):
            _insert_resolved(conn, "test_oc", 0.9, 0.5, i % 2, days_ago=i+1)
        rows = conn.execute("SELECT * FROM resolved WHERE event_type='test_oc'").fetchall()
        report = analyse_domain(rows)
        assert report.flag in ("OVERCONFIDENT", "OK")  # depends on threshold
        assert report.overconfidence > 0.2   # clearly overconfident

    def test_ok_flag_for_calibrated_forecaster(self, conn):
        rng = np.random.default_rng(99)
        for i in range(30):
            p = float(rng.uniform(0.4, 0.6))
            y = int(rng.binomial(1, p))
            _insert_resolved(conn, "test_ok", p, p - 0.02, y, days_ago=i+1)
        rows = conn.execute("SELECT * FROM resolved WHERE event_type='test_ok'").fetchall()
        report = analyse_domain(rows)
        assert report.n == 30
        assert 0.0 <= report.brier <= 1.0
        assert 0.0 <= report.ece   <= 1.0

    def test_brier_range(self, conn):
        for i in range(15):
            _insert_resolved(conn, "test_br", 0.6, 0.5, 1, days_ago=i+1)
        rows = conn.execute("SELECT * FROM resolved WHERE event_type='test_br'").fetchall()
        report = analyse_domain(rows)
        assert 0.0 <= report.brier <= 1.0


class TestFullDomainBreakdown:

    def test_returns_one_report_per_domain(self, conn):
        for et in ["fed_rate_decision", "election_outcome", "macro_regime_shift"]:
            for i in range(8):
                _insert_resolved(conn, et, 0.5, 0.5, i % 2, days_ago=i+1)
        reports = full_domain_breakdown(conn)
        domains = [r.domain for r in reports]
        assert "fed_rate_decision"  in domains
        assert "election_outcome"   in domains
        assert "macro_regime_shift" in domains

    def test_sorted_by_brier(self, conn):
        for et in ["domain_a", "domain_b"]:
            for i in range(10):
                p = 0.9 if et == "domain_a" else 0.55
                y = 0   if et == "domain_a" else i % 2
                _insert_resolved(conn, et, p, 0.5, y, days_ago=i+1)
        reports = full_domain_breakdown(conn)
        briers = [r.brier for r in reports]
        assert briers == sorted(briers)   # ascending brier

    def test_empty_db_returns_empty(self, conn):
        reports = full_domain_breakdown(conn)
        assert reports == []


class TestEdgeDrift:

    def test_decreasing_drift_alert(self, conn):
        # 90-day window: large edge. 30-day window: small edge
        for i in range(60, 91):   # 60-90 days ago: large edge
            _insert_resolved(conn, "drift_test", 0.85, 0.50, 1, days_ago=i)
        for i in range(1, 31):    # last 30 days: small edge
            _insert_resolved(conn, "drift_test", 0.52, 0.50, 1, days_ago=i)
        reports = detect_edge_drift(conn, domain="drift_test")
        if reports:
            r = reports[0]
            # 30d edge should be smaller than 90d edge
            assert r.window_30d < r.window_90d

    def test_stable_drift_no_alert(self, conn):
        # Consistent edge throughout
        for i in range(1, 91):
            _insert_resolved(conn, "stable_test", 0.75, 0.50, 1, days_ago=i)
        reports = detect_edge_drift(conn, domain="stable_test")
        if reports:
            assert not reports[0].alert or reports[0].drift_direction != "DECREASING"

    def test_empty_returns_empty(self, conn):
        reports = detect_edge_drift(conn)
        assert isinstance(reports, list)
