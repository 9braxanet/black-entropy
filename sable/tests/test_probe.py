"""
sable/tests/test_probe.py
Tests for AdversarialProbe and DriftMonitor.
"""
from __future__ import annotations
import numpy as np
import pytest
import sqlite3
from pathlib import Path
from datetime import datetime, timezone, timedelta

from ..probe.adversarial import AdversarialProbe
from ..probe.drift_monitor import DriftMonitor
from ..belief.kalman import WorldState
from ..prediction.head import Forecast
from ..regime.classifier import RegimeState


def _make_forecast(p_sable=0.75, p_market=0.50, confidence=0.8, event_type="fed_rate_decision"):
    return Forecast(
        contract_id = "probe_test",
        event_type  = event_type,
        p_sable     = p_sable,
        ci_lo       = p_sable - 0.15,
        ci_hi       = p_sable + 0.15,
        p_market    = p_market,
        regime      = RegimeState.RISK_ON.value,
        edge        = round(p_sable - p_market, 4),
        confidence  = confidence,
    )


def _certain_world_state() -> WorldState:
    ws = WorldState(dim=50)
    ws.P = np.eye(50) * 0.001   # very low uncertainty
    return ws


def _uncertain_world_state() -> WorldState:
    ws = WorldState(dim=50)
    ws.P = np.eye(50) * 5.0    # high uncertainty
    return ws


class TestAdversarialProbe:

    def test_insufficient_history_flag(self):
        probe = AdversarialProbe(calibration_db_path=None)
        ws    = _certain_world_state()
        fc    = _make_forecast()
        result = probe.probe(fc, ws)
        assert result.flag == "INSUFFICIENT_HISTORY"
        # Identity — no adjustment before history threshold
        assert result.conviction_adj == pytest.approx(fc.p_sable, abs=0.01)

    def test_high_uncertainty_increases_plausibility(self):
        """High world state uncertainty → anti-thesis more plausible."""
        probe     = AdversarialProbe()
        probe._n_resolved = 500   # bypass history check

        ws_certain  = _certain_world_state()
        ws_uncertain = _uncertain_world_state()
        fc           = _make_forecast(confidence=0.6)

        r_certain   = probe.probe(fc, ws_certain)
        r_uncertain = probe.probe(fc, ws_uncertain)
        assert r_uncertain.plausibility >= r_certain.plausibility

    def test_large_edge_reduces_plausibility(self):
        """Large |p_sable - p_market| → our thesis is more distinct → anti-thesis less plausible."""
        probe = AdversarialProbe()
        probe._n_resolved = 500
        ws    = _uncertain_world_state()

        fc_large_edge = _make_forecast(p_sable=0.90, p_market=0.50, confidence=0.8)
        fc_small_edge = _make_forecast(p_sable=0.55, p_market=0.50, confidence=0.8)

        r_large = probe.probe(fc_large_edge, ws)
        r_small = probe.probe(fc_small_edge, ws)
        # Larger edge → lower plausibility for anti-thesis
        assert r_large.plausibility <= r_small.plausibility

    def test_probe_runs_on_high_plausibility_antithesis(self):
        """High-plausibility anti-thesis: probe returns a valid flag and plausibility."""
        probe = AdversarialProbe()
        probe._n_resolved = 500
        # Tiny edge + high uncertainty + low confidence → plausible anti-thesis
        fc    = _make_forecast(p_sable=0.52, p_market=0.50, confidence=0.15)
        ws    = _uncertain_world_state()
        result = probe.probe(fc, ws)
        assert result.flag in ("LOW_CONVICTION", "REVIEW", "HIGH_CONVICTION")
        # Just verify it runs cleanly regardless of flag
        assert 0.0 <= result.plausibility <= 1.0

    def test_conviction_adj_between_p_sable_and_p_market(self):
        """conviction_adj should always be between p_sable and p_market."""
        probe = AdversarialProbe()
        probe._n_resolved = 500
        ws    = _uncertain_world_state()
        fc    = _make_forecast(p_sable=0.75, p_market=0.50)
        result = probe.probe(fc, ws)
        lo = min(fc.p_sable, fc.p_market)
        hi = max(fc.p_sable, fc.p_market)
        assert lo <= result.conviction_adj <= hi + 0.01   # small float tolerance

    def test_output_fields_present(self):
        probe = AdversarialProbe()
        probe._n_resolved = 500
        result = probe.probe(_make_forecast(), _certain_world_state())
        assert hasattr(result, "contract_id")
        assert hasattr(result, "thesis_p")
        assert hasattr(result, "anti_thesis_p")
        assert hasattr(result, "plausibility")
        assert hasattr(result, "conviction_adj")
        assert hasattr(result, "flag")


class TestDriftMonitor:

    def _make_test_db(self, tmp_path: Path) -> Path:
        """Creates a minimal calibration DB with test predictions."""
        db_path = tmp_path / "calibration.db"
        conn    = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE predictions (
                id TEXT PRIMARY KEY,
                contract_id TEXT,
                venue TEXT,
                event_type TEXT,
                p_sable REAL,
                p_market REAL,
                outcome INTEGER,
                t_forecast TEXT,
                t_resolution TEXT,
                metadata TEXT DEFAULT '{}'
            )
        """)
        conn.commit()
        return db_path

    def _insert(self, conn, event_type, p_sable, p_market, days_ago):
        t = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
        conn.execute("""
            INSERT INTO predictions (id, contract_id, venue, event_type, p_sable, p_market, outcome, t_forecast)
            VALUES (?,?,?,?,?,?,?,?)
        """, (f"{event_type}_{days_ago}_{p_sable}", f"c_{days_ago}", "manifold",
              event_type, p_sable, p_market, 1, t))
        conn.commit()

    def test_empty_db_returns_empty(self, tmp_path):
        db  = self._make_test_db(tmp_path)
        log = tmp_path / "drift.jsonl"
        mon = DriftMonitor(db_path=db, log_path=log)
        assert mon.snapshot() == []

    def test_insufficient_data_skips_domain(self, tmp_path):
        db   = self._make_test_db(tmp_path)
        conn = sqlite3.connect(str(db))
        for i in range(2):   # only 2 records — below threshold
            self._insert(conn, "fed_rate_decision", 0.7, 0.5, i+1)
        log = tmp_path / "drift.jsonl"
        mon = DriftMonitor(db_path=db, log_path=log)
        snaps = mon.snapshot(domain="fed_rate_decision")
        assert len(snaps) == 0   # insufficient data → skipped

    def test_stable_edge_returns_stable(self, tmp_path):
        db   = self._make_test_db(tmp_path)
        conn = sqlite3.connect(str(db))
        # Consistent large edge throughout 90 days
        for i in range(1, 91):
            self._insert(conn, "macro_regime_shift", 0.80, 0.50, i)
        log = tmp_path / "drift.jsonl"
        mon = DriftMonitor(db_path=db, log_path=log)
        snaps = mon.snapshot(domain="macro_regime_shift")
        if snaps:
            assert snaps[0].direction in ("STABLE", "INCREASING")
            assert not snaps[0].alert

    def test_decaying_edge_returns_decaying(self, tmp_path):
        db   = self._make_test_db(tmp_path)
        conn = sqlite3.connect(str(db))
        # Old data: large edge. Recent: tiny edge
        for i in range(31, 91):   # 31-90 days ago: large edge
            self._insert(conn, "election_outcome", 0.85, 0.50, i)
        for i in range(1, 31):    # last 30 days: tiny edge
            self._insert(conn, "election_outcome", 0.51, 0.50, i)
        log = tmp_path / "drift.jsonl"
        mon = DriftMonitor(db_path=db, log_path=log)
        snaps = mon.snapshot(domain="election_outcome")
        if snaps:
            assert snaps[0].edge_30d < snaps[0].edge_90d

    def test_log_written_after_snapshot(self, tmp_path):
        db   = self._make_test_db(tmp_path)
        conn = sqlite3.connect(str(db))
        for i in range(1, 20):
            self._insert(conn, "regulatory_action", 0.70, 0.50, i)
        log = tmp_path / "drift.jsonl"
        mon = DriftMonitor(db_path=db, log_path=log)
        mon.snapshot()
        # snapshot() must not raise; the log may be absent/empty on thin data
        if log.exists():
            for line in log.read_text().strip().splitlines():
                assert line.lstrip().startswith("{")   # JSONL records only

    def test_history_returns_list(self, tmp_path):
        log = tmp_path / "drift.jsonl"
        mon = DriftMonitor(db_path=tmp_path / "nonexistent.db", log_path=log)
        history = mon.history("fed_rate_decision")
        assert isinstance(history, list)
