"""
calibration_engine/tests/test_credibility.py
Tests for the fast-credibility protocol: WIS, CLV, ESS, the e-value
ticker, snapshot scheduling, and the combined report.
Run: pytest calibration_engine/tests/test_credibility.py -v
"""
import numpy as np
import pytest

from ..scoring.metrics import (
    pinball_loss, weighted_interval_score, clv_stats, effective_sample_size,
)
from ..scoring.sequential import EValueTicker, TickerBook
from ..store.db import (
    get_conn, insert_prediction, PredictionRecord,
    insert_price_snapshot, fetch_clv_pairs,
    insert_quantile_forecast, resolve_quantile_forecast,
    fetch_resolved_quantile, QuantileForecastRecord,
)


# ── WIS / pinball ─────────────────────────────────────────────────────────────

class TestIntervalScores:
    def test_pinball_perfect(self):
        assert pinball_loss(0.5, 100.0, 100.0) == pytest.approx(0.0)

    def test_pinball_asymmetry(self):
        # For q=0.9, under-prediction must hurt more than over-prediction
        under = pinball_loss(0.9, 90.0, 100.0)
        over  = pinball_loss(0.9, 110.0, 100.0)
        assert under > over

    def test_wis_perfect_forecast(self):
        q = {0.05: 100.0, 0.25: 100.0, 0.5: 100.0, 0.75: 100.0, 0.95: 100.0}
        assert weighted_interval_score(q, 100.0) == pytest.approx(0.0)

    def test_wis_sharper_wins_when_centred(self):
        wide  = {0.05: 60.0, 0.5: 100.0, 0.95: 140.0}
        sharp = {0.05: 90.0, 0.5: 100.0, 0.95: 110.0}
        assert weighted_interval_score(sharp, 100.0) < weighted_interval_score(wide, 100.0)

    def test_wis_penalises_miss(self):
        centred = {0.05: 90.0, 0.5: 100.0, 0.95: 110.0}
        biased  = {0.05: 120.0, 0.5: 130.0, 0.95: 140.0}
        assert weighted_interval_score(centred, 100.0) < weighted_interval_score(biased, 100.0)

    def test_wis_rejects_empty(self):
        with pytest.raises(ValueError):
            weighted_interval_score({}, 1.0)


# ── CLV ───────────────────────────────────────────────────────────────────────

class TestCLV:
    def test_market_moves_toward_us(self):
        p_sable = np.array([0.70, 0.30, 0.80, 0.20])
        p_open  = np.array([0.50, 0.50, 0.60, 0.40])
        p_later = np.array([0.60, 0.40, 0.70, 0.30])   # all toward forecast
        s = clv_stats(p_sable, p_open, p_later)
        assert s["win_rate"] == 1.0
        assert s["mean_clv_logodds"] > 0
        assert s["sign_test_p"] < 0.10

    def test_market_moves_against_us(self):
        p_sable = np.array([0.70, 0.30, 0.80, 0.20])
        p_open  = np.array([0.50, 0.50, 0.60, 0.40])
        p_later = np.array([0.40, 0.60, 0.50, 0.50])   # all away from forecast
        s = clv_stats(p_sable, p_open, p_later)
        assert s["win_rate"] == 0.0
        assert s["mean_clv_logodds"] < 0

    def test_no_edge_forecasts_excluded(self):
        p_sable = np.array([0.50, 0.50])
        p_open  = np.array([0.50, 0.50])
        p_later = np.array([0.60, 0.40])
        s = clv_stats(p_sable, p_open, p_later)
        assert s["n"] == 0

    def test_static_market_not_counted_as_win(self):
        p_sable = np.array([0.70])
        p_open  = np.array([0.50])
        p_later = np.array([0.50])
        s = clv_stats(p_sable, p_open, p_later)
        assert s["n"] == 1
        assert s["n_market_moved"] == 0
        assert s["win_rate"] is None


# ── Effective sample size ─────────────────────────────────────────────────────

class TestESS:
    def test_iid_ess_near_n(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=400)
        assert effective_sample_size(x) > 300

    def test_autocorrelated_ess_much_smaller(self):
        rng = np.random.default_rng(7)
        n, rho = 400, 0.9
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + rng.normal()
        ess = effective_sample_size(x)
        assert ess < n / 4

    def test_constant_series(self):
        assert effective_sample_size(np.ones(50)) == 50.0


# ── E-value ticker ────────────────────────────────────────────────────────────

class TestEValueTicker:
    def test_skilled_forecaster_accumulates_evidence(self):
        # We know the true p; benchmark is stuck at 0.5.
        rng = np.random.default_rng(11)
        t = EValueTicker()
        for _ in range(150):
            p_true = rng.uniform(0.1, 0.9)
            y = int(rng.random() < p_true)
            t.update(p_true, 0.5, y)
        assert t.anytime_p < 0.05
        assert t.evidence_odds > 20

    def test_ville_false_positive_control(self):
        # Null: benchmark IS the truth; our forecast is a noisy distortion.
        # P(anytime_p ever < 0.05) must be ≤ 0.05. 300 sims → expect ~15,
        # allow slack to 27 (binomial 3σ).
        rng = np.random.default_rng(23)
        false_positives = 0
        for _ in range(300):
            t = EValueTicker()
            for _ in range(60):
                p_true = rng.uniform(0.2, 0.8)
                noisy  = float(np.clip(p_true + rng.normal(0, 0.1), 0.01, 0.99))
                y = int(rng.random() < p_true)
                t.update(noisy, p_true, y)
            if t.anytime_p < 0.05:
                false_positives += 1
        assert false_positives <= 27

    def test_e_value_martingale_mean_near_one_under_null(self):
        rng = np.random.default_rng(5)
        finals = []
        for _ in range(400):
            t = EValueTicker()
            for _ in range(20):
                p_true = rng.uniform(0.2, 0.8)
                y = int(rng.random() < p_true)
                noisy = float(np.clip(p_true + rng.normal(0, 0.05), 0.01, 0.99))
                t.update(noisy, p_true, y)
            finals.append(t.e_value)
        assert np.mean(finals) == pytest.approx(1.0, abs=0.35)

    def test_hedge_dampens_single_disaster(self):
        raw    = EValueTicker(hedge=0.0)
        hedged = EValueTicker(hedge=0.3)
        raw.update(0.99, 0.5, 0)      # confidently wrong
        hedged.update(0.99, 0.5, 0)
        assert hedged.log_e > raw.log_e

    def test_rejects_bad_outcome(self):
        with pytest.raises(ValueError):
            EValueTicker().update(0.6, 0.5, 2)

    def test_book_domains_and_dict_roundtrip(self):
        book = TickerBook()
        book.record(0.8, 0.5, 1, domain="chokepoint.hormuz")
        book.record(0.3, 0.5, 0, domain="port.rotterdam")
        assert book.overall.n == 2
        assert set(book.domains) == {"chokepoint.hormuz", "port.rotterdam"}
        restored = EValueTicker.from_dict(book.overall.to_dict())
        assert restored.log_e == pytest.approx(book.overall.log_e)

    def test_invalid_hedge_rejected_at_construction(self):
        with pytest.raises(ValueError):
            EValueTicker(hedge=1.0)


# ── Snapshot scheduling + DB round-trips ─────────────────────────────────────

class TestSnapshots:
    def _insert(self, conn, t_forecast, p_market=0.5):
        rec = PredictionRecord(
            contract_id="mkt_1", venue="manifold", event_type="chokepoint.hormuz",
            p_sable=0.7, p_market=p_market, t_forecast=t_forecast,
        )
        insert_prediction(conn, rec)
        return rec.id

    def test_due_after_48h_not_7d(self, conn, monkeypatch):
        from datetime import datetime, timedelta, timezone
        from ..ingest.price_snapshots import SnapshotWatcher
        t0 = datetime.now(timezone.utc) - timedelta(days=3)
        pid = self._insert(conn, t0.isoformat())

        w = SnapshotWatcher(conn)
        due = w.due_snapshots()
        assert [d["label"] for d in due if d["prediction_id"] == pid] == ["t+48h"]

    def test_snapshot_writes_and_is_idempotent(self, conn, monkeypatch):
        from datetime import datetime, timedelta, timezone
        from ..ingest import price_snapshots as ps
        t0 = datetime.now(timezone.utc) - timedelta(days=10)
        pid = self._insert(conn, t0.isoformat())

        monkeypatch.setattr(
            ps, "fetch_manifold_market",
            lambda cid: {"p_market": 0.62},
        )
        monkeypatch.setattr(ps.time, "sleep", lambda s: None)
        w = ps.SnapshotWatcher(conn)

        first  = w.snapshot()
        second = w.snapshot()
        assert {x["label"] for x in first} == {"t+48h", "t+7d"}
        assert second == []

        pairs = fetch_clv_pairs(conn, label="t+48h")
        assert len(pairs) == 1
        assert pairs[0]["p_market_later"] == pytest.approx(0.62)

    def test_no_market_price_means_no_snapshot(self, conn):
        from datetime import datetime, timedelta, timezone
        from ..ingest.price_snapshots import SnapshotWatcher
        t0 = datetime.now(timezone.utc) - timedelta(days=3)
        rec = PredictionRecord(
            contract_id="mkt_2", venue="manifold", event_type="x",
            p_sable=0.7, p_market=None, t_forecast=t0.isoformat(),
        )
        insert_prediction(conn, rec)
        assert SnapshotWatcher(conn).due_snapshots() == []

    def test_unique_constraint(self, conn):
        from datetime import datetime, timezone
        pid = self._insert(conn, datetime.now(timezone.utc).isoformat())
        assert insert_price_snapshot(conn, pid, "t+48h", 0.6) is True
        assert insert_price_snapshot(conn, pid, "t+48h", 0.7) is False


class TestSignalArchive:
    def test_archive_and_fetch_roundtrip(self, conn):
        from ..store.db import archive_signals, fetch_signal_history
        rows = [
            {"name": "vix", "raw_value": 22.1, "norm_value": 0.17,
             "confidence": 0.9, "source": "FRED", "source_grade": "A",
             "payload_hash": "abc123", "qc_action": "ACCEPT"},
            {"name": "equity_bond_corr", "raw_value": -0.4, "norm_value": 0.3,
             "confidence": 0.85, "source": "yfinance", "source_grade": "B",
             "payload_hash": "def456", "qc_action": "INFLATE"},
        ]
        assert archive_signals(conn, "2026-07-17T06:00:00+00:00", rows) == 2
        hist = fetch_signal_history(conn, name="vix")
        assert len(hist) == 1
        assert hist[0]["qc_action"] == "ACCEPT"
        assert hist[0]["payload_hash"] == "abc123"
        assert len(fetch_signal_history(conn)) == 2

    def test_empty_archive_noop(self, conn):
        from ..store.db import archive_signals
        assert archive_signals(conn, "2026-07-17T06:00:00+00:00", []) == 0

    def test_world_state_vec_persists_with_forecast(self, conn):
        vec = [0.5] * 50
        rec = PredictionRecord(
            contract_id="ws1", venue="manifold", event_type="chokepoint.hormuz",
            p_sable=0.6, world_state_vec=vec,
        )
        insert_prediction(conn, rec)
        import json as _json
        row = conn.execute(
            "SELECT world_state_vec FROM predictions WHERE contract_id='ws1'"
        ).fetchone()
        assert _json.loads(row["world_state_vec"]) == vec


class TestQuantileForecasts:
    def test_insert_resolve_score(self, conn):
        rec = QuantileForecastRecord(
            target_id="ais.hormuz.transits_weekly",
            quantiles={0.05: 80.0, 0.5: 100.0, 0.95: 130.0},
            horizon_days=7,
            t_target="2026-07-17",
        )
        fid = insert_quantile_forecast(conn, rec)
        wis = resolve_quantile_forecast(conn, fid, observed=104.0)
        assert wis is not None and wis > 0

        rows = fetch_resolved_quantile(conn, target_id="ais.hormuz.transits_weekly")
        assert len(rows) == 1
        assert rows[0]["wis"] == pytest.approx(wis)

    def test_double_resolve_blocked(self, conn):
        rec = QuantileForecastRecord(
            target_id="t", quantiles={0.5: 10.0}, horizon_days=7, t_target="2026-07-17",
        )
        fid = insert_quantile_forecast(conn, rec)
        assert resolve_quantile_forecast(conn, fid, 12.0) is not None
        assert resolve_quantile_forecast(conn, fid, 99.0) is None


# ── Combined report ──────────────────────────────────────────────────────────

class TestCredibilityReport:
    def test_report_shape_and_ticker(self, conn):
        from datetime import datetime, timedelta, timezone
        from ..store.db import resolve_prediction
        from ..analysis.credibility import credibility_report

        rng = np.random.default_rng(3)
        t0 = datetime.now(timezone.utc) - timedelta(days=30)
        for i in range(40):
            p_true = float(rng.uniform(0.15, 0.85))
            rec = PredictionRecord(
                contract_id=f"c{i}", venue="manifold",
                event_type="chokepoint.hormuz",
                p_sable=p_true,
                p_market=float(np.clip(p_true + rng.normal(0, 0.15), 0.05, 0.95)),
                t_forecast=(t0 + timedelta(hours=i)).isoformat(),
            )
            insert_prediction(conn, rec)
            resolve_prediction(conn, f"c{i}", int(rng.random() < p_true))

        report = credibility_report(conn)
        assert report["binary"]["n"] == 40
        assert 0 <= report["binary"]["ece"] <= 1
        assert report["binary"]["n_effective"] <= 40
        assert report["evidence_ticker"]["overall"]["n"] == 40
        assert "chokepoint.hormuz" in report["evidence_ticker"]["domains"]
        assert report["clv"] == {}   # no snapshots captured yet
