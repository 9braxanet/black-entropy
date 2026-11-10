"""
sable/tests/test_sable_core.py
Unit tests for SABLE belief state, prediction, and decision modules.
Run: pytest sable/tests/ -v
"""
import numpy as np
import pytest
from ..belief.kalman import KalmanBeliefUpdater, WorldState, SIGNAL_INDEX
from ..decision.engine import kelly_fraction, market_odds, DecisionEngine
from ..prediction.head import PredictionHead, Forecast
from ..regime.classifier import RegimeClassifier, RegimeState


# ── Kalman filter tests ───────────────────────────────────────────────────────

class TestKalmanFilter:

    def test_uncertainty_decreases_with_repeated_observations(self):
        ws      = WorldState(dim=50)
        updater = KalmanBeliefUpdater(dim=50, process_noise=0.001)
        initial_uncertainty = ws.uncertainty()

        for _ in range(20):
            ws = updater.update_scalar(ws, 0.6, idx=0, noise_var=0.05)

        assert ws.uncertainty() < initial_uncertainty

    def test_mean_converges_toward_observations(self):
        ws      = WorldState(dim=50)
        updater = KalmanBeliefUpdater(dim=50, process_noise=0.001)
        for _ in range(50):
            ws = updater.update_scalar(ws, 0.8, idx=2, noise_var=0.02)
        assert abs(ws.x[2] - 0.8) < 0.05

    def test_predict_increases_uncertainty(self):
        ws      = WorldState(dim=50)
        updater = KalmanBeliefUpdater(dim=50, process_noise=0.05)
        for _ in range(10):
            ws = updater.update_scalar(ws, 0.5, idx=0, noise_var=0.05)
        u_before = ws.uncertainty()
        ws = updater.predict(ws)
        assert ws.uncertainty() >= u_before

    def test_serialise_roundtrip(self):
        ws = WorldState(dim=50)
        ws.x[5] = 0.72
        ws.n_updates = 42
        d   = ws.to_dict()
        ws2 = WorldState.from_dict(d)
        assert ws2.n_updates == 42
        assert abs(ws2.x[5] - 0.72) < 1e-6


# ── Kelly calculator tests ────────────────────────────────────────────────────

class TestKelly:

    def test_zero_edge_returns_zero(self):
        # p=0.5, b=1 → f* = (0.5*1 - 0.5)/1 = 0
        assert kelly_fraction(0.5, 0.5, 1.0) == pytest.approx(0.0)

    def test_positive_edge_positive_stake(self):
        # p=0.7, b=1 → f* = (0.7 - 0.3)/1 = 0.4; fractional = 0.1
        f = kelly_fraction(0.7, 0.3, 1.0, fraction=0.25)
        assert f > 0.0
        assert f < 0.4    # always less than full Kelly

    def test_negative_edge_returns_zero(self):
        f = kelly_fraction(0.3, 0.7, 1.0)
        assert f == pytest.approx(0.0)

    def test_capped_by_engine(self):
        engine = DecisionEngine(bankroll=10000.0)
        assert engine.MAX_STAKE_PCT <= 0.05

    def test_market_odds_yes(self):
        b = market_odds(0.4, "YES")
        assert b == pytest.approx(1.5, rel=0.01)   # (1-0.4)/0.4 = 1.5

    def test_market_odds_no(self):
        b = market_odds(0.4, "NO")
        assert b == pytest.approx(0.667, rel=0.01)  # 0.4/(1-0.4)


# ── Decision engine tests ─────────────────────────────────────────────────────

class TestDecisionEngine:

    def _make_forecast(self, p_sable, p_market, confidence=0.7):
        return Forecast(
            contract_id = "test_contract",
            event_type  = "fed_rate_decision",
            p_sable     = p_sable,
            ci_lo       = p_sable - 0.1,
            ci_hi       = p_sable + 0.1,
            p_market    = p_market,
            regime      = "RISK_ON",
            edge        = round(p_sable - p_market, 4),
            confidence  = confidence,
        )

    def test_below_edge_threshold_no_trade(self):
        engine = DecisionEngine()
        engine.MIN_EDGE = 0.05
        f = self._make_forecast(p_sable=0.52, p_market=0.50)
        d = engine.decide(f)
        assert d.action == "NO_TRADE"

    def test_above_threshold_buy_yes(self):
        engine = DecisionEngine()
        f = self._make_forecast(p_sable=0.75, p_market=0.50)
        d = engine.decide(f)
        assert d.action == "BUY_YES"
        assert 0 < d.stake_pct <= engine.MAX_STAKE_PCT

    def test_below_market_buy_no(self):
        engine = DecisionEngine()
        f = self._make_forecast(p_sable=0.25, p_market=0.55)
        d = engine.decide(f)
        assert d.action == "BUY_NO"

    def test_low_confidence_no_trade(self):
        engine = DecisionEngine()
        f = self._make_forecast(p_sable=0.80, p_market=0.50, confidence=0.2)
        d = engine.decide(f)
        assert d.action == "NO_TRADE"

    def test_stake_never_exceeds_cap(self):
        engine = DecisionEngine(bankroll=100_000)
        f = self._make_forecast(p_sable=0.99, p_market=0.01, confidence=0.95)
        d = engine.decide(f)
        assert d.stake_pct <= engine.MAX_STAKE_PCT


# ── Prediction head tests ─────────────────────────────────────────────────────

class TestPredictionHead:

    def test_output_in_range(self):
        head  = PredictionHead()
        ws    = WorldState(dim=50)
        ws.x  = np.random.uniform(0.2, 0.8, 50)
        fc    = head.predict("c1", "fed_rate_decision", ws, RegimeState.RISK_ON, p_market=0.4)
        assert 0.0 < fc.p_sable < 1.0
        assert fc.ci_lo <= fc.p_sable <= fc.ci_hi

    def test_ci_width_reflects_uncertainty(self):
        head       = PredictionHead()
        ws_certain = WorldState(dim=50); ws_certain.P = np.eye(50) * 0.01
        ws_unsure  = WorldState(dim=50); ws_unsure.P  = np.eye(50) * 5.0
        fc_c = head.predict("c1", "fed_rate_decision", ws_certain, RegimeState.RISK_ON)
        fc_u = head.predict("c2", "fed_rate_decision", ws_unsure,  RegimeState.RISK_ON)
        assert fc_c.confidence >= fc_u.confidence

    def test_risk_off_shifts_fed_probability(self):
        head = PredictionHead()
        ws   = WorldState(dim=50)
        ws.x[2] = 0.8   # high VIX → risk-off conditions
        fc_risk_on  = head.predict("c1", "fed_rate_decision", ws, RegimeState.RISK_ON,  0.3)
        fc_risk_off = head.predict("c2", "fed_rate_decision", ws, RegimeState.RISK_OFF, 0.3)
        # Risk-off should push Fed probability higher (more likely to cut/pause)
        assert fc_risk_off.p_sable != fc_risk_on.p_sable   # different regimes → different forecasts
