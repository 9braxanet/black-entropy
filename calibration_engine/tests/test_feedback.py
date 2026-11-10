"""
calibration_engine/tests/test_feedback.py
Tests for Platt scaling, DomainWeightManager, and FeedbackBus.
"""
from __future__ import annotations
import json
import numpy as np
import pytest
import tempfile
from pathlib import Path
from datetime import datetime, timezone

from ..feedback.recalibrator import (
    fit_platt, apply_platt, PlattParams,
    DomainWeightManager, FeedbackBus, FeedbackEvent,
)
from ..scoring.metrics import expected_calibration_error


class TestPlattScaler:

    def test_insufficient_data_returns_identity(self):
        p = np.array([0.3, 0.7, 0.5])
        y = np.array([0., 1., 1.])
        params = fit_platt(p, y)
        assert params.a == 1.0 and params.b == 0.0
        assert params.n_fit == 3

    def test_identity_params_no_change(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0.1, 0.9, 100)
        params = PlattParams(a=1.0, b=0.0, n_fit=100)
        p_cal = apply_platt(p, params)
        np.testing.assert_allclose(p_cal, p, atol=1e-4)

    def test_recalibrates_overconfident_model(self):
        """An overconfident model (probs compressed toward 0/1) should
        be pulled back toward the centre after Platt scaling."""
        rng = np.random.default_rng(42)
        true_p = rng.uniform(0.2, 0.8, 300)
        # Overconfident: exaggerate probabilities
        p_raw = np.clip(0.5 + 2.0 * (true_p - 0.5), 0.01, 0.99)
        y = rng.binomial(1, true_p).astype(float)

        params = fit_platt(p_raw, y)
        p_cal  = apply_platt(p_raw, params)

        ece_raw = expected_calibration_error(p_raw, y)
        ece_cal = expected_calibration_error(p_cal, y)
        # Calibrated ECE should be no worse than raw
        assert ece_cal <= ece_raw + 0.03

    def test_output_in_unit_interval(self):
        rng = np.random.default_rng(7)
        p = rng.uniform(0.05, 0.95, 200)
        y = rng.binomial(1, p).astype(float)
        params = fit_platt(p, y)
        p_cal  = apply_platt(p, params)
        assert np.all(p_cal >= 0.0)
        assert np.all(p_cal <= 1.0)

    def test_a_near_one_for_calibrated_data(self):
        """A perfectly calibrated model should yield a ≈ 1, b ≈ 0."""
        rng = np.random.default_rng(3)
        true_p = rng.uniform(0.1, 0.9, 500)
        p = true_p + rng.normal(0, 0.01, 500)   # tiny noise = nearly perfect
        p = np.clip(p, 0.01, 0.99)
        y = rng.binomial(1, true_p).astype(float)
        params = fit_platt(p, y)
        # For near-calibrated data, a should be close to 1.0
        assert 0.5 < params.a < 2.5   # broad tolerance — sample noise is real


class TestDomainWeightManager:

    def test_default_weight_is_one(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = Path(f.name)
        path.unlink()   # don't want the file to exist yet
        dwm = DomainWeightManager(path)
        assert dwm.get("unknown_domain") == 1.0

    def test_good_brier_increases_weight(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights.json"
            dwm  = DomainWeightManager(path)
            w    = dwm.update("test_domain", brier=0.05, baseline_brier=0.20)
            assert w > 1.0   # beating baseline → weight above 1

    def test_bad_brier_decreases_weight(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights.json"
            dwm  = DomainWeightManager(path)
            w    = dwm.update("test_domain", brier=0.35, baseline_brier=0.20)
            assert w < 1.0   # worse than baseline → weight below 1

    def test_weight_clamped_at_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights.json"
            dwm  = DomainWeightManager(path)
            # Drive weight up repeatedly
            for _ in range(50):
                dwm.update("d", brier=0.0, baseline_brier=0.20)
            assert dwm.get("d") <= DomainWeightManager.MAX_WEIGHT
            # Drive weight down repeatedly
            dwm2 = DomainWeightManager(path)
            for _ in range(50):
                dwm2.update("d2", brier=0.99, baseline_brier=0.20)
            assert dwm2.get("d2") >= DomainWeightManager.MIN_WEIGHT

    def test_persists_across_instances(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights.json"
            dwm1 = DomainWeightManager(path)
            w1   = dwm1.update("persistent", brier=0.10)
            # New instance reads same file
            dwm2 = DomainWeightManager(path)
            assert dwm2.get("persistent") == pytest.approx(w1, abs=1e-4)


class TestFeedbackBus:

    def _make_event(self, domain="fed_rate_decision", brier=0.15, ece=0.05):
        return FeedbackEvent(
            domain        = domain,
            platt_a       = 1.02,
            platt_b       = -0.03,
            domain_weight = 1.1,
            brier         = brier,
            ece           = ece,
            n_samples     = 50,
            timestamp     = datetime.now(timezone.utc).isoformat(),
        )

    def test_emit_creates_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bus.jsonl"
            bus  = FeedbackBus(path)
            bus.emit(self._make_event())
            assert path.exists()
            lines = path.read_text().splitlines()
            assert len(lines) == 1

    def test_latest_returns_most_recent(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bus.jsonl"
            bus  = FeedbackBus(path)
            bus.emit(self._make_event(brier=0.20))
            bus.emit(self._make_event(brier=0.12))   # more recent
            latest = bus.latest("fed_rate_decision")
            assert latest is not None
            assert latest.brier == pytest.approx(0.12)

    def test_latest_returns_none_for_unknown_domain(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bus.jsonl"
            bus  = FeedbackBus(path)
            assert bus.latest("nonexistent") is None

    def test_all_domains_returns_latest_per_domain(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bus.jsonl"
            bus  = FeedbackBus(path)
            bus.emit(self._make_event("domain_a", brier=0.20))
            bus.emit(self._make_event("domain_b", brier=0.18))
            bus.emit(self._make_event("domain_a", brier=0.14))  # newer for a
            all_d = bus.all_domains()
            assert "domain_a" in all_d
            assert "domain_b" in all_d
            assert all_d["domain_a"].brier == pytest.approx(0.14)

    def test_multiple_emits_append_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bus.jsonl"
            bus  = FeedbackBus(path)
            for i in range(5):
                bus.emit(self._make_event(brier=0.1 + i * 0.02))
            lines = path.read_text().splitlines()
            assert len(lines) == 5
