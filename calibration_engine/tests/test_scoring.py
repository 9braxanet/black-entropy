"""
calibration_engine/tests/test_scoring.py
Unit tests for all scoring functions.
Run: pytest calibration_engine/tests/ -v
"""
import numpy as np
import pytest
from ..scoring.metrics import (
    brier_score, log_score, expected_calibration_error,
    murphy_decompose, reliability_diagram, edge_stats,
    overconfidence_index,
)


class TestBrierScore:
    def test_perfect_forecaster(self):
        p = np.array([1.0, 1.0, 0.0, 0.0])
        y = np.array([1,   1,   0,   0  ], dtype=float)
        assert brier_score(p, y) == pytest.approx(0.0)

    def test_uninformed_forecaster(self):
        p = np.full(1000, 0.5)
        y = np.random.randint(0, 2, 1000).astype(float)
        assert abs(brier_score(p, y) - 0.25) < 0.02

    def test_always_wrong(self):
        p = np.array([0.0, 0.0, 1.0, 1.0])
        y = np.array([1,   1,   0,   0  ], dtype=float)
        assert brier_score(p, y) == pytest.approx(1.0)

    def test_range(self):
        rng = np.random.default_rng(42)
        p = rng.uniform(0, 1, 500)
        y = rng.integers(0, 2, 500).astype(float)
        b = brier_score(p, y)
        assert 0.0 <= b <= 1.0


class TestECE:
    def test_perfect_calibration(self):
        bins = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        # Construct outcomes so each bin has exact calibration
        rng = np.random.default_rng(0)
        p, y = [], []
        for b in bins:
            n = 200
            p_b = np.full(n, b)
            y_b = rng.binomial(1, b, n).astype(float)
            p.extend(p_b)
            y.extend(y_b)
        p, y = np.array(p), np.array(y)
        ece = expected_calibration_error(p, y, n_bins=10)
        assert ece < 0.05   # should be near 0 with large n

    def test_maximally_miscalibrated(self):
        p = np.full(100, 0.9)
        y = np.zeros(100)    # always wrong when confident
        ece = expected_calibration_error(p, y, n_bins=10)
        assert ece > 0.5


class TestMurphyDecomposition:
    def test_approx_identity(self):
        rng = np.random.default_rng(7)
        p = rng.uniform(0.05, 0.95, 500)
        y = rng.integers(0, 2, 500).astype(float)
        m = murphy_decompose(p, y)
        expected_brier = brier_score(p, y)
        assert abs(m.brier_approx - expected_brier) < 0.02

    def test_components_nonnegative(self):
        rng = np.random.default_rng(42)
        p = rng.uniform(0.05, 0.95, 300)
        y = rng.integers(0, 2, 300).astype(float)
        m = murphy_decompose(p, y)
        assert m.uncertainty >= 0.0
        assert m.resolution  >= 0.0
        assert m.reliability >= 0.0

    def test_high_resolution_for_good_forecaster(self):
        rng = np.random.default_rng(5)
        true_p = rng.choice([0.1, 0.9], size=400)
        p_good = np.clip(true_p + rng.normal(0, 0.03, 400), 0.01, 0.99)
        y      = (true_p > 0.5).astype(float)
        p_bad  = np.full(400, 0.5)
        m_good = murphy_decompose(p_good, y)
        m_bad  = murphy_decompose(p_bad,  y)
        assert m_good.resolution > m_bad.resolution


class TestReliabilityDiagram:
    def test_returns_bins(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0, 1, 300)
        y = rng.integers(0, 2, 300).astype(float)
        bins = reliability_diagram(p, y, n_bins=10)
        assert len(bins) > 0
        for b in bins:
            assert 0.0 <= b.mean_predicted <= 1.0
            assert 0.0 <= b.freq_actual <= 1.0
            assert b.n > 0

    def test_diagonal_for_calibrated(self):
        rng = np.random.default_rng(3)
        # Generate calibrated forecast
        true_p = rng.uniform(0.1, 0.9, 2000)
        p = true_p + rng.normal(0, 0.02, 2000)
        p = np.clip(p, 0.01, 0.99)
        y = rng.binomial(1, true_p).astype(float)
        bins = reliability_diagram(p, y, n_bins=10)
        for b in bins:
            if b.n > 30:
                assert abs(b.mean_predicted - b.freq_actual) < 0.15


class TestEdgeStats:
    def test_positive_edge_correct_direction(self):
        # SABLE higher than market AND outcome = YES should be "correct"
        p_s  = np.array([0.8, 0.8, 0.2, 0.2])
        p_m  = np.array([0.5, 0.5, 0.5, 0.5])
        y    = np.array([1.,  1.,  0.,  0. ])
        stats = edge_stats(p_s, p_m, y)
        assert stats["directional_accuracy"] == pytest.approx(1.0)
        # Edges here are symmetric (+0.3, -0.3) so mean_edge is 0 by
        # construction; the meaningful claim is that edge magnitude exists.
        assert stats["mean_abs_edge"] > 0


class TestPlattScaler:
    def test_identity_on_calibrated_data(self):
        from ..feedback.recalibrator import fit_platt, apply_platt
        rng = np.random.default_rng(99)
        true_p = rng.uniform(0.1, 0.9, 300)
        y = rng.binomial(1, true_p).astype(float)
        # Slightly miscalibrated: compressed toward 0.5
        p_raw = 0.5 + 0.6 * (true_p - 0.5)
        params = fit_platt(p_raw, y)
        p_cal  = apply_platt(p_raw, params)
        # Recalibrated should have lower ECE than raw
        ece_raw = expected_calibration_error(p_raw, y)
        ece_cal = expected_calibration_error(p_cal, y)
        assert ece_cal <= ece_raw + 0.02   # small tolerance
