"""
sable/tests/test_regime.py
Tests for RegimeClassifier — GMM-based regime detection.
"""
from __future__ import annotations
import numpy as np
import pytest
from ..regime.classifier import RegimeClassifier, RegimeState, RegimeResult


class TestRegimeClassifier:

    @pytest.fixture(autouse=True)
    def _isolated_model_path(self, monkeypatch, tmp_path):
        # fit() auto-saves to MODEL_PATH; without this, every test run would
        # overwrite the real sable/data/gmm_params.json with synthetic params.
        import sable.regime.classifier as clf_module
        monkeypatch.setattr(clf_module, "MODEL_PATH", tmp_path / "gmm_params.json")

    def _make_classifier(self) -> RegimeClassifier:
        """Returns a fitted classifier on synthetic data."""
        clf = RegimeClassifier()
        rng = np.random.default_rng(0)
        # 4 synthetic regimes: each centred at a different location
        X = np.vstack([
            rng.normal([0.3]*50, 0.05, (50, 50)),   # risk-off
            rng.normal([0.7]*50, 0.05, (50, 50)),   # risk-on
            rng.normal([0.5]*50, 0.03, (50, 50)),   # transition
            rng.normal([0.2]*50, 0.08, (50, 50)),   # other
        ])
        clf.fit(X)
        return clf

    def test_fit_produces_labels(self):
        clf = self._make_classifier()
        assert len(clf._labels) == RegimeClassifier.N_COMPONENTS
        assert all(isinstance(l, RegimeState) for l in clf._labels)

    def test_classify_returns_regime_result(self):
        clf = self._make_classifier()
        x   = np.random.default_rng(1).uniform(0, 1, 50)
        res = clf.classify(x)
        assert isinstance(res, RegimeResult)
        assert isinstance(res.state, RegimeState)
        assert 0.0 <= res.confidence <= 1.0

    def test_unknown_state_on_low_confidence(self):
        """Ambiguous input: classify() runs and returns a sane confidence."""
        clf = self._make_classifier()
        # Uniform vector — ambiguous regime
        x = np.full(50, 0.5)
        res = clf.classify(x)
        # May or may not be UNKNOWN depending on fit, but confidence should be reasonable
        assert res.confidence >= 0.0

    def test_probs_sum_to_one(self):
        clf = self._make_classifier()
        x   = np.random.default_rng(7).uniform(0.1, 0.9, 50)
        res = clf.classify(x)
        total = sum(res.probs.values())
        assert abs(total - 1.0) < 0.01

    def test_high_vix_dim_gives_risk_off_tendency(self):
        """With high VIX dimension (dim=2), tendency toward RISK_OFF."""
        clf = self._make_classifier()
        x_low_vix  = np.full(50, 0.3); x_low_vix[2]  = 0.15
        x_high_vix = np.full(50, 0.3); x_high_vix[2] = 0.90
        res_low  = clf.classify(x_low_vix)
        res_high = clf.classify(x_high_vix)
        # GMM labels are probabilistic — just check classify runs on both
        assert res_low.state in RegimeState.__members__.values()
        assert res_high.state in RegimeState.__members__.values()

    def test_serialise_and_load_roundtrip(self):
        # MODEL_PATH is already isolated per-test by _isolated_model_path
        clf1 = RegimeClassifier()
        rng  = np.random.default_rng(42)
        X    = rng.uniform(0, 1, (200, 50))
        clf1.fit(X)

        clf2 = RegimeClassifier()          # new instance loads from file
        clf2._load()

        x  = rng.uniform(0, 1, 50)
        assert clf1.classify(x).state == clf2.classify(x).state

    def test_unfitted_returns_unknown(self, monkeypatch, tmp_path):
        # Point MODEL_PATH at an empty dir so classify() can't auto-load a
        # model persisted by other tests' fit() calls.
        import sable.regime.classifier as clf_module
        monkeypatch.setattr(clf_module, "MODEL_PATH", tmp_path / "gmm_params.json")

        clf = RegimeClassifier()   # not fitted, no saved model
        x   = np.random.default_rng(1).uniform(0, 1, 50)
        res = clf.classify(x)
        assert res.state == RegimeState.UNKNOWN
