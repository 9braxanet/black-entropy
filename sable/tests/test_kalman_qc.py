"""
sable/tests/test_kalman_qc.py
Tests for observation QC: trust-weighted noise and innovation gating.
Run: pytest sable/tests/test_kalman_qc.py -v
"""
import numpy as np
import pytest
from ..belief.kalman import (
    KalmanBeliefUpdater, WorldState, QCResult, ADMIRALTY_TRUST,
)


def _tight_state(var: float = 0.01) -> WorldState:
    """A confident prior: x=0 (pinned explicitly), small covariance."""
    ws = WorldState(dim=50)
    ws.x = np.zeros(50)
    ws.P = np.eye(50) * var
    return ws


class TestInnovationGating:

    def test_normal_observation_accepted(self):
        ws = WorldState(dim=50)
        u  = KalmanBeliefUpdater(dim=50)
        u.update_scalar(ws, 0.6, idx=0, noise_var=0.05)
        assert u.last_qc.action == "ACCEPT"
        assert u.qc_counts["ACCEPT"] == 1

    def test_moderate_outlier_inflated(self):
        # P=0.01, R=0.01 → S=0.02, σ = 0.6/sqrt(0.02) ≈ 4.2 → soft band
        ws = _tight_state(0.01)
        u  = KalmanBeliefUpdater(dim=50)
        u.update_scalar(ws, 0.6, idx=0, noise_var=0.01)
        assert u.last_qc.action == "INFLATE"
        assert u.last_qc.r_multiplier > 1.0
        assert ws.n_updates == 1          # still assimilated, just down-weighted

    def test_extreme_outlier_rejected_state_untouched(self):
        # σ = 1.0/sqrt(0.02) ≈ 7.1 → beyond hard gate
        ws = _tight_state(0.01)
        u  = KalmanBeliefUpdater(dim=50)
        x_before = ws.x.copy()
        u.update_scalar(ws, 1.0, idx=0, noise_var=0.01, source="ais.spoofable")
        assert u.last_qc.action == "REJECT"
        assert np.array_equal(ws.x, x_before)
        assert ws.n_updates == 0
        assert u.last_qc.source == "ais.spoofable"

    def test_inflation_moves_belief_less_than_ungated(self):
        ws_gated   = _tight_state(0.01)
        ws_ungated = _tight_state(0.01)
        gated   = KalmanBeliefUpdater(dim=50)
        ungated = KalmanBeliefUpdater(dim=50, gate_soft=None)
        gated.update_scalar(ws_gated, 0.6, idx=0, noise_var=0.01)
        ungated.update_scalar(ws_ungated, 0.6, idx=0, noise_var=0.01)
        assert gated.last_qc.action == "INFLATE"
        assert ungated.last_qc.action == "ACCEPT"
        assert abs(ws_gated.x[0]) < abs(ws_ungated.x[0])

    def test_gating_disabled_accepts_everything(self):
        ws = _tight_state(0.01)
        u  = KalmanBeliefUpdater(dim=50, gate_soft=None)
        u.update_scalar(ws, 5.0, idx=0, noise_var=0.01)
        assert u.last_qc.action == "ACCEPT"
        assert ws.n_updates == 1

    def test_qc_summary(self):
        ws = _tight_state(0.01)
        u  = KalmanBeliefUpdater(dim=50)
        u.update_scalar(ws, 0.01, idx=0, noise_var=0.01)   # accept
        u.update_scalar(ws, 5.0,  idx=1, noise_var=0.01)   # reject
        s = u.qc_summary()
        assert s["total"] == 2
        assert s["REJECT"] == 1
        assert s["reject_rate"] == 0.5


class TestTrustWeighting:

    def test_low_trust_moves_belief_less(self):
        ws_full = WorldState(dim=50)
        ws_low  = WorldState(dim=50)
        u = KalmanBeliefUpdater(dim=50)
        u.update_scalar(ws_full, 0.8, idx=0, noise_var=0.05, trust=1.0)
        u.update_scalar(ws_low,  0.8, idx=0, noise_var=0.05, trust=0.2)
        assert abs(ws_low.x[0]) < abs(ws_full.x[0])

    def test_low_trust_leaves_more_uncertainty(self):
        ws_full = WorldState(dim=50)
        ws_low  = WorldState(dim=50)
        u = KalmanBeliefUpdater(dim=50)
        u.update_scalar(ws_full, 0.8, idx=0, noise_var=0.05, trust=1.0)
        u.update_scalar(ws_low,  0.8, idx=0, noise_var=0.05, trust=0.2)
        assert ws_low.P[0, 0] > ws_full.P[0, 0]

    def test_admiralty_grade_maps_to_trust(self):
        ws = WorldState(dim=50)
        u  = KalmanBeliefUpdater(dim=50)
        u.update_scalar(ws, 0.5, idx=0, noise_var=0.05, source_grade="E")
        assert u.last_qc.trust == ADMIRALTY_TRUST["E"]

    def test_explicit_trust_wins_over_grade(self):
        ws = WorldState(dim=50)
        u  = KalmanBeliefUpdater(dim=50)
        u.update_scalar(ws, 0.5, idx=0, noise_var=0.05, trust=0.9, source_grade="F")
        assert u.last_qc.trust == 0.9

    def test_invalid_trust_rejected(self):
        ws = WorldState(dim=50)
        u  = KalmanBeliefUpdater(dim=50)
        with pytest.raises(ValueError):
            u.update_scalar(ws, 0.5, idx=0, trust=0.0)
        with pytest.raises(ValueError):
            u.update_scalar(ws, 0.5, idx=0, trust=1.5)
        with pytest.raises(ValueError):
            u.update_scalar(ws, 0.5, idx=0, confidence=0.0)

    def test_confidence_scales_noise_like_trust(self):
        ws_conf   = WorldState(dim=50)
        ws_unconf = WorldState(dim=50)
        u = KalmanBeliefUpdater(dim=50)
        u.update_scalar(ws_conf,   0.9, idx=0, noise_var=0.05, confidence=1.0)
        u.update_scalar(ws_unconf, 0.9, idx=0, noise_var=0.05, confidence=0.3)
        assert abs(ws_unconf.x[0] - 0.5) < abs(ws_conf.x[0] - 0.5)
        assert u.last_qc.confidence == 0.3

    def test_untrusted_stream_still_converges_eventually(self):
        # A grade-E source should inform the belief, just slowly —
        # verification is a variance, not a wall.
        ws = WorldState(dim=50)
        u  = KalmanBeliefUpdater(dim=50, process_noise=0.001)
        for _ in range(200):
            u.update_scalar(ws, 0.7, idx=3, noise_var=0.05, source_grade="E")
        assert abs(ws.x[3] - 0.7) < 0.1


class TestBackwardCompatibility:

    def test_legacy_call_signature_unchanged(self):
        ws = WorldState(dim=50)
        u  = KalmanBeliefUpdater(dim=50, process_noise=0.001)
        for _ in range(20):
            ws = u.update_scalar(ws, 0.6, idx=0, noise_var=0.05)
        assert ws.uncertainty() < 50.0
        assert ws.n_updates == 20

    def test_matrix_update_defaults(self):
        ws = WorldState(dim=50)
        u  = KalmanBeliefUpdater(dim=50)
        H  = np.zeros((2, 50)); H[0, 0] = 1.0; H[1, 1] = 1.0
        u.update(ws, np.array([0.3, 0.4]), H, np.eye(2) * 0.05)
        assert ws.n_updates == 1
        assert u.last_qc.action == "ACCEPT"
