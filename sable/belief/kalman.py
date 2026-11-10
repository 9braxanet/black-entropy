"""
sable/belief/kalman.py
Kalman filter belief state — the core world representation at seed stage.
50-dimensional latent vector updated online as signals arrive.

Observation quality control (meteorology-style, applied BEFORE assimilation):
  1. Trust-weighted noise — source trust scales observation variance
     (R_eff = R / trust). Verification is a variance, not a gate: a
     low-trust source can still inform the belief, it just moves it less.
  2. Innovation gating — observations are checked against the prior
     (the "background check"). Moderate outliers get their noise inflated
     (Huber-style, shrinking the gain); extreme outliers are rejected
     outright. A single spoofed AIS ping cannot hijack the world state.
"""
from __future__ import annotations
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import json

log = logging.getLogger(__name__)


@dataclass
class WorldState:
    """
    The current belief state: a Gaussian distribution over a
    50-dimensional representation of 'the state of the world'.
    x = mean vector, P = covariance matrix.

    Signals are normalised to [0,1] with 0.5 = neutral, so the prior mean
    is 0.5 everywhere: an unobserved dimension reads as "no information",
    not as an extreme-low reading. (Downstream likelihood estimators
    measure deviation from 0.5 — a zero prior would bias every forecast.)
    """
    dim:  int              = 50
    x:    np.ndarray       = field(default_factory=lambda: np.full(50, 0.5))
    P:    np.ndarray       = field(default_factory=lambda: np.eye(50) * 1.0)
    t:    Optional[str]    = None   # ISO8601 timestamp of last update
    n_updates: int         = 0

    def uncertainty(self) -> float:
        """Scalar summary of total uncertainty: trace of covariance."""
        return float(np.trace(self.P))

    def to_dict(self) -> dict:
        return {
            "x":         self.x.tolist(),
            "P_diag":    np.diag(self.P).tolist(),   # store diagonal only
            "t":         self.t,
            "n_updates": self.n_updates,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WorldState":
        ws       = cls(dim=len(d["x"]))
        ws.x     = np.array(d["x"])
        ws.P     = np.diag(d["P_diag"])
        ws.t     = d.get("t")
        ws.n_updates = d.get("n_updates", 0)
        return ws


# ── Observation QC ────────────────────────────────────────────────────────────

# Admiralty/NATO source reliability grade → trust multiplier on R.
# R_eff = R / trust: grade F carries 20x the observation noise of grade A.
ADMIRALTY_TRUST: dict[str, float] = {
    "A": 1.00,   # completely reliable
    "B": 0.75,   # usually reliable
    "C": 0.50,   # fairly reliable
    "D": 0.30,   # not usually reliable
    "E": 0.15,   # unreliable
    "F": 0.05,   # reliability cannot be judged
}


def trust_for_grade(grade: Optional[str]) -> float:
    """Admiralty grade → trust multiplier; None/unknown grades → full trust."""
    return ADMIRALTY_TRUST.get(grade, 1.0) if grade else 1.0


@dataclass
class QCResult:
    """Outcome of the pre-assimilation background check for one observation."""
    action:           str      # 'ACCEPT' | 'INFLATE' | 'REJECT'
    innovation_sigma: float    # normalised innovation: sqrt(y'S⁻¹y / m)
    trust:            float    # source trust applied to R (Admiralty grade)
    confidence:       float    # per-observation confidence (staleness/anomaly)
    r_multiplier:     float    # extra R inflation from gating (1.0 = none)
    source:           Optional[str] = None


class KalmanBeliefUpdater:
    """
    Online Kalman filter.

    Transition model: x_{t+1} = F·x_t + noise (default: random walk, F=I)
    Observation model: z = H·x + noise

    Each incoming signal is treated as a noisy observation of some
    linear combination of the hidden world state.

    QC policy (per observation, before assimilation):
      innovation_sigma ≤ gate_soft          → ACCEPT
      gate_soft < innovation_sigma ≤ gate_hard → INFLATE R by (σ/soft)²
      innovation_sigma > gate_hard          → REJECT (state untouched)
    Set gate_soft=None to disable gating entirely.
    """

    GATE_SOFT_SIGMA = 3.0
    GATE_HARD_SIGMA = 6.0

    def __init__(
        self,
        dim: int         = 50,
        process_noise: float = 0.01,    # Q diagonal
        F: Optional[np.ndarray] = None,
        gate_soft: Optional[float] = GATE_SOFT_SIGMA,
        gate_hard: Optional[float] = GATE_HARD_SIGMA,
    ):
        self.dim = dim
        self.Q   = np.eye(dim) * process_noise
        self.F   = F if F is not None else np.eye(dim)
        self.gate_soft = gate_soft
        self.gate_hard = gate_hard
        self.last_qc: Optional[QCResult] = None
        self.qc_counts = {"ACCEPT": 0, "INFLATE": 0, "REJECT": 0}

    def qc_summary(self) -> dict:
        """QC tallies since construction — publish alongside forecasts."""
        total = sum(self.qc_counts.values())
        return {
            **self.qc_counts,
            "total":       total,
            "reject_rate": round(self.qc_counts["REJECT"] / total, 4) if total else 0.0,
        }

    def predict(self, state: WorldState) -> WorldState:
        """Time update: propagate state forward one step."""
        state.x = self.F @ state.x
        state.P = self.F @ state.P @ self.F.T + self.Q
        return state

    def update(
        self,
        state:       WorldState,
        z:           np.ndarray,     # observation vector
        H:           np.ndarray,     # observation matrix (maps state → obs space)
        R:           np.ndarray,     # observation noise covariance
        timestamp:   Optional[str] = None,
        trust:       float = 1.0,    # source reliability in (0,1] — scales R
        confidence:  float = 1.0,    # per-observation quality in (0,1] — scales R
        source:      Optional[str] = None,
    ) -> WorldState:
        """
        Measurement update with pre-assimilation QC.
        z = H·x + noise(R / (trust · confidence))
        Trust is the source's standing reliability (Admiralty grade);
        confidence is this observation's quality (staleness, anomaly).
        Both are applied HERE so QC telemetry reports the true inflation —
        callers must not pre-scale R themselves.
        The QC verdict for this observation lands in self.last_qc.
        """
        if not 0.0 < trust <= 1.0:
            raise ValueError(f"trust must be in (0,1], got {trust}")
        if not 0.0 < confidence <= 1.0:
            raise ValueError(f"confidence must be in (0,1], got {confidence}")

        R_eff = R / (trust * confidence)
        y   = z - H @ state.x                        # innovation
        HPH = H @ state.P @ H.T
        S   = HPH + R_eff                            # innovation covariance

        # Background check: normalised innovation vs the prior.
        m     = len(np.atleast_1d(y))
        nis   = float(y @ np.linalg.solve(S, y))     # ~ chi²(m) if consistent
        sigma = float(np.sqrt(max(nis, 0.0) / m))

        action, r_mult = "ACCEPT", 1.0
        if self.gate_soft is not None and sigma > self.gate_soft:
            hard = self.gate_hard if self.gate_hard is not None else np.inf
            if sigma > hard:
                action = "REJECT"
            else:
                action = "INFLATE"
                r_mult = (sigma / self.gate_soft) ** 2
                S      = HPH + R_eff * r_mult

        self.last_qc = QCResult(
            action           = action,
            innovation_sigma = round(sigma, 4),
            trust            = trust,
            confidence       = confidence,
            r_multiplier     = round(r_mult, 4),
            source           = source,
        )
        self.qc_counts[action] += 1

        if action == "REJECT":
            log.warning(
                f"QC REJECT σ={sigma:.1f} source={source or '?'} — observation discarded"
            )
            return state
        if action == "INFLATE":
            log.info(f"QC INFLATE σ={sigma:.1f} source={source or '?'} R×{r_mult:.1f}")

        K = state.P @ H.T @ np.linalg.inv(S)         # Kalman gain

        state.x       = state.x + K @ y
        I_KH          = np.eye(self.dim) - K @ H
        # Joseph form: valid for any gain (incl. QC-inflated R), keeps P
        # symmetric positive semi-definite where the simple form drifts.
        R_used        = R_eff * r_mult
        state.P       = I_KH @ state.P @ I_KH.T + K @ R_used @ K.T
        state.t       = timestamp
        state.n_updates += 1
        return state

    def update_scalar(
        self,
        state:      WorldState,
        value:      float,
        idx:        int,             # which dimension this signal maps to
        noise_var:  float = 0.1,     # observation noise variance
        timestamp:  Optional[str] = None,
        trust:        Optional[float] = None,   # explicit trust wins over grade
        source_grade: Optional[str]   = None,   # Admiralty grade 'A'..'F'
        confidence:   float           = 1.0,
        source:       Optional[str]   = None,
    ) -> WorldState:
        """
        Convenience wrapper for a scalar signal that directly observes
        one dimension of the world state.
        """
        if trust is None:
            trust = trust_for_grade(source_grade)
        H      = np.zeros((1, self.dim))
        H[0, idx] = 1.0
        z      = np.array([value])
        R      = np.array([[noise_var]])
        return self.update(state, z, H, R, timestamp,
                           trust=trust, confidence=confidence, source=source)


# ── Signal → dimension mapping ────────────────────────────────────────────────

SIGNAL_INDEX: dict[str, int] = {
    # Macro (0-9)
    "fed_funds_rate":        0,
    "t10y2y_spread":         1,
    "vix":                   2,
    "unemployment":          3,
    "cpi_yoy":               4,
    "ppi_yoy":               5,
    "ism_manufacturing":     6,
    "retail_sales_mom":      7,
    "housing_starts":        8,
    "industrial_production": 9,
    # Options flow (10-14)
    "put_call_ratio":        10,
    "skew_index":            11,
    "iv_rank":               12,
    "term_structure_slope":  13,
    "gamma_exposure":        14,
    # NLP / sentiment (15-24)
    "news_sentiment_macro":  15,
    "news_sentiment_geopolitical": 16,
    "central_bank_tone":     17,
    "earnings_tone_sector":  18,
    "regulatory_tone":       19,
    # Cross-asset (25-34)
    "equity_bond_corr":      25,
    "usd_em_corr":           26,
    "gold_usd_corr":         27,
    "oil_equity_corr":       28,
    "credit_equity_corr":    29,
    # Satellite proxies (35-39)
    "cushing_storage_pct":   35,
    "shipping_volume_index": 36,
    "industrial_heat_index": 37,
    # Prediction market signals (40-44)
    "pm_fed_implied_prob":   40,
    "pm_recession_prob":     41,
    "pm_election_implied":   42,
}

SIGNAL_NOISE: dict[str, float] = {
    # Lower = more trusted signal
    "fed_funds_rate":        0.02,
    "vix":                   0.05,
    "put_call_ratio":        0.08,
    "news_sentiment_macro":  0.15,
    "cushing_storage_pct":   0.10,
    "pm_fed_implied_prob":   0.03,
}

DEFAULT_NOISE = 0.12
