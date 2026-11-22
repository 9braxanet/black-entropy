"""
sable/prediction/head.py
Prediction head: base rate prior × world-state likelihood → p_sable
"""
from __future__ import annotations
import numpy as np
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from scipy.stats import beta as beta_dist

from ..belief.kalman import WorldState, SIGNAL_INDEX
from ..regime.classifier import RegimeState
from ..base_rates.retriever import BaseRateRetriever
from ..base_rates.metaculus_loader import META_DB_PATH

log = logging.getLogger(__name__)

# ── Event taxonomy ────────────────────────────────────────────────────────────

EVENT_TYPES = [
    "fed_rate_decision",
    "economic_indicator_surprise",
    "geopolitical_escalation",
    "corporate_earnings_surprise",
    "regulatory_action",
    "election_outcome",
    "central_bank_communication",
    "macro_regime_shift",
]


# ── Forecast dataclass ────────────────────────────────────────────────────────

@dataclass
class Forecast:
    contract_id: str
    event_type:  str
    p_sable:     float          # point estimate
    ci_lo:       float          # 90% credible interval lower
    ci_hi:       float          # 90% credible interval upper
    p_market:    Optional[float]
    regime:      str
    edge:        Optional[float]    # p_sable - p_market if available
    confidence:  float              # model confidence [0,1]


# ── Likelihood from world state ───────────────────────────────────────────────

class WorldStateLikelihoodEstimator:
    """
    Maps the current world state + regime to a likelihood ratio.
    LR > 1 → world state increases probability of YES
    LR < 1 → world state decreases probability of YES
    LR = 1 → world state is neutral (no update from prior)
    """

    # Which world state dimensions are relevant per event type
    EVENT_FEATURES: dict[str, list[int]] = {
        "fed_rate_decision": [
            SIGNAL_INDEX["fed_funds_rate"],
            SIGNAL_INDEX["t10y2y_spread"],
            SIGNAL_INDEX["cpi_yoy"],
            SIGNAL_INDEX.get("pm_fed_implied_prob", 40),
        ],
        "economic_indicator_surprise": [
            SIGNAL_INDEX["vix"],
            SIGNAL_INDEX["ism_manufacturing"],
            SIGNAL_INDEX["retail_sales_mom"],
            SIGNAL_INDEX["industrial_production"],
        ],
        "geopolitical_escalation": [
            SIGNAL_INDEX["vix"],
            SIGNAL_INDEX["news_sentiment_geopolitical"],
            SIGNAL_INDEX["gold_usd_corr"],
        ],
        "corporate_earnings_surprise": [
            SIGNAL_INDEX["vix"],
            SIGNAL_INDEX["news_sentiment_macro"],
            SIGNAL_INDEX["equity_bond_corr"],
        ],
    }

    # Regime multipliers: how much does each regime shift the LR?
    REGIME_MULTIPLIERS: dict[str, dict[str, float]] = {
        "fed_rate_decision": {
            RegimeState.RISK_OFF: 1.3,
            RegimeState.RISK_ON:  0.8,
            RegimeState.TRANSITION: 1.1,
            RegimeState.UNKNOWN:  1.0,
        },
        "geopolitical_escalation": {
            RegimeState.RISK_OFF: 1.4,
            RegimeState.RISK_ON:  0.7,
            RegimeState.TRANSITION: 1.2,
            RegimeState.UNKNOWN:  1.0,
        },
    }

    def estimate(
        self,
        world_state: WorldState,
        event_type:  str,
        regime:      RegimeState,
    ) -> float:
        """Returns likelihood ratio for the YES outcome."""
        features = self.EVENT_FEATURES.get(event_type, [])
        if not features:
            return 1.0   # no feature mapping → neutral

        # Weighted mean of relevant features (deviation from 0.5)
        vals  = [world_state.x[i] for i in features if i < len(world_state.x)]
        deviations = [v - 0.5 for v in vals]
        mean_dev   = float(np.mean(deviations)) if deviations else 0.0

        # Convert deviation to likelihood ratio: exponential (log-linear in deviation)
        lr_base = float(np.exp(mean_dev * 2.0))

        # Apply regime multiplier
        regime_mults = self.REGIME_MULTIPLIERS.get(event_type, {})
        regime_mult  = regime_mults.get(regime.value, 1.0) if regime_mults else 1.0

        return float(np.clip(lr_base * regime_mult, 0.1, 10.0))


# ── Prediction head ───────────────────────────────────────────────────────────

class PredictionHead:
    """
    Orchestrates: base_rate → prior → likelihood → posterior → Forecast
    """

    CLIP = 0.03   # never forecast below 3% or above 97%

    def __init__(self, calibration_db_path: Optional[Path] = None):
        # Unified retriever: calibration DB → Metaculus DB → fallback priors
        self.base_rates  = BaseRateRetriever(
            calibration_db = calibration_db_path,
            metaculus_db   = META_DB_PATH if META_DB_PATH.exists() else None,
        )
        self.likelihood  = WorldStateLikelihoodEstimator()
        self._platt: dict[str, tuple[float, float]] = {}  # domain → (a, b)
        self._domain_weights: dict[str, float] = {}

    def load_feedback(self, feedback_bus_path: Path) -> None:
        """Loads latest Platt params and domain weights from feedback bus."""
        if not feedback_bus_path.exists():
            return
        for line in feedback_bus_path.read_text().splitlines():
            try:
                e = json.loads(line)
                self._platt[e["domain"]]          = (e["platt_a"], e["platt_b"])
                self._domain_weights[e["domain"]] = e["domain_weight"]
            except Exception:
                pass

    def predict(
        self,
        contract_id: str,
        event_type:  str,
        world_state: WorldState,
        regime:      RegimeState,
        p_market:    Optional[float] = None,
    ) -> Forecast:

        # 1. Prior from base rates
        base_rate, n = self.base_rates.get(event_type)

        # 2. Likelihood ratio from world state
        lr = self.likelihood.estimate(world_state, event_type, regime)

        # 3. Bayesian update on the odds at CONSTANT prior strength n.
        # (Multiplying alpha by LR would inflate the evidence mass up to
        # 10x, narrowing the CI exactly when the LR is most extreme.)
        p_post = float((lr * base_rate) / (lr * base_rate + (1.0 - base_rate)))
        alpha_post = np.clip(p_post * n,         0.5, 1e6)
        beta_post  = np.clip((1.0 - p_post) * n, 0.5, 1e6)
        dist = beta_dist(alpha_post, beta_post)

        p_raw = float(np.clip(dist.mean(), self.CLIP, 1 - self.CLIP))
        ci_lo = float(np.clip(dist.ppf(0.05), self.CLIP, 1 - self.CLIP))
        ci_hi = float(np.clip(dist.ppf(0.95), self.CLIP, 1 - self.CLIP))

        # 4. Apply Platt recalibration if available
        if event_type in self._platt:
            a, b = self._platt[event_type]
            eps     = 1e-7
            logit   = np.log(np.clip(p_raw, eps, 1-eps) / (1 - np.clip(p_raw, eps, 1-eps)))
            p_raw   = float(1.0 / (1.0 + np.exp(-(a * logit + b))))

        # 5. Apply domain weight scaling (toward 0.5 if < 1.0)
        w = self._domain_weights.get(event_type, 1.0)
        if w != 1.0:
            p_raw = 0.5 + w * (p_raw - 0.5)

        p_final = float(np.clip(p_raw, self.CLIP, 1 - self.CLIP))
        edge    = round(p_final - p_market, 4) if p_market is not None else None

        # Confidence: higher when CI is narrow and world state uncertainty is low
        ci_width   = ci_hi - ci_lo
        ws_uncert  = min(world_state.uncertainty() / 10.0, 1.0)
        confidence = float(np.clip(1.0 - ci_width - 0.2 * ws_uncert, 0.1, 0.95))

        return Forecast(
            contract_id = contract_id,
            event_type  = event_type,
            p_sable     = round(p_final, 4),
            ci_lo       = round(ci_lo, 4),
            ci_hi       = round(ci_hi, 4),
            p_market    = p_market,
            regime      = regime.value,
            edge        = edge,
            confidence  = round(confidence, 4),
        )
