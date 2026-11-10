"""
sable/regime/classifier.py
Gaussian Mixture Model regime classifier.
4 regimes: RISK_ON, RISK_OFF, TRANSITION, UNKNOWN
"""
from __future__ import annotations
import numpy as np
import json
import logging
from enum import Enum
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).parent.parent / "data" / "gmm_params.json"


class RegimeState(str, Enum):
    RISK_ON    = "RISK_ON"
    RISK_OFF   = "RISK_OFF"
    TRANSITION = "TRANSITION"
    UNKNOWN    = "UNKNOWN"


@dataclass
class RegimeResult:
    state:      RegimeState
    probs:      dict[str, float]   # posterior probability per regime
    confidence: float              # max posterior probability
    world_vec:  np.ndarray


class RegimeClassifier:
    """
    Fits a 4-component GMM on the world state vector.
    Components are labelled post-fit by inspecting centroid features.

    Usage:
        clf = RegimeClassifier()
        clf.fit(historical_states)       # list of 50-dim np arrays
        result = clf.classify(state.x)
    """

    N_COMPONENTS = 4
    UNKNOWN_THRESHOLD = 0.45   # if max prob < this → UNKNOWN

    def __init__(self):
        self._gmm    = None
        self._labels: list[RegimeState] = []

    def fit(self, X: np.ndarray) -> None:
        """X: (n_samples, 50) matrix of historical world state vectors."""
        try:
            from sklearn.mixture import GaussianMixture
        except ImportError:
            log.error("scikit-learn required for RegimeClassifier.fit()")
            return

        gmm = GaussianMixture(
            n_components    = self.N_COMPONENTS,
            covariance_type = "diag",
            n_init          = 10,
            random_state    = 42,
        )
        gmm.fit(X)
        self._gmm    = gmm
        self._labels = self._label_components(gmm.means_)
        self._save()

    def _label_components(self, means: np.ndarray) -> list[RegimeState]:
        """
        Heuristic labelling based on key dimensions:
        - dim 2 (VIX): high = risk-off
        - dim 0 (fed_funds_rate): high = tighter conditions
        - dim 1 (10y2y_spread): negative = inversion = stress
        """
        labels = []
        vix_dim    = 2
        spread_dim = 1
        pcr_dim    = 10
        for mean in means:
            vix_norm    = mean[vix_dim]
            spread_norm = mean[spread_dim]
            pcr_norm    = mean[pcr_dim] if len(mean) > pcr_dim else 0.5

            if vix_norm > 0.65 or spread_norm < 0.25:
                labels.append(RegimeState.RISK_OFF)
            elif vix_norm < 0.35 and spread_norm > 0.55:
                labels.append(RegimeState.RISK_ON)
            elif 0.45 < vix_norm < 0.65:
                labels.append(RegimeState.TRANSITION)
            else:
                labels.append(RegimeState.RISK_ON)   # default to risk-on if ambiguous
        return labels

    def classify(self, x: np.ndarray) -> RegimeResult:
        if self._gmm is None:
            self._load()
        if self._gmm is None:
            return RegimeResult(
                state      = RegimeState.UNKNOWN,
                probs      = {r.value: 0.25 for r in RegimeState},
                confidence = 0.0,
                world_vec  = x,
            )
        probs_arr = self._gmm.predict_proba(x.reshape(1, -1))[0]

        # Aggregate component posteriors by label — several GMM components
        # can map to the same regime, and overwriting would drop their mass.
        prob_dict: dict[str, float] = {}
        for i, label in enumerate(self._labels):
            prob_dict[label.value] = prob_dict.get(label.value, 0.0) + float(probs_arr[i])
        prob_dict = {k: round(v, 4) for k, v in prob_dict.items()}

        if prob_dict:
            best_label, best_mass = max(prob_dict.items(), key=lambda kv: kv[1])
        else:
            best_label, best_mass = RegimeState.UNKNOWN.value, 0.0

        state = (RegimeState(best_label)
                 if best_mass >= self.UNKNOWN_THRESHOLD else RegimeState.UNKNOWN)

        return RegimeResult(
            state      = state,
            probs      = prob_dict,
            confidence = round(best_mass, 4),
            world_vec  = x,
        )

    def _save(self) -> None:
        if self._gmm is None:
            return
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "means":  self._gmm.means_.tolist(),
            "vars":   self._gmm.covariances_.tolist(),
            "weights": self._gmm.weights_.tolist(),
            "labels": [l.value for l in self._labels],
        }
        MODEL_PATH.write_text(json.dumps(data, indent=2))

    def _load(self) -> None:
        if not MODEL_PATH.exists():
            return
        try:
            from sklearn.mixture import GaussianMixture
            data          = json.loads(MODEL_PATH.read_text())
            gmm           = GaussianMixture(n_components=self.N_COMPONENTS, covariance_type="diag")
            gmm.means_        = np.array(data["means"])
            gmm.covariances_  = np.array(data["vars"])
            gmm.weights_      = np.array(data["weights"])
            gmm.precisions_cholesky_ = np.array([
                1.0 / np.sqrt(cov) for cov in gmm.covariances_
            ])
            self._gmm    = gmm
            self._labels = [RegimeState(l) for l in data["labels"]]
        except Exception as e:
            log.warning(f"Failed to load GMM: {e}")
