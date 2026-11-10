"""
calibration_engine/feedback/recalibrator.py
Platt scaling + domain weight adjustment + feedback bus.
"""
from __future__ import annotations
import json
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional
from pathlib import Path

WEIGHTS_PATH = Path(__file__).parent.parent / "data" / "domain_weights.json"
BUS_PATH     = Path(__file__).parent.parent / "data" / "feedback_bus.jsonl"


# ── Platt Scaler ─────────────────────────────────────────────────────────────

@dataclass
class PlattParams:
    a: float = 1.0    # slope — close to 1.0 = well calibrated
    b: float = 0.0    # intercept — close to 0.0 = well calibrated
    n_fit: int = 0    # number of samples used to fit


def fit_platt(p_raw: np.ndarray, outcomes: np.ndarray) -> PlattParams:
    """
    Fits sigmoid: P(y=1) = 1 / (1 + exp(-(a * logit(p) + b)))
    Requires scikit-learn. Returns PlattParams(a, b, n_fit).
    Min 20 samples; returns identity params if insufficient data.
    """
    if len(p_raw) < 20:
        return PlattParams(a=1.0, b=0.0, n_fit=len(p_raw))

    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        return PlattParams(a=1.0, b=0.0, n_fit=len(p_raw))

    eps    = 1e-7
    p_clip = np.clip(p_raw, eps, 1 - eps)
    logits = np.log(p_clip / (1 - p_clip)).reshape(-1, 1)

    clf = LogisticRegression(C=1e6, fit_intercept=True, solver="lbfgs")
    clf.fit(logits, outcomes)

    return PlattParams(
        a     = float(clf.coef_[0][0]),
        b     = float(clf.intercept_[0]),
        n_fit = len(p_raw),
    )


def apply_platt(p_raw: np.ndarray, params: PlattParams) -> np.ndarray:
    """Apply fitted Platt params to recalibrate raw probabilities."""
    eps    = 1e-7
    p_clip = np.clip(p_raw, eps, 1 - eps)
    logits = np.log(p_clip / (1 - p_clip))
    return 1.0 / (1.0 + np.exp(-(params.a * logits + params.b)))


# ── Domain Weight Manager ─────────────────────────────────────────────────────

class DomainWeightManager:
    """
    Tracks per-domain confidence multipliers.
    Domains where SABLE is systematically overconfident get weight < 1.
    Domains with strong track record get weight up to 1.5.
    """
    DEFAULT_WEIGHT = 1.0
    MIN_WEIGHT     = 0.4
    MAX_WEIGHT     = 1.5

    def __init__(self, path: Optional[Path] = None):
        # Resolve WEIGHTS_PATH at call time so tests can monkeypatch it.
        self.path    = path or WEIGHTS_PATH
        self.weights = self._load()

    def _load(self) -> dict[str, float]:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.weights, indent=2))

    def get(self, domain: str) -> float:
        return self.weights.get(domain, self.DEFAULT_WEIGHT)

    def update(self, domain: str, brier: float, baseline_brier: float = 0.20) -> float:
        """
        Sets domain weight from the Brier score relative to baseline.
        Better than baseline → weight above 1. Worse → below 1.

        Stateless in brier: the weight is a direct mapping of the current
        score, NOT an increment on the stored weight — the recalibration
        job runs daily on the same cumulative resolved set, so an
        integrator would ratchet every domain to a bound within weeks.
        """
        new_w = float(np.clip(
            1.0 + (baseline_brier - brier) * 2.0,
            self.MIN_WEIGHT, self.MAX_WEIGHT,
        ))
        self.weights[domain] = round(new_w, 4)
        self.save()
        return new_w


# ── Feedback Bus ─────────────────────────────────────────────────────────────

@dataclass
class FeedbackEvent:
    domain:       str
    platt_a:      float
    platt_b:      float
    domain_weight: float
    brier:        float
    ece:          float
    n_samples:    int
    timestamp:    str


class FeedbackBus:
    """
    Writes recalibration events to a JSONL file that SABLE's
    prediction head reads on startup and after each run cycle.
    """
    def __init__(self, path: Optional[Path] = None):
        # Resolve BUS_PATH at call time so tests can monkeypatch it.
        self.path = path or BUS_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: FeedbackEvent) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(asdict(event)) + "\n")

    def _events(self):
        """Parses the bus, skipping malformed or foreign-schema lines —
        one bad line must never break every reader of an append-only file."""
        known = set(FeedbackEvent.__dataclass_fields__)
        for line in self.path.read_text().splitlines():
            try:
                e = json.loads(line)
                yield FeedbackEvent(**{k: e[k] for k in known if k in e})
            except Exception:
                continue

    def latest(self, domain: str) -> Optional[FeedbackEvent]:
        """Returns most recent feedback event for a domain."""
        if not self.path.exists():
            return None
        events = [e for e in self._events() if e.domain == domain]
        return events[-1] if events else None

    def all_domains(self) -> dict[str, FeedbackEvent]:
        """Returns latest event per domain."""
        if not self.path.exists():
            return {}
        return {e.domain: e for e in self._events()}
