"""
calibration_engine/scoring/sequential.py
Anytime-valid sequential skill test — the "evidence ticker".

Likelihood-ratio e-process: after each resolved binary forecast,
    E_n = Π  p_ours(y_i) / p_bench(y_i)
Under the null "the benchmark probabilities are the true conditional
probabilities", E_n is a nonnegative martingale with E[E_n] = 1, so by
Ville's inequality  P(sup_n E_n ≥ 1/α) ≤ α. That makes
    anytime_p = 1 / max_n E_n
a p-value that is valid at EVERY peek — publishable as a live ticker
with no fixed-N commitment and no p-hacking exposure.

Validity conditions (enforced upstream, documented in KNOWNS.md):
  1. Forecasts must be committed BEFORE outcomes are knowable
     (the append-only ledger provides this).
  2. The benchmark must be recorded at forecast time (p_market at t_forecast,
     or a pre-registered base rate when no market exists).
"""
from __future__ import annotations
import math
import logging
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)

EPS = 1e-4   # probability clip — bounds single-update log-LR to ±log(1/EPS)


@dataclass
class EValueTicker:
    """
    One e-process. Instantiate per scope (overall, or one per event domain).

    hedge: fraction of the benchmark mixed into our forecast before scoring.
    0.0 = test our raw forecast. A small hedge (e.g. 0.2) trades peak growth
    for robustness: one confidently-wrong forecast can no longer crater the
    process. Choose once, pre-register, never change mid-stream.
    """
    hedge:      float = 0.0
    n:          int   = 0
    log_e:      float = 0.0
    max_log_e:  float = 0.0

    def __post_init__(self):
        if not 0.0 <= self.hedge < 1.0:
            raise ValueError(f"hedge must be in [0,1), got {self.hedge}")

    def update(self, p_ours: float, p_bench: float, outcome: int) -> float:
        """Feed one resolved forecast. Returns the running e-value."""
        if outcome not in (0, 1):
            raise ValueError(f"outcome must be 0 or 1, got {outcome}")

        p_used = (1.0 - self.hedge) * p_ours + self.hedge * p_bench
        p_used = min(max(p_used, EPS), 1.0 - EPS)
        p_b    = min(max(p_bench, EPS), 1.0 - EPS)

        num = p_used if outcome == 1 else 1.0 - p_used
        den = p_b    if outcome == 1 else 1.0 - p_b

        self.log_e     += math.log(num / den)
        self.max_log_e  = max(self.max_log_e, self.log_e)
        self.n         += 1
        return self.e_value

    @property
    def e_value(self) -> float:
        return math.exp(self.log_e)

    @property
    def anytime_p(self) -> float:
        """Valid at every peek. Ville: P(ever reaching this evidence | null) ≤ p."""
        return min(1.0, math.exp(-self.max_log_e))

    @property
    def evidence_odds(self) -> float:
        """'1 in X that this track record is luck.' X = max e-value reached."""
        return max(1.0, math.exp(self.max_log_e))

    def to_dict(self) -> dict:
        return {
            "hedge":     self.hedge,
            "n":         self.n,
            "log_e":     self.log_e,
            "max_log_e": self.max_log_e,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EValueTicker":
        return cls(**d)


class TickerBook:
    """
    Overall ticker plus one per event domain. In-memory only — the ledger
    and calibration DB are the single source of truth, and the book is
    rebuilt deterministically from resolution history (see
    analysis/credibility.py). A persisted copy would be a second mutable
    track record that can silently diverge from the auditable one.
    """

    def __init__(self, hedge: float = 0.0):
        self.overall = EValueTicker(hedge=hedge)
        self.domains: dict[str, EValueTicker] = {}

    @property
    def hedge(self) -> float:
        return self.overall.hedge

    def record(
        self,
        p_ours: float,
        p_bench: float,
        outcome: int,
        domain: Optional[str] = None,
    ) -> None:
        self.overall.update(p_ours, p_bench, outcome)
        if domain:
            self.domains.setdefault(
                domain, EValueTicker(hedge=self.hedge)
            ).update(p_ours, p_bench, outcome)

    def report(self) -> dict:
        def row(t: EValueTicker) -> dict:
            return {
                "n":             t.n,
                "e_value":       round(t.e_value, 3),
                "anytime_p":     round(t.anytime_p, 5),
                "evidence_odds": round(t.evidence_odds, 1),
            }
        return {
            "overall": row(self.overall),
            "domains": {k: row(v) for k, v in sorted(self.domains.items())},
        }
