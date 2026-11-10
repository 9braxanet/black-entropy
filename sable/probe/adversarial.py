"""
sable/probe/adversarial.py
Adversarial self-probe: generates counter-theses and scores their plausibility.
Implements Popperian self-falsification.
"""
from __future__ import annotations
import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional
from ..prediction.head import Forecast
from ..belief.kalman import WorldState

log = logging.getLogger(__name__)


@dataclass
class ProbeResult:
    contract_id:    str
    thesis_p:       float      # SABLE's current p_sable
    anti_thesis_p:  float      # implied probability if thesis is wrong
    plausibility:   float      # [0,1] — how plausible is the anti-thesis?
    conviction_adj: float      # adjusted p_sable after considering anti-thesis
    flag:           str        # 'HIGH_CONVICTION' | 'REVIEW' | 'LOW_CONVICTION'


class AdversarialProbe:
    """
    For each active forecast, generates the anti-thesis and scores it.
    If the anti-thesis is sufficiently plausible, conviction is reduced.

    Requires ≥200 resolved predictions in history before activating.
    Before that, returns identity (no adjustment).
    """

    PLAUSIBILITY_THRESHOLD = 0.35    # above this → flag for review
    MIN_HISTORY            = 200     # don't probe until track record established

    def __init__(self, calibration_db_path=None):
        self.db_path    = calibration_db_path
        self._n_resolved = None

    def _count_resolved(self) -> int:
        if self._n_resolved is not None:
            return self._n_resolved
        if self.db_path is None:
            return 0
        try:
            import sqlite3
            conn = sqlite3.connect(str(self.db_path))
            try:
                n = conn.execute("SELECT COUNT(*) FROM resolved").fetchone()[0]
            finally:
                conn.close()
            self._n_resolved = n
            return n
        except Exception as e:
            # Loud, not silent: a DB error here would otherwise disguise
            # itself as INSUFFICIENT_HISTORY forever.
            log.warning(f"AdversarialProbe: history count failed: {e}")
            return 0

    def probe(
        self,
        forecast:    Forecast,
        world_state: WorldState,
    ) -> ProbeResult:
        """
        Anti-thesis: what if the true probability is p_market, not p_sable?
        Plausibility is scored using the world state's uncertainty.
        """
        n = self._count_resolved()
        if n < self.MIN_HISTORY:
            return ProbeResult(
                contract_id    = forecast.contract_id,
                thesis_p       = forecast.p_sable,
                anti_thesis_p  = forecast.p_market or 0.5,
                plausibility   = 0.0,
                conviction_adj = forecast.p_sable,
                flag           = "INSUFFICIENT_HISTORY",
            )

        anti_p = forecast.p_market if forecast.p_market is not None else 0.5

        # Plausibility: higher world state uncertainty → anti-thesis more plausible
        ws_uncert    = min(world_state.uncertainty() / 20.0, 1.0)
        # Edge magnitude: large edge → anti-thesis less plausible
        edge_mag     = abs(forecast.edge or 0.0)
        edge_penalty = np.clip(edge_mag * 2.0, 0, 0.8)

        plausibility = float(np.clip(
            ws_uncert * (1.0 - edge_penalty) * (1.0 - forecast.confidence),
            0.0, 1.0
        ))

        # Conviction adjustment: blend toward anti-thesis if plausible
        blend        = plausibility * 0.3   # max 30% blend toward market price
        conviction_adj = float(
            forecast.p_sable * (1.0 - blend) + anti_p * blend
        )

        if plausibility > self.PLAUSIBILITY_THRESHOLD:
            flag = "LOW_CONVICTION"
        elif plausibility > 0.20:
            flag = "REVIEW"
        else:
            flag = "HIGH_CONVICTION"

        return ProbeResult(
            contract_id    = forecast.contract_id,
            thesis_p       = round(forecast.p_sable, 4),
            anti_thesis_p  = round(anti_p, 4),
            plausibility   = round(plausibility, 4),
            conviction_adj = round(conviction_adj, 4),
            flag           = flag,
        )
