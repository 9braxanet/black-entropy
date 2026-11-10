"""
sable/base_rates/retriever.py
Unified base rate lookup.
Priority: calibration engine DB → Metaculus DB → hardcoded defaults.
"""
from __future__ import annotations
import sqlite3
import logging
from pathlib import Path
from typing import Optional

from .taxonomy import EventType

log = logging.getLogger(__name__)

# Hardcoded priors from literature + Metaculus historical data
# (base_rate, effective_n) — used when both DBs are insufficient
FALLBACK_PRIORS: dict[str, tuple[float, int]] = {
    EventType.FED_RATE_DECISION:           (0.18, 60),
    EventType.ECONOMIC_INDICATOR_SURPRISE: (0.32, 250),
    EventType.GEOPOLITICAL_ESCALATION:     (0.22, 100),
    EventType.CORPORATE_EARNINGS_SURPRISE: (0.45, 600),
    EventType.REGULATORY_ACTION:           (0.28, 80),
    EventType.ELECTION_OUTCOME:            (0.50, 40),
    EventType.CENTRAL_BANK_COMMUNICATION:  (0.35, 50),
    EventType.MACRO_REGIME_SHIFT:          (0.12, 30),
    EventType.UNKNOWN:                     (0.30, 20),
}

MIN_N_CAL   = 10   # min resolved predictions in calibration DB to use it
MIN_N_META  = 15   # min questions in Metaculus DB to use it


class BaseRateRetriever:
    """
    Looks up historical base rates for a given event type.
    Checks three sources in priority order:
      1. Calibration engine DB (SABLE's own track record)
      2. Metaculus DB (community forecasting history)
      3. Hardcoded fallback priors
    """

    def __init__(
        self,
        calibration_db: Optional[Path] = None,
        metaculus_db:   Optional[Path] = None,
    ):
        self.cal_db  = calibration_db
        self.meta_db = metaculus_db

    def get(self, event_type: str) -> tuple[float, int]:
        """
        Returns (base_rate, effective_n).
        base_rate: prior probability of YES for this event type
        effective_n: how many observations this is based on (affects prior strength)
        """
        # 1. Own calibration history (highest trust — SABLE's actual track record)
        result = self._from_calibration(event_type)
        if result:
            log.debug(f"Base rate from calibration DB: {event_type} → {result}")
            return result

        # 2. Metaculus community history
        result = self._from_metaculus(event_type)
        if result:
            log.debug(f"Base rate from Metaculus DB: {event_type} → {result}")
            return result

        # 3. Hardcoded fallback
        et_enum = EventType(event_type) if event_type in EventType._value2member_map_ else EventType.UNKNOWN
        fallback = FALLBACK_PRIORS.get(et_enum, FALLBACK_PRIORS[EventType.UNKNOWN])
        log.debug(f"Base rate from fallback: {event_type} → {fallback}")
        return fallback

    def _from_calibration(self, event_type: str) -> Optional[tuple[float, int]]:
        if not self.cal_db or not self.cal_db.exists():
            return None
        try:
            conn = sqlite3.connect(str(self.cal_db))
            row  = conn.execute("""
                SELECT AVG(CAST(outcome AS REAL)) as rate, COUNT(*) as n
                FROM predictions
                WHERE outcome IS NOT NULL AND event_type = ?
            """, (event_type,)).fetchone()
            conn.close()
            if row and row[1] >= MIN_N_CAL:
                return round(float(row[0]), 4), int(row[1])
        except Exception as e:
            log.warning(f"Calibration DB lookup failed: {e}")
        return None

    def _from_metaculus(self, event_type: str) -> Optional[tuple[float, int]]:
        if not self.meta_db or not self.meta_db.exists():
            return None
        try:
            from .metaculus_loader import get_meta_conn
            # Map event_type to Metaculus category keywords
            category_map = {
                EventType.FED_RATE_DECISION:           "economics",
                EventType.ECONOMIC_INDICATOR_SURPRISE: "economics",
                EventType.GEOPOLITICAL_ESCALATION:     "geopolitics",
                EventType.ELECTION_OUTCOME:            "politics",
                EventType.REGULATORY_ACTION:           "law",
                EventType.MACRO_REGIME_SHIFT:          "economics",
            }
            et_enum  = EventType(event_type) if event_type in EventType._value2member_map_ else EventType.UNKNOWN
            category = category_map.get(et_enum)

            conn = get_meta_conn(self.meta_db)
            q    = """
                SELECT AVG(CAST(resolved AS REAL)) as rate, COUNT(*) as n
                FROM metaculus_questions
                WHERE resolved IS NOT NULL
            """
            params: list = []
            if category:
                q += " AND category LIKE ?"
                params.append(f"%{category}%")

            row = conn.execute(q, params).fetchone()
            conn.close()
            if row and row["n"] >= MIN_N_META:
                return round(float(row["rate"]), 4), int(row["n"])
        except Exception as e:
            log.warning(f"Metaculus DB lookup failed: {e}")
        return None

    def get_all(self) -> dict[str, tuple[float, int]]:
        """Returns base rates for all event types."""
        return {et.value: self.get(et.value) for et in EventType if et != EventType.UNKNOWN}
