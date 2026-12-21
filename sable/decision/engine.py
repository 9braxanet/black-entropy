"""
sable/decision/engine.py
Kelly position sizing, circuit breaker, and trade decision logic.
"""
from __future__ import annotations
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import numpy as np

from ..prediction.head import Forecast

log = logging.getLogger(__name__)

STATE_PATH = Path(__file__).parent.parent / "data" / "circuit_state.json"


# ── Kelly calculator ──────────────────────────────────────────────────────────

def kelly_fraction(
    p: float,
    q: float,
    b: float,
    fraction: float = 0.25,
) -> float:
    """
    Full Kelly: f* = (p·b - q) / b
    Fractional Kelly at 0.25 — conservative, avoids ruin on model error.
    p = win probability, q = 1-p, b = net odds on win (decimal odds - 1).
    Returns 0.0 if Kelly is negative (no edge).
    """
    f_star = (p * b - q) / max(b, 1e-9)
    return max(0.0, fraction * f_star)


def market_odds(p_market: float, direction: str) -> float:
    """
    Convert market price to net decimal odds for YES or NO.
    direction: 'YES' → buying YES, 'NO' → buying NO
    """
    eps = 1e-6
    if direction == "YES":
        return (1.0 - p_market) / max(p_market, eps)
    else:
        return p_market / max(1.0 - p_market, eps)


# ── Decision output ───────────────────────────────────────────────────────────

@dataclass
class Decision:
    contract_id:  str
    action:       str         # 'BUY_YES' | 'BUY_NO' | 'NO_TRADE' | 'HALT'
    stake_pct:    float       # fraction of bankroll to deploy
    stake_abs:    float       # absolute amount at current bankroll (account currency)
    edge:         float       # p_sable - p_market
    kelly_f:      float       # raw Kelly fraction before capping
    reason:       str         # human-readable reason for NO_TRADE/HALT
    timestamp:    str         = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


# ── Circuit breaker ───────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    Monitors peak-to-trough drawdown. Halts trading beyond the threshold.
    Requires manual reset (human-in-the-loop safety gate).
    """
    MAX_DRAWDOWN_PCT = 0.08    # 8% peak-to-trough triggers halt

    def __init__(self):
        self._peak:   float = 1.0
        self._open:   bool  = False
        self._pnl:    list[float] = []
        self._load()

    def _load(self) -> None:
        if STATE_PATH.exists():
            d = json.loads(STATE_PATH.read_text())
            self._peak = d.get("peak", 1.0)
            self._open = d.get("open", False)
            self._pnl  = d.get("pnl", [])

    def _save(self) -> None:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps({
            "peak": self._peak,
            "open": self._open,
            "pnl":  self._pnl[-50:],  # keep last 50
        }))

    @property
    def is_open(self) -> bool:
        return self._open

    def record_pnl(self, pnl_pct: float) -> None:
        """Record a P&L observation (fraction of bankroll)."""
        self._pnl.append(pnl_pct)
        cum = 1.0 + sum(self._pnl)
        if cum > self._peak:
            self._peak = cum
        drawdown = (self._peak - cum) / self._peak
        if drawdown > self.MAX_DRAWDOWN_PCT:
            newly_tripped = not self._open
            self._open = True
            log.critical(f"CIRCUIT BREAKER TRIPPED — drawdown {drawdown:.1%}")
            if newly_tripped:
                # Cross-package by design: a HALT is an operational event the
                # referee side owns. Fire-and-forget; no-op without a webhook.
                from calibration_engine.notify import notify
                notify("Circuit breaker tripped",
                       f"Drawdown {drawdown:.1%} exceeds "
                       f"{self.MAX_DRAWDOWN_PCT:.0%} — trading halted, "
                       f"manual reset required")
        self._save()

    def reset(self) -> None:
        """Manual reset — requires explicit call, not automatic."""
        self._open = False
        self._peak = 1.0 + sum(self._pnl)
        log.warning("Circuit breaker manually reset")
        self._save()


# ── Decision engine ───────────────────────────────────────────────────────────

class DecisionEngine:

    # Class-level defaults; per-instance values come from config.json so
    # "raise min_edge to 0.06 for first live run" actually does something.
    MIN_EDGE       = 0.05    # minimum |p_sable - p_market| to consider trading
    MIN_CONFIDENCE = 0.40    # minimum SABLE confidence to trade
    MAX_STAKE_PCT  = 0.04    # hard cap: never more than 4% of bankroll per contract
    MIN_STAKE_PCT  = 0.005   # minimum meaningful stake
    KELLY_FRACTION = 0.25    # fractional Kelly — do not increase (SEED_NOTES invariant #5)

    def __init__(
        self,
        bankroll:       float = 10_000.0,
        min_edge:       Optional[float] = None,
        max_stake_pct:  Optional[float] = None,
        kelly_fraction: Optional[float] = None,
        min_confidence: Optional[float] = None,
    ):
        self.bankroll       = bankroll
        self.min_edge       = min_edge       if min_edge       is not None else self.MIN_EDGE
        self.max_stake_pct  = max_stake_pct  if max_stake_pct  is not None else self.MAX_STAKE_PCT
        self.kelly_frac     = kelly_fraction if kelly_fraction is not None else self.KELLY_FRACTION
        self.min_confidence = min_confidence if min_confidence is not None else self.MIN_CONFIDENCE
        self.circuit        = CircuitBreaker()

    def decide(self, forecast: Forecast) -> Decision:
        """Main decision function. Returns a Decision for a given Forecast."""

        # Hard gate: circuit breaker
        if self.circuit.is_open:
            return Decision(
                contract_id = forecast.contract_id,
                action      = "HALT",
                stake_pct   = 0.0,
                stake_abs   = 0.0,
                edge        = forecast.edge or 0.0,
                kelly_f     = 0.0,
                reason      = "Circuit breaker open — awaiting manual review",
            )

        # Require p_market to compute edge
        if forecast.p_market is None:
            return Decision(
                contract_id = forecast.contract_id,
                action      = "NO_TRADE",
                stake_pct   = 0.0,
                stake_abs   = 0.0,
                edge        = 0.0,
                kelly_f     = 0.0,
                reason      = "No market price available",
            )

        edge = forecast.p_sable - forecast.p_market

        # Edge threshold
        if abs(edge) < self.min_edge:
            return Decision(
                contract_id = forecast.contract_id,
                action      = "NO_TRADE",
                stake_pct   = 0.0,
                stake_abs   = 0.0,
                edge        = round(edge, 4),
                kelly_f     = 0.0,
                reason      = f"Edge {edge:.3f} below threshold {self.min_edge}",
            )

        # Confidence threshold
        if forecast.confidence < self.min_confidence:
            return Decision(
                contract_id = forecast.contract_id,
                action      = "NO_TRADE",
                stake_pct   = 0.0,
                stake_abs   = 0.0,
                edge        = round(edge, 4),
                kelly_f     = 0.0,
                reason      = f"Confidence {forecast.confidence:.2f} below threshold",
            )

        # Determine direction
        direction = "YES" if edge > 0 else "NO"
        p_win     = forecast.p_sable if edge > 0 else (1.0 - forecast.p_sable)
        b         = market_odds(forecast.p_market, direction)
        kf        = kelly_fraction(p_win, 1.0 - p_win, b, fraction=self.kelly_frac)

        stake_pct = float(np.clip(kf, self.MIN_STAKE_PCT, self.max_stake_pct))
        stake_abs = round(stake_pct * self.bankroll, 2)

        return Decision(
            contract_id = forecast.contract_id,
            action      = f"BUY_{direction}",
            stake_pct   = round(stake_pct, 4),
            stake_abs   = stake_abs,
            edge        = round(edge, 4),
            kelly_f     = round(kf, 4),
            reason      = "Edge and confidence thresholds met",
        )
