"""
sable/signals/correlation_scanner.py
Computes rolling cross-asset correlation matrices from free price data.
Detects when correlations break from their 90-day baseline.
Feeds dimensions 25–29 of the SABLE world state vector.

Data source: yfinance (free, no API key required)
Tickers: SPY, TLT, GLD, UUP (USD), USO (Oil), HYG (Credit), EEM (EM)
"""
from __future__ import annotations
import logging
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger(__name__)

# Ticker definitions
TICKERS = {
    "equity":  "SPY",
    "bond":    "TLT",
    "gold":    "GLD",
    "usd":     "UUP",
    "oil":     "USO",
    "credit":  "HYG",
    "em":      "EEM",
}

# Correlation pairs mapped to world state dimensions
CORRELATION_PAIRS: list[tuple[str, str, int, str]] = [
    # (asset_a, asset_b, world_state_dim, name)
    ("equity", "bond",   25, "equity_bond_corr"),
    ("usd",    "em",     26, "usd_em_corr"),
    ("gold",   "usd",    27, "gold_usd_corr"),
    ("oil",    "equity", 28, "oil_equity_corr"),
    ("credit", "equity", 29, "credit_equity_corr"),
]

ROLLING_WINDOW  = 20   # days for current correlation
BASELINE_WINDOW = 90   # days for baseline correlation
BREAK_THRESHOLD = 0.25 # abs(current - baseline) > this = correlation break


@dataclass
class CorrelationSignal:
    name:       str
    dim:        int           # world state dimension index
    current:    float         # rolling correlation (ROLLING_WINDOW days)
    baseline:   float         # rolling correlation (BASELINE_WINDOW days)
    norm_value: float         # [0,1] for world state update
    break_flag: bool          # True if correlation has broken from baseline
    confidence: float
    timestamp:  str


def _normalise_corr(corr: float) -> float:
    """Map correlation [-1, 1] → [0, 1] for world state update."""
    return float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0))


def _fetch_returns(tickers: list[str], period: str = "6mo") -> Optional[object]:
    """Fetch adjusted close prices and compute daily returns. Returns DataFrame or None."""
    try:
        import yfinance as yf
        import pandas as pd
        data = yf.download(tickers, period=period, auto_adjust=True, progress=False)
        if data.empty:
            return None
        if isinstance(data.columns, pd.MultiIndex):
            prices = data["Close"]
        else:
            prices = data
        return prices.pct_change().dropna()
    except ImportError:
        log.warning("yfinance not installed — correlation signals unavailable. pip install yfinance")
        return None
    except Exception as e:
        log.warning(f"yfinance fetch failed: {e}")
        return None


class CorrelationScanner:
    """
    Computes rolling cross-asset correlations and detects breaks.
    Falls back to neutral signals (0.5) if yfinance unavailable.
    """

    def __init__(self):
        self._cache: Optional[list[CorrelationSignal]] = None
        self._cache_ts: Optional[str] = None

    def scan(self) -> list[CorrelationSignal]:
        """
        Returns a list of CorrelationSignal for each pair in CORRELATION_PAIRS.
        Results are cached for the same calendar day.
        """
        today = datetime.now(timezone.utc).date().isoformat()
        if self._cache and self._cache_ts == today:
            return self._cache

        tickers_list = list(TICKERS.values())
        returns = _fetch_returns(tickers_list, period="6mo")
        signals = []

        if returns is None:
            # Return neutral signals for all pairs — but do NOT cache them:
            # one failed fetch must not poison the rest of the day.
            log.warning("CorrelationScanner: using neutral fallback signals (uncached)")
            for asset_a, asset_b, dim, name in CORRELATION_PAIRS:
                signals.append(CorrelationSignal(
                    name       = name,
                    dim        = dim,
                    current    = 0.0,
                    baseline   = 0.0,
                    norm_value = 0.5,
                    break_flag = False,
                    confidence = 0.1,   # low confidence — no real data
                    timestamp  = datetime.now(timezone.utc).isoformat(),
                ))
            return signals

        ts = datetime.now(timezone.utc).isoformat()

        for asset_a, asset_b, dim, name in CORRELATION_PAIRS:
            ticker_a = TICKERS.get(asset_a)
            ticker_b = TICKERS.get(asset_b)

            try:
                if ticker_a not in returns.columns or ticker_b not in returns.columns:
                    raise KeyError(f"Missing ticker: {ticker_a} or {ticker_b}")

                r_a = returns[ticker_a].dropna()
                r_b = returns[ticker_b].dropna()

                # Align
                aligned = r_a.to_frame("a").join(r_b.to_frame("b"), how="inner").dropna()
                if len(aligned) < ROLLING_WINDOW + 5:
                    raise ValueError("Insufficient data for correlation")

                arr_a = aligned["a"].values
                arr_b = aligned["b"].values

                # Current correlation (last ROLLING_WINDOW days)
                c_a = arr_a[-ROLLING_WINDOW:]
                c_b = arr_b[-ROLLING_WINDOW:]
                current_corr = float(np.corrcoef(c_a, c_b)[0, 1])

                # Baseline correlation (last BASELINE_WINDOW days, if available)
                base_len = min(BASELINE_WINDOW, len(arr_a))
                b_a = arr_a[-base_len:]
                b_b = arr_b[-base_len:]
                baseline_corr = float(np.corrcoef(b_a, b_b)[0, 1])

                break_flag  = abs(current_corr - baseline_corr) > BREAK_THRESHOLD
                norm        = _normalise_corr(current_corr)
                confidence  = 0.85 if not break_flag else 0.70  # lower conf during breaks

                signals.append(CorrelationSignal(
                    name       = name,
                    dim        = dim,
                    current    = round(current_corr,  4),
                    baseline   = round(baseline_corr, 4),
                    norm_value = round(norm, 4),
                    break_flag = break_flag,
                    confidence = confidence,
                    timestamp  = ts,
                ))

                if break_flag:
                    log.warning(
                        f"CORRELATION BREAK: {name} current={current_corr:.3f} "
                        f"vs baseline={baseline_corr:.3f}"
                    )

            except Exception as e:
                log.warning(f"CorrelationScanner: {name} failed: {e}")
                signals.append(CorrelationSignal(
                    name       = name, dim = dim,
                    current    = 0.0, baseline = 0.0,
                    norm_value = 0.5, break_flag = False,
                    confidence = 0.1, timestamp = ts,
                ))

        self._cache    = signals
        self._cache_ts = today
        return signals

    def any_breaks(self) -> bool:
        """True if any correlation pair has broken from baseline."""
        return any(s.break_flag for s in self.scan())

    def break_summary(self) -> list[str]:
        """Returns names of all pairs currently showing correlation breaks."""
        return [s.name for s in self.scan() if s.break_flag]
