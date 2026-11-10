"""
calibration_engine/scoring/metrics.py
All proper scoring rules and decompositions.
Every function is pure: (probs, outcomes) → scalar or dict.
"""
from __future__ import annotations
import numpy as np
from typing import NamedTuple


# ── Brier Score ──────────────────────────────────────────────────────────────

def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """
    Mean squared error between forecast probabilities and binary outcomes.
    Range: [0, 1]. Perfect = 0.0. Uninformed (always 0.5) = 0.25.
    """
    return float(np.mean((probs - outcomes) ** 2))


# ── Log Score ────────────────────────────────────────────────────────────────

def log_score(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-7) -> float:
    """
    Mean log probability assigned to the correct outcome.
    Higher is better. Perfect = 0.0. Clipped to avoid -inf.
    """
    p = np.clip(probs, eps, 1 - eps)
    return float(np.mean(
        outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)
    ))


# ── Expected Calibration Error ───────────────────────────────────────────────

def expected_calibration_error(
    probs: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    ECE: weighted mean |predicted_prob - observed_freq| across confidence bins.
    Range: [0, 1]. Perfect calibration = 0.0.
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece  = 0.0
    n    = len(probs)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        bin_conf = float(probs[mask].mean())
        bin_acc  = float(outcomes[mask].mean())
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)


# ── Reliability Diagram Data ─────────────────────────────────────────────────

class ReliabilityBin(NamedTuple):
    bin_centre:     float
    mean_predicted: float
    freq_actual:    float
    n:              int


def reliability_diagram(
    probs: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """
    Returns data for a reliability (calibration) diagram.
    Plot mean_predicted on x-axis, freq_actual on y-axis.
    Perfect calibration = points on the diagonal.
    """
    bins   = np.linspace(0.0, 1.0, n_bins + 1)
    result = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        result.append(ReliabilityBin(
            bin_centre     = round(float((lo + hi) / 2), 3),
            mean_predicted = round(float(probs[mask].mean()), 4),
            freq_actual    = round(float(outcomes[mask].mean()), 4),
            n              = int(mask.sum()),
        ))
    return result


# ── Murphy Decomposition ─────────────────────────────────────────────────────

class MurphyDecomposition(NamedTuple):
    uncertainty:  float   # o_bar * (1 - o_bar) — irreducible entropy of the events
    resolution:   float   # how much conditional outcome rates deviate from base rate
    reliability:  float   # mean squared gap between forecast and observed freq per bin
    brier_approx: float   # binned approx of Brier: uncertainty - resolution + reliability
                          # NOTE: converges to true Brier score as n_bins → ∞
                          # Use brier_score() for the exact value.


def murphy_decompose(
    probs: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 20,
) -> MurphyDecomposition:
    """
    Murphy (1973) decomposition of the Brier score.

    BS ≈ uncertainty - resolution + reliability

    - uncertainty:  irreducible — a property of the events, not the forecaster.
                    High when base rate is near 0.5.
    - resolution:   how discriminating the forecasts are. Higher = better.
                    Measures whether the forecaster assigns different probs
                    to events that actually resolve differently.
    - reliability:  calibration penalty. Lower = better.
                    Measures how much predicted probabilities deviate from
                    observed frequencies within each bin.

    The identity BS = uncertainty - resolution + reliability holds exactly
    in the continuous limit. With finite bins it is an approximation;
    use brier_score() for the exact value.

    Good forecasters: maximise resolution, minimise reliability.
    """
    o_bar       = float(outcomes.mean())
    uncertainty = o_bar * (1.0 - o_bar)
    n           = len(probs)

    # Use equal-frequency bins for better numerical stability
    percentiles = np.linspace(0, 100, n_bins + 1)
    bin_edges   = np.percentile(probs, percentiles)
    bin_edges[0]  -= 1e-9
    bin_edges[-1] += 1e-9

    resolution  = 0.0
    reliability = 0.0

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() < 2:
            continue
        n_k = mask.sum()
        p_k = float(probs[mask].mean())    # mean forecast in bin
        o_k = float(outcomes[mask].mean()) # observed freq in bin
        resolution  += (n_k / n) * (o_k - o_bar) ** 2
        reliability += (n_k / n) * (p_k - o_k)   ** 2

    brier_approx = round(uncertainty - resolution + reliability, 6)

    return MurphyDecomposition(
        uncertainty  = round(uncertainty,  6),
        resolution   = round(resolution,   6),
        reliability  = round(reliability,  6),
        brier_approx = brier_approx,
    )


# ── Overconfidence Index ─────────────────────────────────────────────────────

def overconfidence_index(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """
    Positive = overconfident (forecasts more extreme than outcomes warrant).
    Negative = underconfident.
    Near zero = well-calibrated.
    """
    return float(probs.mean() - outcomes.mean())


# ── Quantile / Interval Scores (continuous targets) ─────────────────────────

def pinball_loss(quantile: float, predicted: float, observed: float) -> float:
    """
    Pinball (quantile) loss for a single quantile forecast.
    Proper for the q-th quantile. Lower is better. Perfect = 0.0.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0,1), got {quantile}")
    diff = observed - predicted
    return float(max(quantile * diff, (quantile - 1.0) * diff))


def weighted_interval_score(quantiles: dict[float, float], observed: float) -> float:
    """
    WIS (Bracher et al. 2021) — the epidemic forecast-hub standard for
    quantile forecasts of continuous targets. Computed as 2x mean pinball
    loss over the quantile set, which is exactly the WIS when the set is
    symmetric around the median.

    quantiles: {level: predicted_value}, e.g. {0.05: 80, 0.5: 100, 0.95: 130}
    Lower is better. Perfect (all quantiles = observed) = 0.0.
    Units are the units of the target — only compare across forecasts
    of the same target.
    """
    if not quantiles:
        raise ValueError("quantiles must be non-empty")
    losses = [pinball_loss(q, v, observed) for q, v in quantiles.items()]
    return float(2.0 * np.mean(losses))


# ── Closing Line Value ───────────────────────────────────────────────────────

def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def clv_stats(
    p_sable: np.ndarray,
    p_market_open: np.ndarray,
    p_market_later: np.ndarray,
) -> dict:
    """
    Closing line value: did the market move TOWARD our forecast after we
    made it? A resolution-free skill signal (sports betting standard) —
    converges much faster than outcome-based scores.

    CLV per forecast = (logit(later) - logit(open)) * sign(p_sable - open).
    Positive = market moved our way. win_rate > 0.5 with a small sign-test
    p-value is evidence of lead time over the market.
    """
    mask = np.abs(p_sable - p_market_open) > 1e-9
    n    = int(mask.sum())

    if n > 0:
        ps, po, pl = p_sable[mask], p_market_open[mask], p_market_later[mask]
        movement   = _logit(pl) - _logit(po)
        clv        = movement * np.sign(ps - po)
        moved      = np.abs(movement) > 1e-9
        wins       = int((clv[moved] > 0).sum())
        n_moved    = int(moved.sum())
        mean_clv   = round(float(clv.mean()), 4)
    else:
        wins, n_moved, mean_clv = 0, 0, 0.0

    if n_moved > 0:
        from scipy.stats import binomtest
        sign_p   = round(float(binomtest(wins, n_moved, 0.5, alternative="greater").pvalue), 5)
        win_rate = round(wins / n_moved, 4)
    else:
        sign_p, win_rate = None, None

    return {
        "n":                n,
        "n_market_moved":   n_moved,
        "mean_clv_logodds": mean_clv,
        "win_rate":         win_rate,
        "sign_test_p":      sign_p,
    }


# ── Effective Sample Size ────────────────────────────────────────────────────

def effective_sample_size(scores: np.ndarray, max_lag: int | None = None) -> float:
    """
    Autocorrelation-adjusted sample size: n / (1 + 2·Σ ρ_k), summing positive
    autocorrelations up to the first non-positive lag.

    Weekly forecasts on the same index are serially correlated — nominal n
    overstates the evidence. Publish ESS-adjusted claims, not raw-n claims.
    """
    x = np.asarray(scores, dtype=float)
    n = len(x)
    if n < 3 or np.var(x) < 1e-12:
        return float(n)
    xc = x - x.mean()
    max_lag = max_lag or n // 2
    rho_sum = 0.0
    denom   = float(np.dot(xc, xc))
    for k in range(1, max_lag):
        rho = float(np.dot(xc[:-k], xc[k:])) / denom
        if rho <= 0:
            break
        rho_sum += rho
    return float(np.clip(n / (1.0 + 2.0 * rho_sum), 1.0, n))


# ── Edge Statistics ──────────────────────────────────────────────────────────

def edge_stats(
    p_sable: np.ndarray,
    p_market: np.ndarray,
    outcomes: np.ndarray,
) -> dict:
    """
    Computes how well SABLE's edge (p_sable - p_market) predicts outcomes.
    A positive mean_edge_when_correct indicates genuine alpha.
    """
    edge        = p_sable - p_market
    correct     = (
        ((edge > 0) & (outcomes == 1)) |
        ((edge < 0) & (outcomes == 0))
    )
    return {
        "mean_edge":              round(float(edge.mean()), 4),
        "mean_abs_edge":          round(float(np.abs(edge).mean()), 4),
        "directional_accuracy":   round(float(correct.mean()), 4),
        "mean_edge_when_correct": round(float(edge[correct].mean()) if correct.any() else 0.0, 4),
        "mean_edge_when_wrong":   round(float(edge[~correct].mean()) if (~correct).any() else 0.0, 4),
        "n_trades_above_4pct":    int((np.abs(edge) > 0.04).sum()),
    }
