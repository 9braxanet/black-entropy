"""
sim_agent_impact.py — simulate the 8-week credibility protocol twice:
baseline (human-only ops) vs. with the SABLE agent working the edges.

Drives the REAL stack: predictions + resolutions through the ledgered
write path into a fresh DB per scenario, CLV snapshots, and the
anytime-valid e-ticker. Forecast skill is IDENTICAL in both runs —
the agent changes throughput, latency, and coverage only:

                          baseline   with agent   mechanism
  questions / week            12         30       question_draft mission
  resolution recording lag  1-7 d      0-1 d      resolve_research mission
  market-match coverage      20%        45%       market_scout mission

Run: python sim_agent_impact.py
"""
from __future__ import annotations
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from calibration_engine.store.db import (
    get_conn, insert_prediction, resolve_prediction,
    insert_price_snapshot, PredictionRecord,
)
from calibration_engine.store.ledger import append_event, verify_chain
from calibration_engine.analysis.credibility import credibility_report
from calibration_engine.scoring.sequential import EValueTicker

DAYS        = 56                 # 8 weeks
T0          = datetime(2026, 7, 14, 6, 0, tzinfo=timezone.utc)
SABLE_NOISE = 0.08               # SABLE's forecast error vs truth (both runs)
MARKET_NOISE = 0.12              # market's error vs truth (both runs)

SCENARIOS = {
    "baseline": {
        "questions_per_week": 12,
        "resolution_lag_days": (1.0, 7.0),   # human sweep cadence
        "market_coverage": 0.20,             # manually matched contracts
        "agent": False,
    },
    "with_agent": {
        "questions_per_week": 30,
        "resolution_lag_days": (0.0, 1.0),   # daily resolve_research
        "market_coverage": 0.45,             # market_scout matches
        "agent": True,
    },
}

EVENT_TYPES = ["chokepoint.hormuz", "chokepoint.bab_el_mandeb",
               "port.strike", "sanctions.shipping"]


def clip01(x, lo=0.03, hi=0.97):
    return float(np.clip(x, lo, hi))


def run_scenario(name: str, cfg: dict, workdir: Path) -> dict:
    rng  = np.random.default_rng(42)
    conn = get_conn(workdir / f"{name}.db")

    # (record_day, p_sable, p_market, outcome) for the day-by-day ticker replay
    ticker_feed: list[tuple[float, float, float, int]] = []
    n_questions = 0
    lags        = []

    for day in range(DAYS):
        t_day = T0 + timedelta(days=day)

        # --- new questions arrive ---
        n_today = rng.poisson(cfg["questions_per_week"] / 7.0)
        for q in range(n_today):
            n_questions += 1
            cid      = f"{name}_q{n_questions}"
            truth    = float(rng.uniform(0.08, 0.92))
            horizon  = int(rng.integers(7, 22))          # resolves in 7-21 days
            matched  = rng.random() < cfg["market_coverage"]
            p_sable  = clip01(truth + rng.normal(0, SABLE_NOISE))
            p_market = clip01(truth + rng.normal(0, MARKET_NOISE)) if matched else None

            rec = PredictionRecord(
                contract_id = cid,
                venue       = "manifold" if matched else "internal",
                event_type  = EVENT_TYPES[n_questions % len(EVENT_TYPES)],
                p_sable     = p_sable,
                p_market    = p_market,
                t_forecast  = t_day.isoformat(),
            )
            insert_prediction(conn, rec)

            resolve_day = day + horizon
            lag         = float(rng.uniform(*cfg["resolution_lag_days"]))
            record_day  = resolve_day + lag
            outcome     = int(rng.random() < truth)

            # CLV snapshots for matched contracts: market drifts toward truth
            if matched:
                p_48 = clip01(p_market + 0.40 * (truth - p_market) + rng.normal(0, 0.03))
                p_7d = clip01(p_market + 0.65 * (truth - p_market) + rng.normal(0, 0.03))
                if record_day <= DAYS:          # snapshots only exist if still open/tracked
                    insert_price_snapshot(conn, rec.id, "t+48h", p_48)
                    if horizon >= 7:
                        insert_price_snapshot(conn, rec.id, "t+7d", p_7d)

            # resolution lands only if recorded inside the window
            if record_day <= DAYS:
                p_close = clip01(0.85 * outcome + 0.15 * (1 - outcome) + rng.normal(0, 0.05))
                resolve_prediction(conn, cid, outcome,
                                   p_market_close=p_close if matched else None)
                lags.append(lag)
                if matched:
                    ticker_feed.append((record_day, p_sable, p_market, outcome))

        # --- agent audit trail (scenario B only) ---
        if cfg["agent"]:
            append_event(conn, "AUDIT", {
                "mission": "resolve_research", "day": day,
                "model_fingerprint": "qwen2.5-7b-q4:sim", "status": "OK",
            })
            if day % 7 == 0:
                append_event(conn, "AUDIT", {
                    "mission": "market_scout", "day": day,
                    "model_fingerprint": "qwen2.5-7b-q4:sim", "status": "OK",
                })

    # --- day-by-day evidence replay (what the public ticker would show) ---
    ticker_feed.sort(key=lambda r: r[0])
    ticker  = EValueTicker()
    series  = []
    feed_i  = 0
    crossed = None
    for day in range(1, DAYS + 1):
        while feed_i < len(ticker_feed) and ticker_feed[feed_i][0] <= day:
            _, pf, pm, y = ticker_feed[feed_i]
            ticker.update(pf, pm, y)
            feed_i += 1
        series.append(round(ticker.evidence_odds, 3))
        if crossed is None and ticker.anytime_p <= 0.05:
            crossed = day

    report = credibility_report(conn)
    chain  = verify_chain(conn)
    conn.close()

    return {
        "scenario":            name,
        "questions_asked":     n_questions,
        "resolved_in_window":  report["binary"].get("n", 0),
        "mean_recording_lag":  round(float(np.mean(lags)), 2) if lags else None,
        "brier":               report["binary"].get("brier"),
        "ece":                 report["binary"].get("ece"),
        "n_effective":         report["binary"].get("n_effective"),
        "clv":                 report["clv"],
        "ticker":              report["evidence_ticker"]["overall"],
        "day_evidence_crossed": crossed,   # first day anytime_p <= 0.05
        "evidence_series":     series,
        "ledger_events":       chain["length"],
        "chain_ok":            chain["ok"],
    }


def mc_replication(cfg: dict, seed: int) -> dict:
    """One fast replication of the same generative process, no DB —
    used to separate the structural effect from single-run luck."""
    rng    = np.random.default_rng(seed)
    feed   = []
    n_res  = 0
    for day in range(DAYS):
        for _ in range(rng.poisson(cfg["questions_per_week"] / 7.0)):
            truth   = float(rng.uniform(0.08, 0.92))
            horizon = int(rng.integers(7, 22))
            matched = rng.random() < cfg["market_coverage"]
            p_f     = clip01(truth + rng.normal(0, SABLE_NOISE))
            p_m     = clip01(truth + rng.normal(0, MARKET_NOISE)) if matched else None
            if matched:
                rng.normal(0, 0.03); rng.normal(0, 0.03)   # keep draw stream aligned
            record_day = day + horizon + float(rng.uniform(*cfg["resolution_lag_days"]))
            outcome    = int(rng.random() < truth)
            if matched:
                rng.normal(0, 0.05)
            if record_day <= DAYS:
                n_res += 1
                if matched:
                    feed.append((record_day, p_f, p_m, outcome))

    feed.sort(key=lambda r: r[0])
    ticker, series, i, crossed = EValueTicker(), [], 0, None
    for day in range(1, DAYS + 1):
        while i < len(feed) and feed[i][0] <= day:
            _, pf, pm, y = feed[i]
            ticker.update(pf, pm, y)
            i += 1
        series.append(ticker.evidence_odds)
        if crossed is None and ticker.anytime_p <= 0.05:
            crossed = day
    return {
        "crossed_day":  crossed,
        "final_odds":   ticker.evidence_odds,
        "resolved":     n_res,
        "ticker_n":     ticker.n,
        "series":       series,
    }


def run_mc(cfg: dict, n_reps: int = 300) -> dict:
    reps = [mc_replication(cfg, seed) for seed in range(n_reps)]
    crossed      = [r["crossed_day"] for r in reps if r["crossed_day"] is not None]
    cross_rate   = len(crossed) / n_reps
    series_mat   = np.array([r["series"] for r in reps])
    return {
        "n_reps":               n_reps,
        "resolved_median":      int(np.median([r["resolved"] for r in reps])),
        "benchmarked_median":   int(np.median([r["ticker_n"] for r in reps])),
        "final_odds_median":    round(float(np.median([r["final_odds"] for r in reps])), 1),
        "final_odds_iqr":       [round(float(np.percentile([r["final_odds"] for r in reps], q)), 1)
                                 for q in (25, 75)],
        "crossed_within_56d":   round(cross_rate, 3),
        "crossed_day_median":   int(np.median(crossed)) if crossed else None,
        "median_series":        [round(float(x), 3) for x in np.median(series_mat, axis=0)],
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        results = {
            name: run_scenario(name, cfg, Path(tmp))
            for name, cfg in SCENARIOS.items()
        }
    mc = {name: run_mc(cfg) for name, cfg in SCENARIOS.items()}
    print(json.dumps({"full_stack_run": results, "monte_carlo": mc}, indent=2))


if __name__ == "__main__":
    main()
