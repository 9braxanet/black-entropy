"""
sable/run.py
Main SABLE run loop.
Runs as a scheduled job (cron / APScheduler).
Cycle: collect → validate → update belief → classify regime →
       predict → probe → decide → log to calibration engine
"""
from __future__ import annotations
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from sable.belief.kalman import KalmanBeliefUpdater, WorldState, SIGNAL_INDEX, SIGNAL_NOISE, DEFAULT_NOISE
from sable.signals.collectors import collect_macro_signals
from sable.signals.correlation_scanner import CorrelationScanner
from sable.regime.classifier import RegimeClassifier
from sable.prediction.head import PredictionHead, EVENT_TYPES
from sable.decision.engine import DecisionEngine, Decision
from sable.probe.adversarial import AdversarialProbe
from calibration_engine.store.db import get_conn, insert_prediction, PredictionRecord

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("sable.run")

DATA_DIR   = Path(__file__).parent / "data"
STATE_FILE = DATA_DIR / "world_state.json"
CAL_DB     = Path(__file__).parent.parent / "calibration_engine" / "data" / "calibration.db"
FEEDBACK   = Path(__file__).parent.parent / "calibration_engine" / "data" / "feedback_bus.jsonl"
CONFIG     = Path(__file__).parent / "config.json"


def load_config() -> dict:
    defaults = {
        "bankroll":       10000.0,
        "min_edge":       0.05,
        "max_stake_pct":  0.04,
        "kelly_fraction": 0.25,
        "paper_mode":     True,     # True = no live trades, log only
    }
    if CONFIG.exists():
        overrides = json.loads(CONFIG.read_text())
        defaults.update(overrides)
    # API keys from config reach the collectors via env (env wins if set)
    import os
    for cfg_key, env_key in (("fred_api_key", "FRED_API_KEY"),
                             ("kalshi_api_key", "KALSHI_API_KEY")):
        if defaults.get(cfg_key) and not os.getenv(env_key):
            os.environ[env_key] = defaults[cfg_key]
    return defaults


def load_world_state(dim: int = 50) -> WorldState:
    if STATE_FILE.exists():
        try:
            return WorldState.from_dict(json.loads(STATE_FILE.read_text()))
        except Exception as e:
            log.warning(f"Failed to load world state: {e} — initialising fresh")
    return WorldState(dim=dim)


def save_world_state(state: WorldState) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state.to_dict()))


def get_active_contracts() -> list[dict]:
    """
    Returns open contracts to forecast.
    In production: pulled from calibration DB (predictions with outcome=NULL).
    At seed stage: reads from a hand-maintained contracts.json file.
    """
    contracts_path = DATA_DIR / "contracts.json"
    if contracts_path.exists():
        return json.loads(contracts_path.read_text())
    # Seed example contracts
    return [
        {
            "contract_id": "manifold_fed_sep_2025",
            "event_type":  "fed_rate_decision",
            "venue":       "manifold",
            "p_market":    0.35,
            "question":    "Will the Fed cut rates in September 2025?",
        },
        {
            "contract_id": "manifold_recession_2025",
            "event_type":  "macro_regime_shift",
            "venue":       "manifold",
            "p_market":    0.28,
            "question":    "Will the US enter recession in 2025?",
        },
    ]


def run_cycle(config: dict) -> list[dict]:
    """
    Single SABLE run cycle. Returns list of Decision dicts.
    """
    log.info("=== SABLE cycle start ===")
    t_start = time.time()

    # 1. Load world state
    state   = load_world_state()
    updater = KalmanBeliefUpdater(dim=state.dim)
    updater.predict(state)   # time update

    # 2. Collect signals
    log.info("Collecting macro signals...")
    signals = collect_macro_signals()
    log.info(f"Collected {len(signals)} signals")

    # 3. Update belief state with each signal.
    # Raw SIGNAL_NOISE goes in untouched — trust (source grade) and
    # confidence (observation quality) are applied inside the QC layer so
    # its telemetry reports the true total inflation. Every signal —
    # assimilated or dropped — is archived: raw inputs are training data
    # for future house models (see signal_archive in schema.sql).
    ts = datetime.now(timezone.utc).isoformat()
    archive_rows: list[dict] = []

    for sig in signals:
        idx = SIGNAL_INDEX.get(sig.name)
        if idx is None:
            log.warning(f"Signal '{sig.name}' has no SIGNAL_INDEX mapping — dropped")
            qc_action = "DROPPED"
        else:
            updater.update_scalar(
                state, sig.norm_value, idx,
                SIGNAL_NOISE.get(sig.name, DEFAULT_NOISE), ts,
                source_grade = sig.source_grade,
                confidence   = max(sig.confidence, 0.1),
                source       = f"{sig.source}:{sig.name}",
            )
            qc_action = updater.last_qc.action
        archive_rows.append({
            "name": sig.name, "raw_value": sig.raw_value,
            "norm_value": sig.norm_value, "confidence": sig.confidence,
            "source": sig.source, "source_grade": sig.source_grade,
            "payload_hash": sig.payload_hash, "qc_action": qc_action,
        })

    # 3b. Cross-asset correlation signals (dims 25-29)
    from sable.signals.collectors import provenance_hash
    for cs in CorrelationScanner().scan():
        if cs.confidence <= 0.1:
            qc_action = "DROPPED"   # fallback/neutral — nothing to assimilate
        else:
            updater.update_scalar(
                state, cs.norm_value, cs.dim, DEFAULT_NOISE, ts,
                source_grade = "B",
                confidence   = cs.confidence,
                source       = f"yfinance:{cs.name}",
            )
            qc_action = updater.last_qc.action
        archive_rows.append({
            "name": cs.name, "raw_value": cs.current,
            "norm_value": cs.norm_value, "confidence": cs.confidence,
            "source": "yfinance", "source_grade": "B",
            "payload_hash": provenance_hash(
                {"name": cs.name, "current": cs.current, "baseline": cs.baseline}),
            "qc_action": qc_action,
        })

    qc = updater.qc_summary()
    log.info(
        f"Belief state updated — uncertainty: {state.uncertainty():.3f} "
        f"QC: {qc['ACCEPT']} accepted, {qc['INFLATE']} inflated, {qc['REJECT']} rejected"
    )

    # 4. Classify regime
    classifier = RegimeClassifier()
    regime_result = classifier.classify(state.x)
    log.info(f"Regime: {regime_result.state.value} (confidence {regime_result.confidence:.2f})")

    # 5. Load feedback from calibration engine
    head = PredictionHead(CAL_DB if CAL_DB.exists() else None)
    if FEEDBACK.exists():
        head.load_feedback(FEEDBACK)

    # 6. Decision engine — thresholds come from config, not hardcoded
    engine = DecisionEngine(
        bankroll       = config["bankroll"],
        min_edge       = config["min_edge"],
        max_stake_pct  = config["max_stake_pct"],
        kelly_fraction = config["kelly_fraction"],
    )
    _ = engine.circuit.is_open   # ensure loaded
    probe  = AdversarialProbe(CAL_DB if CAL_DB.exists() else None)

    # 7. Forecast + decide for each active contract.
    # One calibration connection for the whole cycle; get_conn creates the
    # DB + schema on first run, so forecasts are recorded from day one.
    contracts = get_active_contracts()
    decisions  = []
    try:
        cal_conn = get_conn(CAL_DB)
    except Exception as e:
        log.warning(f"Calibration DB unavailable — forecasts not persisted: {e}")
        cal_conn = None

    # Persist this cycle's raw signal snapshot (training-data flywheel)
    if cal_conn is not None and archive_rows:
        try:
            from calibration_engine.store.db import archive_signals
            n_arch = archive_signals(cal_conn, ts, archive_rows)
            log.info(f"Archived {n_arch} signals for cycle {ts}")
        except Exception as e:
            log.warning(f"Signal archive failed: {e}")

    for c in contracts:
        event_type = c.get("event_type", "economic_indicator_surprise")
        p_market   = c.get("p_market")

        # Generate forecast
        forecast = head.predict(
            contract_id = c["contract_id"],
            event_type  = event_type,
            world_state = state,
            regime      = regime_result.state,
            p_market    = p_market,
        )

        # Adversarial probe
        probe_result = probe.probe(forecast, state)
        if probe_result.flag == "LOW_CONVICTION":
            log.warning(f"Low conviction on {c['contract_id']} — anti-thesis plausibility {probe_result.plausibility:.2f}")
            forecast.p_sable    = probe_result.conviction_adj
            forecast.confidence *= 0.7
            if p_market is not None:
                forecast.edge = round(forecast.p_sable - p_market, 4)

        # Decision
        decision = engine.decide(forecast)
        decisions.append({
            "contract_id":  c["contract_id"],
            "question":     c.get("question", ""),
            "p_sable":      forecast.p_sable,
            "p_market":     p_market,
            "edge":         forecast.edge,
            "regime":       regime_result.state.value,
            "action":       decision.action,
            "stake_pct":    decision.stake_pct,
            "stake_abs":    decision.stake_abs,
            "probe_flag":   probe_result.flag,
            "paper_mode":   config["paper_mode"],
            "timestamp":    ts,
        })

        log.info(
            f"  {c['contract_id']}: p_sable={forecast.p_sable:.3f} "
            f"p_market={p_market} → {decision.action} "
            f"stake={decision.stake_pct:.1%} [{probe_result.flag}]"
        )

        # Log forecast to calibration engine via its own write path
        # (insert_prediction appends the FORECAST event to the hash-chained
        # ledger — never write raw SQL against the calibration DB).
        if cal_conn is not None:
            try:
                insert_prediction(cal_conn, PredictionRecord(
                    contract_id = c["contract_id"],
                    venue       = c.get("venue", "manifold"),
                    event_type  = event_type,
                    p_sable     = forecast.p_sable,
                    ci_lo       = forecast.ci_lo,
                    ci_hi       = forecast.ci_hi,
                    p_market    = p_market,
                    t_forecast  = ts,
                    regime      = regime_result.state.value,
                    # The feature snapshot future house models train on —
                    # a forecast without its world state is a lost example.
                    world_state_vec = state.x.tolist(),
                    metadata    = {
                        "question":     c.get("question", ""),
                        "probe":        probe_result.flag,
                        "regime_probs": regime_result.probs,
                        "qc":           updater.qc_summary(),
                        "signal_count": len(signals),
                    },
                ))
            except Exception as e:
                log.warning(f"Failed to log to calibration DB: {e}")

    if cal_conn is not None:
        cal_conn.close()

    # 8. Persist world state
    save_world_state(state)

    elapsed = round(time.time() - t_start, 2)
    log.info(f"=== SABLE cycle complete in {elapsed}s — {len(decisions)} contracts processed ===")
    return decisions


if __name__ == "__main__":
    cfg = load_config()
    results = run_cycle(cfg)
    print(json.dumps(results, indent=2))
