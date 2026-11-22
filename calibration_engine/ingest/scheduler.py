"""
calibration_engine/ingest/scheduler.py
APScheduler wrapper that keeps both systems running autonomously.

Jobs:
  - Every 30 min:  ResolutionWatcher.watch()   — checks for resolved contracts
  - Every 60 min:  ContractSeeder.refresh()    — updates p_market, adds new contracts
  - Every 60 min:  SnapshotWatcher.snapshot()  — T+48h / T+7d CLV price captures
  - Daily 06:00:   sable/run.py cycle           — full SABLE prediction cycle
  - Daily 08:00:   recalibrate all domains      — Platt + domain weight update
  - Weekly Mon:    ContractSeeder.seed()        — full re-seed from Manifold

Run:
    python -m calibration_engine.ingest.scheduler

Logs to: calibration_engine/data/scheduler.log
"""
from __future__ import annotations
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(__file__).parent.parent / "data" / "scheduler.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(str(LOG_PATH)),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("scheduler")


# ── Job functions ─────────────────────────────────────────────────────────────

def job_resolve_watcher() -> None:
    """Poll all tracked contracts for resolutions."""
    try:
        from calibration_engine.store.db import get_conn
        from calibration_engine.ingest.market_poller import ResolutionWatcher
        import os
        conn    = get_conn()
        kalshi_key = os.getenv("KALSHI_API_KEY")
        watcher = ResolutionWatcher(conn, kalshi_key)
        resolved = watcher.watch()
        log.info(f"[resolve_watcher] {len(resolved)} contracts resolved")
        conn.close()
    except Exception as e:
        log.error(f"[resolve_watcher] FAILED: {e}", exc_info=True)


def job_contract_refresh() -> None:
    """Update p_market on all tracked contracts, add new ones."""
    try:
        from calibration_engine.ingest.contract_seeder import ContractSeeder
        seeder = ContractSeeder()
        result = seeder.refresh()
        log.info(f"[contract_refresh] {result}")
    except Exception as e:
        log.error(f"[contract_refresh] FAILED: {e}", exc_info=True)


def job_contract_seed() -> None:
    """Weekly full re-seed from Manifold."""
    try:
        from calibration_engine.ingest.contract_seeder import ContractSeeder
        seeder = ContractSeeder()
        contracts = seeder.seed()
        log.info(f"[contract_seed] Seeded {len(contracts)} total contracts")
    except Exception as e:
        log.error(f"[contract_seed] FAILED: {e}", exc_info=True)


def job_price_snapshots() -> None:
    """Capture T+48h / T+7d market prices for open forecasts (CLV)."""
    try:
        import os
        from calibration_engine.store.db import get_conn
        from calibration_engine.ingest.price_snapshots import SnapshotWatcher
        conn    = get_conn()
        try:
            watcher = SnapshotWatcher(conn, os.getenv("KALSHI_API_KEY"))
            written = watcher.snapshot()
        finally:
            conn.close()
        log.info(f"[price_snapshots] {len(written)} snapshots captured")
    except Exception as e:
        log.error(f"[price_snapshots] FAILED: {e}", exc_info=True)


def job_sable_cycle() -> None:
    """Run full SABLE prediction cycle."""
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        from sable.run import run_cycle, load_config
        cfg     = load_config()
        results = run_cycle(cfg)
        decisions = [r for r in results if r["action"] not in ("NO_TRADE", "HALT")]
        log.info(f"[sable_cycle] {len(results)} forecasts, {len(decisions)} trade signals")
    except Exception as e:
        log.error(f"[sable_cycle] FAILED: {e}", exc_info=True)


def job_recalibrate_all() -> None:
    """Trigger Platt recalibration for every domain with sufficient data."""
    try:
        from calibration_engine.store.db import get_conn
        from calibration_engine.feedback.recalibrator import (
            fit_platt, DomainWeightManager, FeedbackBus, FeedbackEvent
        )
        from calibration_engine.scoring.metrics import brier_score, expected_calibration_error
        import numpy as np

        conn    = get_conn()
        domains = [
            r["event_type"]
            for r in conn.execute(
                "SELECT DISTINCT event_type FROM resolved"
            ).fetchall()
        ]

        bus = FeedbackBus()
        dwm = DomainWeightManager()
        updated = []

        for domain in domains:
            # Per-domain isolation: one degenerate domain (e.g. single-class
            # outcomes breaking the Platt fit) must not abort the others.
            try:
                rows = conn.execute(
                    "SELECT p_sable, outcome FROM resolved WHERE event_type = ?", (domain,)
                ).fetchall()
                if len(rows) < 20:
                    continue

                p = np.array([r["p_sable"] for r in rows], dtype=float)
                y = np.array([r["outcome"] for r in rows], dtype=float)

                platt  = fit_platt(p, y)
                brier  = brier_score(p, y)
                ece    = expected_calibration_error(p, y)
                weight = dwm.update(domain, brier)

                event  = FeedbackEvent(
                    domain        = domain,
                    platt_a       = platt.a,
                    platt_b       = platt.b,
                    domain_weight = weight,
                    brier         = round(brier, 4),
                    ece           = round(ece, 4),
                    n_samples     = len(rows),
                    timestamp     = datetime.now(timezone.utc).isoformat(),
                )
                bus.emit(event)
                updated.append(domain)
            except Exception as e:
                log.error(f"[recalibrate_all] domain '{domain}' failed: {e}")

        conn.close()
        log.info(f"[recalibrate_all] Updated {len(updated)} domains: {updated}")
    except Exception as e:
        log.error(f"[recalibrate_all] FAILED: {e}", exc_info=True)


# ── Scheduler setup ───────────────────────────────────────────────────────────

def build_scheduler():
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
        from apscheduler.triggers.interval import IntervalTrigger
    except ImportError:
        log.critical("apscheduler not installed. Run: pip install apscheduler")
        sys.exit(1)

    scheduler = BlockingScheduler(timezone="UTC")

    # Resolution watcher — every 30 minutes
    scheduler.add_job(
        job_resolve_watcher,
        trigger  = IntervalTrigger(minutes=30),
        id       = "resolve_watcher",
        name     = "Resolution Watcher",
        misfire_grace_time = 120,
    )

    # Contract refresh — every 60 minutes
    scheduler.add_job(
        job_contract_refresh,
        trigger  = IntervalTrigger(minutes=60),
        id       = "contract_refresh",
        name     = "Contract Refresh",
        misfire_grace_time = 300,
    )

    # Price snapshots — hourly (CLV: T+48h / T+7d captures)
    scheduler.add_job(
        job_price_snapshots,
        trigger  = IntervalTrigger(minutes=60),
        id       = "price_snapshots",
        name     = "CLV Price Snapshots",
        misfire_grace_time = 600,
    )

    # SABLE cycle — daily at 06:00 UTC (before European market open)
    scheduler.add_job(
        job_sable_cycle,
        trigger  = CronTrigger(hour=6, minute=0),
        id       = "sable_cycle",
        name     = "SABLE Daily Cycle",
        misfire_grace_time = 1800,
    )

    # Recalibrate all domains — daily at 08:00 UTC
    scheduler.add_job(
        job_recalibrate_all,
        trigger  = CronTrigger(hour=8, minute=0),
        id       = "recalibrate_all",
        name     = "Domain Recalibration",
        misfire_grace_time = 1800,
    )

    # Full re-seed — every Monday at 07:00 UTC
    scheduler.add_job(
        job_contract_seed,
        trigger  = CronTrigger(day_of_week="mon", hour=7, minute=0),
        id       = "contract_seed",
        name     = "Weekly Contract Seed",
        misfire_grace_time = 3600,
    )

    return scheduler


def main():
    log.info("=" * 60)
    log.info("Black Entropy Scheduler starting")
    log.info(f"Time: {datetime.now(timezone.utc).isoformat()}")
    log.info("=" * 60)

    # Run jobs once immediately on startup
    log.info("Running startup jobs...")
    job_contract_refresh()
    job_resolve_watcher()

    scheduler = build_scheduler()
    log.info("Scheduler running. Jobs:")
    for job in scheduler.get_jobs():
        log.info(f"  - {job.name}: {job.trigger}")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped")


if __name__ == "__main__":
    main()
