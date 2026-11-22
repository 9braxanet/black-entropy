"""
calibration_engine/store/db.py
Thin SQLite wrapper — get_conn() opens a connection with the schema applied.
All writes to predictions/quantile_forecasts also append to the
hash-chained ledger — the two land in one transaction.
"""
from __future__ import annotations
import os
import sqlite3
import json
import uuid
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional

from .ledger import append_event
from ..scoring.metrics import weighted_interval_score

DB_PATH = Path(__file__).parent.parent / "data" / "calibration.db"

_schema_applied: set[str] = set()   # DB paths whose DDL has already run


def get_conn(path: Optional[Path] = None) -> sqlite3.Connection:
    # Resolution order: explicit arg > BLACK_ENTROPY_DB env (demo/staging
    # isolation) > module default. All resolved at call time so tests can
    # monkeypatch DB_PATH.
    path = Path(path) if path else Path(os.environ.get("BLACK_ENTROPY_DB") or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    # DDL is idempotent but not free — replay it once per path per process.
    key = str(path.resolve())
    if key not in _schema_applied:
        _init_schema(conn)
        _schema_applied.add(key)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    schema = (Path(__file__).parent / "schema.sql").read_text()
    conn.executescript(schema)
    conn.commit()


@dataclass
class PredictionRecord:
    contract_id:     str
    venue:           str
    event_type:      str
    p_sable:         float
    ci_lo:           Optional[float]  = None
    ci_hi:           Optional[float]  = None
    p_market:        Optional[float]  = None
    p_market_close:  Optional[float]  = None
    outcome:         Optional[int]    = None
    t_forecast:      str              = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    t_resolution:    Optional[str]    = None
    regime:          Optional[str]    = None
    world_state_vec: Optional[list]   = None
    metadata:        dict             = field(default_factory=dict)
    id:              str              = field(default_factory=lambda: uuid.uuid4().hex)


def insert_prediction(conn: sqlite3.Connection, rec: PredictionRecord) -> str:
    conn.execute("""
        INSERT INTO predictions
            (id, contract_id, venue, event_type, p_sable, ci_lo, ci_hi,
             p_market, t_forecast, regime, world_state_vec, metadata)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        rec.id, rec.contract_id, rec.venue, rec.event_type,
        rec.p_sable, rec.ci_lo, rec.ci_hi, rec.p_market,
        rec.t_forecast, rec.regime,
        json.dumps(rec.world_state_vec) if rec.world_state_vec else None,
        json.dumps(rec.metadata),
    ))
    append_event(conn, "FORECAST", {
        "prediction_id": rec.id,
        "contract_id":   rec.contract_id,
        "venue":         rec.venue,
        "event_type":    rec.event_type,
        "p_sable":       rec.p_sable,
        "p_market":      rec.p_market,
        "t_forecast":    rec.t_forecast,
    }, commit=False)
    conn.commit()
    return rec.id


def resolve_prediction(
    conn: sqlite3.Connection,
    contract_id: str,
    outcome: int,
    p_market_close: Optional[float] = None,
) -> None:
    t_res = datetime.now(timezone.utc).isoformat()
    cur = conn.execute("""
        UPDATE predictions
        SET outcome        = ?,
            p_market_close = ?,
            t_resolution   = ?
        WHERE contract_id  = ? AND outcome IS NULL
    """, (outcome, p_market_close, t_res, contract_id))
    if cur.rowcount > 0:
        append_event(conn, "RESOLUTION", {
            "contract_id":    contract_id,
            "outcome":        outcome,
            "p_market_close": p_market_close,
            "t_resolution":   t_res,
        }, commit=False)
    conn.commit()


def fetch_resolved(
    conn: sqlite3.Connection,
    event_type: Optional[str] = None,
    venue: Optional[str] = None,
) -> list[sqlite3.Row]:
    q = "SELECT * FROM resolved WHERE 1=1"
    params: list = []
    if event_type:
        q += " AND event_type = ?"; params.append(event_type)
    if venue:
        q += " AND venue = ?"; params.append(venue)
    q += " ORDER BY t_forecast"
    return conn.execute(q, params).fetchall()


def resolved_arrays(rows: list[sqlite3.Row]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resolved rows → (p_sable, p_market, outcome) numpy arrays.
    The ONE place that owns the missing-market convention (0.5) — scorers
    and reports must not each invent their own NULL handling.
    """
    p  = np.array([r["p_sable"] for r in rows], dtype=float)
    pm = np.array([r["p_market"] if r["p_market"] is not None else 0.5 for r in rows], dtype=float)
    y  = np.array([r["outcome"] for r in rows], dtype=float)
    return p, pm, y


# ── Price snapshots (CLV) ─────────────────────────────────────────────────────

def insert_price_snapshot(
    conn: sqlite3.Connection,
    prediction_id: str,
    label: str,
    p_market: float,
) -> bool:
    """Idempotent: returns False if this (prediction, label) already exists."""
    try:
        conn.execute("""
            INSERT INTO price_snapshots (prediction_id, label, p_market, t_snapshot)
            VALUES (?,?,?,?)
        """, (prediction_id, label, p_market, datetime.now(timezone.utc).isoformat()))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False


def fetch_clv_pairs(
    conn: sqlite3.Connection,
    label: Optional[str] = None,
    event_type: Optional[str] = None,
) -> list[sqlite3.Row]:
    q = "SELECT * FROM clv_pairs WHERE 1=1"
    params: list = []
    if label:
        q += " AND label = ?"; params.append(label)
    if event_type:
        q += " AND event_type = ?"; params.append(event_type)
    return conn.execute(q, params).fetchall()


# ── Signal archive (training-data flywheel) ───────────────────────────────────

def archive_signals(conn: sqlite3.Connection, cycle_ts: str, rows: list[dict]) -> int:
    """
    Bulk-persist one cycle's raw signal snapshot. Each row:
    {name, raw_value, norm_value, confidence, source, source_grade,
     payload_hash, qc_action}. Returns rows written.
    """
    if not rows:
        return 0
    conn.executemany("""
        INSERT INTO signal_archive
            (cycle_ts, name, raw_value, norm_value, confidence,
             source, source_grade, payload_hash, qc_action)
        VALUES (:cycle_ts, :name, :raw_value, :norm_value, :confidence,
                :source, :source_grade, :payload_hash, :qc_action)
    """, [{**r, "cycle_ts": cycle_ts} for r in rows])
    conn.commit()
    return len(rows)


def fetch_signal_history(
    conn: sqlite3.Connection,
    name: Optional[str] = None,
    limit: int = 10_000,
) -> list[sqlite3.Row]:
    q = "SELECT * FROM signal_archive"
    params: list = []
    if name:
        q += " WHERE name = ?"; params.append(name)
    q += " ORDER BY cycle_ts LIMIT ?"; params.append(limit)
    return conn.execute(q, params).fetchall()


# ── Quantile forecasts (continuous targets) ───────────────────────────────────

@dataclass
class QuantileForecastRecord:
    target_id:    str
    quantiles:    dict              # {level: value}, e.g. {0.05: 80, 0.5: 100}
    horizon_days: int
    t_target:     str               # ISO8601 date the target refers to
    t_forecast:   str               = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata:     dict              = field(default_factory=dict)
    id:           str               = field(default_factory=lambda: uuid.uuid4().hex)


def insert_quantile_forecast(conn: sqlite3.Connection, rec: QuantileForecastRecord) -> str:
    quantiles_json = json.dumps({str(k): v for k, v in rec.quantiles.items()})
    conn.execute("""
        INSERT INTO quantile_forecasts
            (id, target_id, quantiles, horizon_days, t_forecast, t_target, metadata)
        VALUES (?,?,?,?,?,?,?)
    """, (
        rec.id, rec.target_id, quantiles_json,
        rec.horizon_days, rec.t_forecast, rec.t_target,
        json.dumps(rec.metadata),
    ))
    # Continuous targets carry the same commit-before-outcome guarantee as
    # binaries — the published WIS record must be chain-backed too.
    append_event(conn, "FORECAST", {
        "kind":         "quantile",
        "forecast_id":  rec.id,
        "target_id":    rec.target_id,
        "quantiles":    rec.quantiles,
        "horizon_days": rec.horizon_days,
        "t_forecast":   rec.t_forecast,
        "t_target":     rec.t_target,
    }, commit=False)
    conn.commit()
    return rec.id


def resolve_quantile_forecast(
    conn: sqlite3.Connection,
    forecast_id: str,
    observed: float,
) -> Optional[float]:
    """Records the observed value and scores the forecast. Returns the WIS."""
    row = conn.execute(
        "SELECT quantiles, observed FROM quantile_forecasts WHERE id = ?",
        (forecast_id,),
    ).fetchone()
    if row is None or row["observed"] is not None:
        return None

    quantiles = {float(k): v for k, v in json.loads(row["quantiles"]).items()}
    wis   = weighted_interval_score(quantiles, observed)
    t_res = datetime.now(timezone.utc).isoformat()

    conn.execute("""
        UPDATE quantile_forecasts
        SET observed = ?, wis = ?, t_resolution = ?
        WHERE id = ?
    """, (observed, wis, t_res, forecast_id))
    append_event(conn, "RESOLUTION", {
        "kind":         "quantile",
        "forecast_id":  forecast_id,
        "observed":     observed,
        "wis":          wis,
        "t_resolution": t_res,
    }, commit=False)
    conn.commit()
    return wis


def fetch_resolved_quantile(
    conn: sqlite3.Connection,
    target_id: Optional[str] = None,
) -> list[sqlite3.Row]:
    q = "SELECT * FROM quantile_forecasts WHERE observed IS NOT NULL"
    params: list = []
    if target_id:
        q += " AND target_id = ?"; params.append(target_id)
    q += " ORDER BY t_target"
    return conn.execute(q, params).fetchall()
