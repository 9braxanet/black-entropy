"""
calibration_engine/api/server.py
FastAPI server — exposes metrics, reliability data, domain breakdown.
Run: uvicorn calibration_engine.api.server:app --reload --port 8100
Dashboard: http://localhost:8100/
"""
from __future__ import annotations
import hmac
import os
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path
from typing import Optional

from ..store.db import (
    get_conn, insert_prediction, resolve_prediction, PredictionRecord,
    fetch_resolved, resolved_arrays,
)
from ..store.ledger import head_hash, verify_chain, fetch_events
from ..scoring.metrics import (
    brier_score, expected_calibration_error, reliability_diagram,
    murphy_decompose, edge_stats,
)
from ..analysis.analyzer import full_domain_breakdown, detect_edge_drift
from ..analysis.credibility import credibility_report
from ..feedback.recalibrator import fit_platt, DomainWeightManager, FeedbackBus, FeedbackEvent
from datetime import datetime, timezone

app = FastAPI(title="Black Entropy — Calibration Engine", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_STATIC = Path(__file__).parent / "static"
if _STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")

@app.get("/", include_in_schema=False)
def dashboard():
    index = _STATIC / "index.html"
    return FileResponse(str(index)) if index.exists() else {"status": "ok", "docs": "/docs"}

_conn = None
def db():
    global _conn
    if _conn is None:
        _conn = get_conn()
    return _conn


# ── Write-path gate ───────────────────────────────────────────────────────────

def write_guard(authorization: Optional[str] = Header(None)) -> None:
    """
    Guards every mutating endpoint. Env-driven, resolved per request:
      BLACK_ENTROPY_READONLY=1      → all writes rejected (public read-only deploy)
      BLACK_ENTROPY_API_TOKEN=<t>   → writes require `Authorization: Bearer <t>`
    Neither set → open (unchanged local-dev behavior). Read endpoints are
    never gated; the track record is meant to be inspected.
    """
    if os.environ.get("BLACK_ENTROPY_READONLY") == "1":
        raise HTTPException(403, "Server is in read-only mode")
    token = os.environ.get("BLACK_ENTROPY_API_TOKEN", "")
    if not token:
        return
    supplied = ""
    if authorization and authorization.startswith("Bearer "):
        supplied = authorization[len("Bearer "):]
    if not hmac.compare_digest(supplied, token):
        raise HTTPException(401, "Missing or invalid bearer token")


# ── Ingestion endpoints ───────────────────────────────────────────────────────

class ForecastIn(BaseModel):
    contract_id: str
    venue:       str
    event_type:  str
    p_sable:     float
    ci_lo:       Optional[float] = None
    ci_hi:       Optional[float] = None
    p_market:    Optional[float] = None
    regime:      Optional[str]   = None
    metadata:    dict            = {}

@app.post("/forecast", status_code=201, dependencies=[Depends(write_guard)])
def log_forecast(body: ForecastIn):
    rec = PredictionRecord(**body.model_dump())
    pid = insert_prediction(db(), rec)
    return {"id": pid}


class ResolutionIn(BaseModel):
    contract_id:    str
    outcome:        int
    p_market_close: Optional[float] = None

@app.post("/resolve", dependencies=[Depends(write_guard)])
def resolve(body: ResolutionIn):
    resolve_prediction(db(), body.contract_id, body.outcome, body.p_market_close)
    return {"status": "resolved"}


# ── Scoring endpoints ─────────────────────────────────────────────────────────

@app.get("/metrics")
def global_metrics(event_type: Optional[str] = None, venue: Optional[str] = None):
    rows = fetch_resolved(db(), event_type, venue)
    if len(rows) < 5:
        raise HTTPException(422, "Fewer than 5 resolved predictions")
    p, pm, y = resolved_arrays(rows)
    return {
        "n":      len(rows),
        "brier":  round(brier_score(p, y), 4),
        "ece":    round(expected_calibration_error(p, y), 4),
        "murphy": murphy_decompose(p, y)._asdict(),
        "edge":   edge_stats(p, pm, y),
    }


@app.get("/reliability")
def reliability(event_type: Optional[str] = None, n_bins: int = 10):
    rows = fetch_resolved(db(), event_type)
    if len(rows) < 10:
        raise HTTPException(422, "Insufficient resolved predictions for reliability curve")
    p, _, y = resolved_arrays(rows)
    bins = reliability_diagram(p, y, n_bins)
    return {"bins": [b._asdict() for b in bins]}


@app.get("/domains")
def domain_breakdown():
    reports = full_domain_breakdown(db())
    return {"domains": [vars(r) for r in reports]}


@app.get("/drift")
def edge_drift(domain: Optional[str] = None):
    reports = detect_edge_drift(db(), domain)
    return {"drift": [vars(r) for r in reports]}


# ── Credibility protocol ─────────────────────────────────────────────────────

@app.get("/credibility")
def credibility():
    """
    The full skeptical-buyer report: outcome scores with effective sample
    sizes, CLV per snapshot label, WIS per continuous target, and the
    anytime-valid evidence ticker.

    No hedge parameter on purpose: the hedge is pre-registered (default
    0.0) — exposing it per-request would invite post-hoc hedge shopping,
    which is exactly the p-hacking the anytime-valid design forbids.
    """
    return credibility_report(db())


@app.get("/ledger/head")
def ledger_head():
    return {"head": head_hash(db())}


@app.get("/ledger/verify")
def ledger_verify():
    """Recomputes every hash link in the append-only chain."""
    return verify_chain(db())


@app.get("/ledger/events")
def ledger_events(event_type: Optional[str] = None, limit: int = 100):
    return {"events": fetch_events(db(), event_type, limit)}


# ── Recalibration trigger ─────────────────────────────────────────────────────

@app.post("/recalibrate/{domain}", dependencies=[Depends(write_guard)])
def recalibrate(domain: str):
    rows = fetch_resolved(db(), domain)
    if len(rows) < 20:
        raise HTTPException(422, f"Need ≥20 resolved predictions for domain '{domain}'")

    p, pm, y = resolved_arrays(rows)

    platt  = fit_platt(p, y)
    brier  = brier_score(p, y)
    ece    = expected_calibration_error(p, y)
    dwm    = DomainWeightManager()
    weight = dwm.update(domain, brier)
    bus    = FeedbackBus()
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
    return {
        "domain":  domain,
        "platt_a": round(platt.a, 4),
        "platt_b": round(platt.b, 4),
        "weight":  round(weight, 4),
        "brier":   round(brier, 4),
        "ece":     round(ece, 4),
        "n":       len(rows),
    }
