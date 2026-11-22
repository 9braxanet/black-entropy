"""
sable/signals/collectors.py
Signal fetchers: FRED macro, options flow, news NLP embedder.
Each returns a normalised float in [0, 1] suitable for Kalman input.

Every Signal carries a provenance envelope: which source, its Admiralty
reliability grade, when it was fetched, and a hash of the raw payload.
The grade flows into the Kalman QC layer (trust-weighted noise); the
hash makes "what did we know, from whom, when" auditable after the fact.
"""
from __future__ import annotations
import hashlib
import json
import os
import time
import logging
import requests
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger(__name__)

FRED_BASE  = "https://api.stlouisfed.org/fred/series/observations"
FRED_KEY   = os.getenv("FRED_API_KEY", "")   # free at fred.stlouisfed.org


# ── Provenance ────────────────────────────────────────────────────────────────

# Admiralty reliability grade per source. Assign once, revise only with
# documented cause (drift attribution, vendor incident, ablation findings).
SOURCE_GRADES: dict[str, str] = {
    "FRED":          "A",   # official statistics, revised but honest
    "options":       "B",   # exchange-derived, aggregation quirks
    "nlp":           "C",   # model-scored news — amplification-prone
    "nlp_aggregate": "C",
    "yfinance":      "B",   # exchange price data via free aggregator
    # Maritime collectors register here as they land:
    # "ais.<vendor>": "C",  — spoofable in contested waters
    # "acled":        "B",  — curated, but revised for weeks
    # "gdelt":        "D",  — machine-scraped, flood-prone
}

DEFAULT_GRADE = "C"   # unknown sources are only fairly reliable by definition


def provenance_hash(raw_payload) -> str:
    """
    SHA256 of the raw upstream payload — the auditable 'what we saw'.
    Serialisation must stay byte-identical to ledger.canonical_json
    (sorted keys, compact separators) so a signal hash can be cross-checked
    against a ledger commitment.
    """
    blob = raw_payload if isinstance(raw_payload, (str, bytes)) else json.dumps(
        raw_payload, sort_keys=True, separators=(",", ":"), default=str
    )
    if isinstance(blob, str):
        blob = blob.encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Signal dataclass ──────────────────────────────────────────────────────────

@dataclass
class Signal:
    name:       str
    raw_value:  float
    norm_value: float          # [0, 1] after normalisation
    confidence: float          # [0, 1] — lower if stale or anomalous
    timestamp:  str
    source:     str
    # Provenance envelope
    source_grade: str            = ""    # Admiralty A-F; filled from SOURCE_GRADES
    payload_hash: Optional[str]  = None  # SHA256 of raw upstream payload
    fetched_at:   str            = field(default_factory=_now)

    def __post_init__(self):
        if not self.source_grade:
            self.source_grade = SOURCE_GRADES.get(self.source, DEFAULT_GRADE)


# ── FRED macro fetcher ────────────────────────────────────────────────────────

# FRED series id → semantic signal name. Signal.name MUST be a SIGNAL_INDEX
# key (sable/belief/kalman.py) or the observation is silently dropped by the
# run loop's index lookup.
FRED_TO_SIGNAL: dict[str, str] = {
    "DFF":       "fed_funds_rate",
    "T10Y2Y":    "t10y2y_spread",
    "VIXCLS":    "vix",
    "UNRATE":    "unemployment",
    "CPIAUCSL":  "cpi_yoy",
    "PPIACO":    "ppi_yoy",
    "RSXFS":     "retail_sales_mom",
    "HOUST":     "housing_starts",
    "INDPRO":    "industrial_production",
}

# Normalisation bounds: (min, max) — values outside are clipped
FRED_BOUNDS: dict[str, tuple[float, float]] = {
    "DFF":       (0.0,  10.0),   # Fed Funds Rate
    "T10Y2Y":    (-3.0,  3.0),   # 10y2y spread
    "VIXCLS":    (10.0, 80.0),   # VIX
    "UNRATE":    (3.0,  15.0),   # Unemployment
    "CPIAUCSL":  (-2.0,  10.0),  # CPI YoY % (units=pc1)
    "PPIACO":    (-5.0,  15.0),  # PPI YoY % (units=pc1)
    "RSXFS":     (-5.0,  10.0),  # Retail Sales MoM % (units=pch)
    "HOUST":     (500.0, 1800.0),# Housing Starts (thousands)
    "INDPRO":    (-15.0,  10.0), # Industrial Production YoY % (units=pc1)
}

FRED_SERIES = list(FRED_BOUNDS.keys())

# FRED observation transform per series. pc1 = % change vs year ago,
# pch = % change from previous observation. Without these, the YoY/MoM
# signals above would be normalising raw index levels (pinned at 1.0).
FRED_UNITS: dict[str, str] = {
    "CPIAUCSL": "pc1",
    "PPIACO":   "pc1",
    "RSXFS":    "pch",
    "INDPRO":   "pc1",
}


def _normalise(value: float, lo: float, hi: float) -> float:
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))


def fetch_fred_signal(series_id: str, api_key: str = FRED_KEY) -> Optional[Signal]:
    if not api_key:
        log.warning("FRED_API_KEY not set — skipping FRED fetch")
        return None
    try:
        r = requests.get(FRED_BASE, params={
            "series_id":      series_id,
            "api_key":        api_key,
            "file_type":      "json",
            "units":          FRED_UNITS.get(series_id, "lin"),
            "sort_order":     "desc",
            "limit":          1,
        }, timeout=10)
        r.raise_for_status()
        obs = r.json()["observations"]
        if not obs or obs[0]["value"] == ".":
            return None
        raw = float(obs[0]["value"])
        lo, hi = FRED_BOUNDS.get(series_id, (-100, 100))
        return Signal(
            name         = FRED_TO_SIGNAL.get(series_id, series_id),
            raw_value    = raw,
            norm_value   = _normalise(raw, lo, hi),
            confidence   = 0.9,
            timestamp    = obs[0]["date"],
            source       = "FRED",
            payload_hash = provenance_hash(obs[0]),
        )
    except Exception as e:
        log.warning(f"FRED {series_id} failed: {e}")
        return None


def collect_macro_signals() -> list[Signal]:
    signals = []
    for sid in FRED_SERIES:
        s = fetch_fred_signal(sid)
        if s:
            signals.append(s)
        time.sleep(0.15)   # FRED rate limit
    return signals


# ── Options flow ──────────────────────────────────────────────────────────────

def compute_put_call_ratio(spy_puts: float, spy_calls: float) -> Optional[Signal]:
    """
    Accepts raw put/call open interest or volume.
    PCR > 1.2 → bearish sentiment (high norm); < 0.7 → bullish (low norm).
    Normalised so 1.0 PCR → 0.5.
    """
    if spy_calls == 0:
        return None
    pcr = spy_puts / spy_calls
    norm = _normalise(pcr, 0.4, 2.0)
    return Signal(
        name         = "put_call_ratio",
        raw_value    = round(pcr, 3),
        norm_value   = round(norm, 4),
        confidence   = 0.85,
        timestamp    = datetime.now(timezone.utc).isoformat(),
        source       = "options",
        payload_hash = provenance_hash({"puts": spy_puts, "calls": spy_calls}),
    )


# ── NLP news embedder ─────────────────────────────────────────────────────────

class NewsEmbedder:
    """
    Embeds financial news headlines using sentence-transformers.
    Projects to a sentiment score via dot product with a pre-built
    positive/negative basis vector.

    First call downloads ~90MB model (one-time).
    Model: 'all-MiniLM-L6-v2' — fast, 384-dim, good for English finance text.
    """

    POSITIVE_KEYWORDS = [
        "growth", "recovery", "beat", "surge", "rally", "strong",
        "expansion", "upgrade", "bullish", "optimism",
    ]
    NEGATIVE_KEYWORDS = [
        "recession", "crisis", "miss", "decline", "crash", "weak",
        "contraction", "downgrade", "bearish", "uncertainty",
    ]

    def __init__(self):
        self._model = None
        self._pos_vec: Optional[np.ndarray] = None
        self._neg_vec: Optional[np.ndarray] = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model   = SentenceTransformer("all-MiniLM-L6-v2")
            pos_embs      = self._model.encode(self.POSITIVE_KEYWORDS)
            neg_embs      = self._model.encode(self.NEGATIVE_KEYWORDS)
            self._pos_vec = pos_embs.mean(axis=0)
            self._neg_vec = neg_embs.mean(axis=0)
        except ImportError:
            log.warning("sentence-transformers not installed — NLP signals disabled")

    def _sentiment(self, text: str) -> Optional[tuple[float, float]]:
        """Returns (raw pos-neg score, normalised [0,1] score) for one text."""
        self._load()
        if self._model is None:
            return None
        emb = self._model.encode([text])[0]
        raw = float(np.dot(emb, self._pos_vec)) - float(np.dot(emb, self._neg_vec))
        # Normalise: 0 = very negative, 0.5 = neutral, 1 = very positive
        return raw, _normalise(raw, -1.5, 1.5)

    def score_headline(self, text: str) -> Optional[Signal]:
        scored = self._sentiment(text)
        if scored is None:
            return None
        pos_neg, score = scored
        return Signal(
            name         = "news_sentiment_macro",
            raw_value    = round(pos_neg, 4),
            norm_value   = round(score, 4),
            confidence   = 0.7,
            timestamp    = datetime.now(timezone.utc).isoformat(),
            source       = "nlp",
            payload_hash = provenance_hash(text),
        )

    def score_headlines(self, texts: list[str]) -> Optional[Signal]:
        """Aggregates multiple headlines into a single sentiment signal."""
        scored = [self._sentiment(t) for t in texts if t.strip()]
        valid  = [s[1] for s in scored if s is not None]
        if not valid:
            return None
        avg = float(np.mean(valid))
        return Signal(
            name         = "news_sentiment_macro",
            raw_value    = round(avg - 0.5, 4),
            norm_value   = round(avg, 4),
            confidence   = min(0.9, 0.5 + 0.05 * len(valid)),
            timestamp    = datetime.now(timezone.utc).isoformat(),
            source       = "nlp_aggregate",
            payload_hash = provenance_hash(texts),
        )
