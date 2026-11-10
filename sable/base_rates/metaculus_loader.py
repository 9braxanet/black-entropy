"""
sable/base_rates/metaculus_loader.py
Downloads and parses the Metaculus public data export into SQLite.
Metaculus provides bulk JSON exports of resolved questions at:
  https://www.metaculus.com/questions/track-record/

Also handles manual import from a local JSON file.
"""
from __future__ import annotations
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

import requests

log = logging.getLogger(__name__)

DATA_DIR     = Path(__file__).parent.parent / "data"
META_DB_PATH = DATA_DIR / "metaculus.db"
META_API     = "https://www.metaculus.com/api2/questions"

SCHEMA = """
CREATE TABLE IF NOT EXISTS metaculus_questions (
    id           INTEGER PRIMARY KEY,
    title        TEXT NOT NULL,
    resolution   TEXT,             -- 'yes' | 'no' | 'ambiguous' | null
    resolved     INTEGER,          -- 1 = yes, 0 = no, NULL = ambiguous/unresolved
    category     TEXT,
    created_time TEXT,
    resolve_time TEXT,
    p_community  REAL,             -- community prediction at close
    nr_forecasters INTEGER,
    metadata     TEXT DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_category  ON metaculus_questions(category);
CREATE INDEX IF NOT EXISTS idx_resolved  ON metaculus_questions(resolved);
"""


def get_meta_conn(path: Path = META_DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def _parse_question(q: dict) -> Optional[dict]:
    """Extracts relevant fields from a Metaculus API question dict."""
    resolution = q.get("resolution")
    if resolution == "yes":
        resolved = 1
    elif resolution == "no":
        resolved = 0
    else:
        resolved = None  # ambiguous or unresolved

    community_pred = None
    cp = q.get("community_prediction")
    if isinstance(cp, dict):
        community_pred = cp.get("full", {}).get("q2")  # median community forecast

    return {
        "id":             q.get("id"),
        "title":          q.get("title", ""),
        "resolution":     resolution,
        "resolved":       resolved,
        "category":       q.get("group", {}).get("name", "") if q.get("group") else "",
        "created_time":   q.get("created_time", ""),
        "resolve_time":   q.get("resolve_time", ""),
        "p_community":    community_pred,
        "nr_forecasters": q.get("nr_forecasters", 0),
        "metadata":       json.dumps({"question_type": q.get("possibilities", {}).get("type")}),
    }


def fetch_from_api(
    conn:       sqlite3.Connection,
    max_pages:  int = 20,
    resolved:   bool = True,
) -> int:
    """
    Fetches resolved binary questions from the Metaculus API.
    Requires no authentication for public questions.
    Returns number of questions inserted.
    """
    params = {
        "limit":       100,
        "offset":      0,
        "type":        "forecast",
        "has_group":   "false",
        "resolved":    "true" if resolved else "false",
    }

    inserted = 0
    for page in range(max_pages):
        try:
            r = requests.get(META_API, params=params, timeout=15)
            r.raise_for_status()
            data    = r.json()
            results = data.get("results", [])
            if not results:
                break

            for q in results:
                parsed = _parse_question(q)
                if parsed is None or parsed["id"] is None:
                    continue
                try:
                    cur = conn.execute("""
                        INSERT OR IGNORE INTO metaculus_questions
                            (id, title, resolution, resolved, category,
                             created_time, resolve_time, p_community, nr_forecasters, metadata)
                        VALUES (:id,:title,:resolution,:resolved,:category,
                                :created_time,:resolve_time,:p_community,:nr_forecasters,:metadata)
                    """, parsed)
                    inserted += cur.rowcount   # OR IGNORE: 0 on duplicate
                except Exception as e:
                    log.debug(f"Insert failed for q {parsed.get('id')}: {e}")

            conn.commit()
            params["offset"] += 100
            log.info(f"Metaculus page {page+1}: {len(results)} questions, total inserted={inserted}")
            time.sleep(0.5)   # rate limit

            if not data.get("next"):
                break

        except Exception as e:
            log.warning(f"Metaculus API page {page} failed: {e}")
            break

    return inserted


def load_from_file(conn: sqlite3.Connection, path: Path) -> int:
    """
    Load from a local Metaculus JSON export file.
    Accepts both the bulk export format and individual question format.
    """
    if not path.exists():
        raise FileNotFoundError(f"Metaculus export not found: {path}")

    data = json.loads(path.read_text())
    questions = data if isinstance(data, list) else data.get("results", [])
    inserted = 0

    for q in questions:
        parsed = _parse_question(q)
        if parsed is None or parsed["id"] is None:
            continue
        try:
            cur = conn.execute("""
                INSERT OR IGNORE INTO metaculus_questions
                    (id, title, resolution, resolved, category,
                     created_time, resolve_time, p_community, nr_forecasters, metadata)
                VALUES (:id,:title,:resolution,:resolved,:category,
                        :created_time,:resolve_time,:p_community,:nr_forecasters,:metadata)
            """, parsed)
            inserted += cur.rowcount   # OR IGNORE: 0 on duplicate
        except Exception:
            pass

    conn.commit()
    log.info(f"Loaded {inserted} questions from {path}")
    return inserted


def get_base_rate(
    conn:      sqlite3.Connection,
    category:  Optional[str] = None,
    min_n:     int = 10,
) -> tuple[float, int]:
    """
    Returns (base_rate, n) for a given category.
    base_rate = fraction of YES resolutions.
    Falls back to overall rate if category has < min_n questions.
    """
    q = "SELECT AVG(resolved) as rate, COUNT(*) as n FROM metaculus_questions WHERE resolved IS NOT NULL"
    params: list = []

    if category:
        cat_row = conn.execute(
            q + " AND category LIKE ?", [f"%{category}%"]
        ).fetchone()
        if cat_row and cat_row["n"] >= min_n:
            return round(float(cat_row["rate"]), 4), int(cat_row["n"])

    overall = conn.execute(q).fetchone()
    if overall and overall["n"] > 0:
        return round(float(overall["rate"]), 4), int(overall["n"])
    return 0.30, 20   # hard fallback
