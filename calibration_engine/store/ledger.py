"""
calibration_engine/store/ledger.py
Append-only hash-chained event ledger.

Every forecast and resolution is an immutable event:
    row_hash = SHA256(prev_hash + "\n" + event_type + "\n" + t_appended + "\n" + canonical(payload))
Format is frozen in docs/LEDGER_SPEC.md (with test vectors for independent verifiers).
SQLite triggers block UPDATE/DELETE; the chain makes silent regeneration
detectable; anchoring the head hash externally (git commit, OpenTimestamps)
makes regeneration provable. verify_chain() recomputes every link.

Commit-then-reveal: publish commitment(payload, salt) at forecast time,
reveal payload+salt after resolution — the public track record stays
verifiable while live forecasts stay paid.
"""
from __future__ import annotations
import hashlib
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from typing import Optional

GENESIS_HASH = "0" * 64


def canonical_json(payload: dict) -> str:
    """Deterministic serialisation: sorted keys, no whitespace drift."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _hash_row(prev_hash: str, event_type: str, t_appended: str, payload_json: str) -> str:
    material = "\n".join((prev_hash, event_type, t_appended, payload_json))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def head_hash(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT row_hash FROM ledger ORDER BY seq DESC LIMIT 1"
    ).fetchone()
    return row["row_hash"] if row else GENESIS_HASH


def append_event(
    conn: sqlite3.Connection,
    event_type: str,
    payload: dict,
    t_appended: Optional[str] = None,
    commit: bool = True,
) -> str:
    """
    Appends one event to the chain. Returns its row_hash.
    Pass commit=False when the append is part of a larger transaction
    (e.g. db.insert_prediction) — the caller then owns the single commit.
    """
    t_appended   = t_appended or datetime.now(timezone.utc).isoformat()
    payload_json = canonical_json(payload)
    prev         = head_hash(conn)
    row_hash     = _hash_row(prev, event_type, t_appended, payload_json)
    conn.execute("""
        INSERT INTO ledger (event_type, payload, t_appended, prev_hash, row_hash)
        VALUES (?,?,?,?,?)
    """, (event_type, payload_json, t_appended, prev, row_hash))
    if commit:
        conn.commit()
    return row_hash


def verify_chain(conn: sqlite3.Connection) -> dict:
    """
    Recomputes every hash link. Returns
        {"ok": bool, "length": int, "head": str, "first_bad_seq": int | None}
    """
    prev = GENESIS_HASH
    n    = 0
    for row in conn.execute(
        "SELECT seq, event_type, payload, t_appended, prev_hash, row_hash "
        "FROM ledger ORDER BY seq"
    ):
        expected = _hash_row(prev, row["event_type"], row["t_appended"], row["payload"])
        if row["prev_hash"] != prev or row["row_hash"] != expected:
            return {"ok": False, "length": n, "head": prev, "first_bad_seq": row["seq"]}
        prev = row["row_hash"]
        n   += 1
    return {"ok": True, "length": n, "head": prev, "first_bad_seq": None}


def fetch_events(
    conn: sqlite3.Connection,
    event_type: Optional[str] = None,
    limit: int = 100,
) -> list[dict]:
    q = "SELECT * FROM ledger"
    params: list = []
    if event_type:
        q += " WHERE event_type = ?"; params.append(event_type)
    q += " ORDER BY seq DESC LIMIT ?"; params.append(limit)
    return [
        {**dict(r), "payload": json.loads(r["payload"])}
        for r in conn.execute(q, params).fetchall()
    ]


# ── Commit-then-reveal ────────────────────────────────────────────────────────

def new_salt() -> str:
    return secrets.token_hex(16)


def commitment(payload: dict, salt: str) -> str:
    """Publishable hash binding a forecast without revealing it."""
    return hashlib.sha256(
        (canonical_json(payload) + salt).encode("utf-8")
    ).hexdigest()


def verify_commitment(payload: dict, salt: str, published_hash: str) -> bool:
    return commitment(payload, salt) == published_hash
