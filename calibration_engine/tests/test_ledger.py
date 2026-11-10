"""
calibration_engine/tests/test_ledger.py
Tests for the append-only hash-chained ledger and commit-reveal.
Run: pytest calibration_engine/tests/test_ledger.py -v
"""
import sqlite3
import pytest

from ..store.db import (
    get_conn, insert_prediction, resolve_prediction, PredictionRecord,
)
from ..store.ledger import (
    append_event, head_hash, verify_chain, fetch_events,
    commitment, verify_commitment, new_salt, GENESIS_HASH,
)


class TestChain:
    def test_empty_chain_verifies(self, conn):
        v = verify_chain(conn)
        assert v["ok"] is True
        assert v["length"] == 0
        assert v["head"] == GENESIS_HASH

    def test_append_links_and_verifies(self, conn):
        h1 = append_event(conn, "NOTE", {"msg": "first"})
        h2 = append_event(conn, "NOTE", {"msg": "second"})
        assert h1 != h2
        assert head_hash(conn) == h2
        v = verify_chain(conn)
        assert v["ok"] is True and v["length"] == 2 and v["head"] == h2

    def test_update_blocked_by_trigger(self, conn):
        append_event(conn, "NOTE", {"msg": "immutable"})
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE ledger SET payload = '{}' WHERE seq = 1")

    def test_delete_blocked_by_trigger(self, conn):
        append_event(conn, "NOTE", {"msg": "immutable"})
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM ledger WHERE seq = 1")

    def test_tampering_detected_by_verify(self, conn):
        append_event(conn, "NOTE", {"msg": "a"})
        append_event(conn, "NOTE", {"msg": "b"})
        append_event(conn, "NOTE", {"msg": "c"})
        # An attacker with file access can drop the triggers — the chain
        # must still expose the edit.
        conn.execute("DROP TRIGGER ledger_no_update")
        conn.execute("UPDATE ledger SET payload = '{\"msg\":\"forged\"}' WHERE seq = 2")
        conn.commit()
        v = verify_chain(conn)
        assert v["ok"] is False
        assert v["first_bad_seq"] == 2

    def test_payload_key_order_irrelevant(self):
        # same payload with different key insertion order hashes identically
        from ..store.ledger import canonical_json
        assert canonical_json({"b": 2, "a": 1}) == canonical_json({"a": 1, "b": 2})


class TestDBIntegration:
    def test_insert_prediction_appends_forecast_event(self, conn):
        rec = PredictionRecord(
            contract_id="mkt_1", venue="manifold",
            event_type="chokepoint.hormuz", p_sable=0.7, p_market=0.55,
        )
        insert_prediction(conn, rec)
        events = fetch_events(conn, event_type="FORECAST")
        assert len(events) == 1
        assert events[0]["payload"]["prediction_id"] == rec.id
        assert events[0]["payload"]["p_sable"] == 0.7

    def test_resolution_appends_event_once(self, conn):
        rec = PredictionRecord(
            contract_id="mkt_2", venue="manifold",
            event_type="chokepoint.hormuz", p_sable=0.6,
        )
        insert_prediction(conn, rec)
        resolve_prediction(conn, "mkt_2", 1, p_market_close=0.9)
        resolve_prediction(conn, "mkt_2", 0)          # already resolved — no-op
        events = fetch_events(conn, event_type="RESOLUTION")
        assert len(events) == 1
        assert events[0]["payload"]["outcome"] == 1
        assert verify_chain(conn)["ok"] is True

    def test_full_lifecycle_chain_intact(self, conn):
        for i in range(10):
            insert_prediction(conn, PredictionRecord(
                contract_id=f"c{i}", venue="manifold",
                event_type="port.rotterdam", p_sable=0.5,
            ))
            resolve_prediction(conn, f"c{i}", i % 2)
        v = verify_chain(conn)
        assert v["ok"] is True
        assert v["length"] == 20


class TestCommitReveal:
    def test_roundtrip(self):
        payload = {"contract_id": "x", "p_sable": 0.72}
        salt    = new_salt()
        pub     = commitment(payload, salt)
        assert verify_commitment(payload, salt, pub) is True

    def test_tampered_payload_fails(self):
        salt = new_salt()
        pub  = commitment({"p_sable": 0.72}, salt)
        assert verify_commitment({"p_sable": 0.99}, salt, pub) is False

    def test_wrong_salt_fails(self):
        payload = {"p_sable": 0.72}
        pub     = commitment(payload, new_salt())
        assert verify_commitment(payload, new_salt(), pub) is False
