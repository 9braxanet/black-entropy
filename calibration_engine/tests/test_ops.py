"""
calibration_engine/tests/test_ops.py
Operational utilities: webhook notify, API write guard, and the
status / backup / anchor / commit / reveal commands.
"""
from __future__ import annotations
import json
import sys
import pytest

from ..notify import notify
from ..store.db import get_conn, insert_prediction, PredictionRecord
from ..store.ledger import fetch_events, verify_chain


@pytest.fixture(autouse=True)
def _isolated_runtime(monkeypatch, tmp_path):
    """Every test here runs against throwaway paths — DB, breaker state,
    agent queues, and repo root — so commands can't touch real data."""
    import main as main_module
    import calibration_engine.store.db as db_module
    import sable.decision.engine as engine_module
    import sable_agent.gates as gates_module
    monkeypatch.delenv("BLACK_ENTROPY_DB", raising=False)
    monkeypatch.delenv("BLACK_ENTROPY_WEBHOOK", raising=False)
    monkeypatch.delenv("BLACK_ENTROPY_API_TOKEN", raising=False)
    monkeypatch.delenv("BLACK_ENTROPY_READONLY", raising=False)
    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "ops.db")
    monkeypatch.setattr(engine_module, "STATE_PATH", tmp_path / "circuit_state.json")
    monkeypatch.setattr(gates_module, "QUEUE_DIR", tmp_path / "queues")
    monkeypatch.setattr(main_module, "ROOT", tmp_path)


def _seed_one() -> None:
    conn = get_conn()
    insert_prediction(conn, PredictionRecord(
        contract_id="ops_001", venue="manifold",
        event_type="chokepoint_closure", p_sable=0.2, p_market=0.15,
    ))
    conn.close()


# ── notify ────────────────────────────────────────────────────────────────────

class TestNotify:

    def test_noop_without_webhook_env(self, monkeypatch):
        import requests
        def boom(*a, **kw):   # must not be reached
            raise AssertionError("no POST without BLACK_ENTROPY_WEBHOOK")
        monkeypatch.setattr(requests, "post", boom)
        assert notify("t", "m") is False

    def test_posts_when_configured(self, monkeypatch):
        import requests
        seen = {}
        class _Resp:
            status_code = 200
        def fake_post(url, json=None, timeout=None):
            seen.update(url=url, body=json, timeout=timeout)
            return _Resp()
        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setenv("BLACK_ENTROPY_WEBHOOK", "https://example.invalid/hook")
        assert notify("Halt", "breaker tripped") is True
        assert seen["url"] == "https://example.invalid/hook"
        assert seen["body"]["title"] == "Halt"
        assert seen["body"]["message"] == "breaker tripped"
        assert "ts" in seen["body"]

    def test_delivery_failure_is_swallowed(self, monkeypatch):
        import requests
        def fake_post(*a, **kw):
            raise OSError("connection refused")
        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setenv("BLACK_ENTROPY_WEBHOOK", "https://example.invalid/hook")
        assert notify("t", "m") is False   # never raises


# ── API write guard ───────────────────────────────────────────────────────────

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    import calibration_engine.api.server as server_module
    server_module._conn = None   # fresh conn against the isolated DB_PATH
    return TestClient(server_module.app)


FORECAST = {"contract_id": "g1", "venue": "manifold",
            "event_type": "chokepoint_closure", "p_sable": 0.2}


class TestWriteGuard:

    def test_open_by_default(self, client):
        assert client.post("/forecast", json=FORECAST).status_code == 201

    def test_readonly_blocks_writes_not_reads(self, client, monkeypatch):
        monkeypatch.setenv("BLACK_ENTROPY_READONLY", "1")
        assert client.post("/forecast", json=FORECAST).status_code == 403
        assert client.post("/resolve",
                           json={"contract_id": "g1", "outcome": 1}).status_code == 403
        assert client.get("/domains").status_code == 200
        assert client.get("/ledger/verify").status_code == 200

    def test_token_required_when_set(self, client, monkeypatch):
        monkeypatch.setenv("BLACK_ENTROPY_API_TOKEN", "s3cret")
        assert client.post("/forecast", json=FORECAST).status_code == 401
        assert client.post("/forecast", json=FORECAST,
                           headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/forecast", json=FORECAST,
                           headers={"Authorization": "Bearer s3cret"}).status_code == 201
        assert client.get("/credibility").status_code == 200   # reads stay open


# ── status / backup / anchor ──────────────────────────────────────────────────

class TestStatusCommand:

    def test_status_reports_healthy(self, capsys):
        import main as main_module
        _seed_one()
        assert main_module.cmd_status() == 0
        out = capsys.readouterr().out
        assert "ok=True" in out
        assert "1 total" in out
        assert "breaker:    closed" in out

    def test_status_flags_open_breaker(self, capsys, tmp_path):
        import main as main_module
        import sable.decision.engine as engine_module
        _seed_one()
        engine_module.STATE_PATH.write_text(json.dumps({"open": True, "peak": 1.0}))
        main_module.cmd_status()
        assert "OPEN" in capsys.readouterr().out


class TestBackupCommand:

    def test_backup_creates_chain_verified_copy(self, tmp_path):
        import main as main_module
        import sqlite3
        _seed_one()
        assert main_module.cmd_backup() == 0
        copies = list((tmp_path / "backups").glob("ops-*.db"))
        assert len(copies) == 1
        dst = sqlite3.connect(str(copies[0]))
        dst.row_factory = sqlite3.Row
        v = verify_chain(dst)
        dst.close()
        assert v["ok"] and v["length"] == 1


class TestAnchorCommand:

    def test_anchor_writes_row_and_note_event(self, tmp_path, monkeypatch):
        import shutil
        import main as main_module
        # Pin the plain-anchor path: no subcommand, no OTS client, no signing
        # key — stamping/signing have their own tests in test_anchoring.py.
        real_which = shutil.which
        monkeypatch.setattr(sys, "argv", ["main.py", "anchor"])
        monkeypatch.setattr(main_module, "_ots_bin", lambda: None)
        monkeypatch.setattr(shutil, "which",
                            lambda name, *a, **kw: None if name == "ots"
                            else real_which(name, *a, **kw))
        monkeypatch.delenv("BLACK_ENTROPY_SIGNING_KEY", raising=False)
        _seed_one()
        assert main_module.cmd_anchor() == 0
        assert main_module.cmd_anchor() == 0

        rows = [l for l in (tmp_path / "ANCHORS.md").read_text().splitlines()
                if l.startswith("| 2")]
        assert len(rows) == 2

        conn = get_conn()
        notes = fetch_events(conn, event_type="NOTE")
        v     = verify_chain(conn)
        conn.close()
        assert len(notes) == 2
        assert notes[0]["payload"]["kind"] == "anchor"
        # Each anchor records the head as it was BEFORE its own NOTE event
        assert notes[0]["payload"]["anchored_length"] == v["length"] - 1
        assert v["ok"]


# ── commit / reveal ───────────────────────────────────────────────────────────

class TestCommitReveal:

    PAYLOAD = '{"p":0.12,"question":"Will X happen?"}'

    def test_roundtrip(self, capsys, monkeypatch):
        import main as main_module
        monkeypatch.setattr(sys, "argv", ["main.py", "commit", self.PAYLOAD])
        assert main_module.cmd_commit() == 0
        out = json.loads(capsys.readouterr().out)
        assert len(out["commitment"]) == 64 and len(out["salt"]) == 32

        monkeypatch.setattr(sys, "argv",
                            ["main.py", "reveal", self.PAYLOAD,
                             out["salt"], out["commitment"]])
        assert main_module.cmd_reveal() == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True

    def test_reveal_rejects_tampered_payload(self, capsys, monkeypatch):
        import main as main_module
        monkeypatch.setattr(sys, "argv", ["main.py", "commit", self.PAYLOAD])
        main_module.cmd_commit()
        out = json.loads(capsys.readouterr().out)

        tampered = self.PAYLOAD.replace("0.12", "0.80")
        monkeypatch.setattr(sys, "argv",
                            ["main.py", "reveal", tampered,
                             out["salt"], out["commitment"]])
        assert main_module.cmd_reveal() == 1
        assert json.loads(capsys.readouterr().out)["ok"] is False

    def test_commit_rejects_bad_json(self, monkeypatch, capsys):
        import main as main_module
        monkeypatch.setattr(sys, "argv", ["main.py", "commit", "{not json"])
        assert main_module.cmd_commit() == 2
        capsys.readouterr()
