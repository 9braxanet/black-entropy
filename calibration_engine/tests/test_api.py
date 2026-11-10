"""
calibration_engine/tests/test_api.py
Integration tests for the FastAPI server.
Uses httpx TestClient (synchronous) — no live server needed.
Run: pytest calibration_engine/tests/test_api.py -v
Requires: pip install httpx fastapi
"""
from __future__ import annotations
import json
import numpy as np
import pytest

# Guard: skip entire module if fastapi/httpx not installed
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from pathlib import Path
import tempfile
import os


@pytest.fixture
def client(tmp_path, monkeypatch):
    """
    Creates a test client with an isolated in-memory database.
    Patches the module-level _conn so each test gets a clean DB.
    """
    # Point DB to a temp file so tests don't pollute production data
    import calibration_engine.store.db as db_module
    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "test_calibration.db")

    # Also patch feedback bus and domain weights paths
    import calibration_engine.feedback.recalibrator as rec_module
    monkeypatch.setattr(rec_module, "WEIGHTS_PATH", tmp_path / "weights.json")
    monkeypatch.setattr(rec_module, "BUS_PATH", tmp_path / "feedback_bus.jsonl")

    # Reset module-level connection
    import calibration_engine.api.server as server_module
    server_module._conn = None

    from calibration_engine.api.server import app
    return TestClient(app)


class TestForecastEndpoint:

    def test_log_forecast_returns_201(self, client):
        resp = client.post("/forecast", json={
            "contract_id": "test_001",
            "venue":       "manifold",
            "event_type":  "fed_rate_decision",
            "p_sable":     0.45,
            "p_market":    0.40,
        })
        assert resp.status_code == 201
        assert "id" in resp.json()

    def test_log_forecast_with_full_fields(self, client):
        resp = client.post("/forecast", json={
            "contract_id": "test_002",
            "venue":       "kalshi",
            "event_type":  "election_outcome",
            "p_sable":     0.62,
            "ci_lo":       0.48,
            "ci_hi":       0.76,
            "p_market":    0.55,
            "regime":      "RISK_ON",
            "metadata":    {"question": "Will candidate X win?"},
        })
        assert resp.status_code == 201

    def test_duplicate_contract_id_allowed(self, client):
        """Same contract_id at different timestamps = valid (multiple forecasts)."""
        for _ in range(3):
            resp = client.post("/forecast", json={
                "contract_id": "dup_test",
                "venue":       "manifold",
                "event_type":  "macro_regime_shift",
                "p_sable":     0.30,
            })
            assert resp.status_code == 201


class TestResolveEndpoint:

    def _seed(self, client, contract_id="c001", event_type="fed_rate_decision"):
        client.post("/forecast", json={
            "contract_id": contract_id,
            "venue":       "manifold",
            "event_type":  event_type,
            "p_sable":     0.55,
            "p_market":    0.45,
        })

    def test_resolve_sets_outcome(self, client):
        self._seed(client)
        resp = client.post("/resolve", json={
            "contract_id":    "c001",
            "outcome":        1,
            "p_market_close": 0.88,
        })
        assert resp.status_code == 200
        assert resp.json()["status"] == "resolved"

    def test_resolve_unknown_contract_ok(self, client):
        """Resolving a contract not in DB is a no-op, not an error."""
        resp = client.post("/resolve", json={
            "contract_id": "nonexistent",
            "outcome":     0,
        })
        assert resp.status_code == 200


class TestMetricsEndpoint:

    def _seed_and_resolve(self, client, n=20, event_type="fed_rate_decision"):
        rng = np.random.default_rng(42)
        for i in range(n):
            p = float(rng.uniform(0.3, 0.7))
            cid = f"metric_{event_type}_{i}"
            client.post("/forecast", json={
                "contract_id": cid,
                "venue":       "manifold",
                "event_type":  event_type,
                "p_sable":     p,
                "p_market":    p - 0.05,
            })
            client.post("/resolve", json={
                "contract_id": cid,
                "outcome":     int(rng.binomial(1, p)),
            })

    def test_metrics_requires_minimum_resolved(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 422   # fewer than 5 resolved

    def test_metrics_returns_correct_fields(self, client):
        self._seed_and_resolve(client, n=20)
        resp = client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "brier"  in data
        assert "ece"    in data
        assert "murphy" in data
        assert "edge"   in data
        assert "n"      in data
        assert data["n"] == 20

    def test_metrics_brier_in_valid_range(self, client):
        self._seed_and_resolve(client, n=25)
        resp = client.get("/metrics")
        assert 0.0 <= resp.json()["brier"] <= 1.0

    def test_metrics_filtered_by_event_type(self, client):
        self._seed_and_resolve(client, n=10, event_type="election_outcome")
        self._seed_and_resolve(client, n=10, event_type="macro_regime_shift")
        resp = client.get("/metrics?event_type=election_outcome")
        assert resp.status_code == 200
        assert resp.json()["n"] == 10


class TestReliabilityEndpoint:

    def test_reliability_requires_minimum_data(self, client):
        resp = client.get("/reliability")
        assert resp.status_code == 422

    def test_reliability_returns_bins(self, client):
        rng = np.random.default_rng(1)
        for i in range(25):
            p   = float(rng.uniform(0.1, 0.9))
            cid = f"rel_{i}"
            client.post("/forecast", json={
                "contract_id": cid, "venue": "manifold",
                "event_type": "fed_rate_decision", "p_sable": p,
            })
            client.post("/resolve", json={
                "contract_id": cid, "outcome": int(rng.binomial(1, p))
            })
        resp = client.get("/reliability")
        assert resp.status_code == 200
        bins = resp.json()["bins"]
        assert len(bins) > 0
        for b in bins:
            assert "bin_centre"     in b
            assert "mean_predicted" in b
            assert "freq_actual"    in b
            assert "n"              in b


class TestDomainsEndpoint:

    def test_domains_returns_list(self, client):
        resp = client.get("/domains")
        assert resp.status_code == 200
        assert "domains" in resp.json()
        assert isinstance(resp.json()["domains"], list)


class TestRecalibrateEndpoint:

    def test_recalibrate_requires_minimum_data(self, client):
        resp = client.post("/recalibrate/fed_rate_decision")
        assert resp.status_code == 422

    def test_recalibrate_returns_platt_params(self, client):
        rng = np.random.default_rng(5)
        for i in range(25):
            p   = float(rng.uniform(0.2, 0.8))
            cid = f"recal_{i}"
            client.post("/forecast", json={
                "contract_id": cid, "venue": "manifold",
                "event_type": "fed_rate_decision", "p_sable": p, "p_market": p - 0.03,
            })
            client.post("/resolve", json={
                "contract_id": cid, "outcome": int(rng.binomial(1, p))
            })
        resp = client.post("/recalibrate/fed_rate_decision")
        assert resp.status_code == 200
        data = resp.json()
        assert "platt_a"  in data
        assert "platt_b"  in data
        assert "weight"   in data
        assert "brier"    in data
        assert data["n"]  == 25
