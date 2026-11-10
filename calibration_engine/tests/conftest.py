"""
calibration_engine/tests/conftest.py
Shared fixtures. `conn` gives every test module an isolated on-disk DB
with the full schema applied — never the production database.
"""
import pytest

from ..store.db import get_conn


@pytest.fixture
def conn(tmp_path):
    return get_conn(tmp_path / "test.db")
