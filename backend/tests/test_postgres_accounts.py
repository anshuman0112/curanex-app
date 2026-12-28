"""Verify the Postgres account adapter against a disposable Supabase-style schema."""
import os
from pathlib import Path
from unittest.mock import patch

import psycopg
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from api import cloud
from api.auth import store
from api.main import create_app
from tests.test_auth_records import CASE, PW, signup


@pytest.mark.skipif(not os.getenv("CURANEX_TEST_POSTGRES_DSN"), reason="requires a disposable PostgreSQL database")
def test_hosted_accounts_and_records(monkeypatch):
    dsn = os.environ["CURANEX_TEST_POSTGRES_DSN"]
    # Guard this destructive setup by limiting it to a fresh, explicitly named database.
    with psycopg.connect(dsn, autocommit=True) as setup:
        assert setup.info.dbname == "curanex_test"
        assert not setup.execute("SELECT to_regnamespace('curanex_private')").fetchone()[0]
        for role in ("anon", "authenticated", "service_role"):
            setup.execute(f"CREATE ROLE {role}")  # noqa: S608 fixed identifiers
        schema = Path(__file__).parents[1] / "supabase" / "accounts.sql"
        setup.execute(schema.read_text(encoding="utf-8-sig"))

        monkeypatch.setenv("CURANEX_POSTGRES_DSN", dsn)
        monkeypatch.setenv("SUPABASE_URL", "")
        monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
        monkeypatch.setenv("RECORDS_KEY", Fernet.generate_key().decode())
        client = TestClient(create_app())
        patient, owner = signup(client, "patient@example.test", "patient")
        other, _ = signup(client, "other@example.test", "patient")
        assert client.post("/auth/signup", json={
            "email": "admin@curanex.test", "password": PW, "name": "Reserved", "role": "patient",
        }).status_code == 409
        assert client.post("/auth/signup", json={
            "email": "patient@example.test", "password": PW, "name": "Duplicate", "role": "patient",
        }).status_code == 409

        response = client.post("/records/cases", json=CASE, headers=patient)
        assert response.status_code == 200
        case = response.json()
        assert client.get("/records/cases", headers=other).json() == []
        assert client.get("/records/cases", headers=patient).json()[0]["id"] == case["id"]
        data = setup.execute("SELECT data FROM curanex_private.cases WHERE id = %s", (case["id"],)).fetchone()[0]
        assert store.unseal(data)["symptoms"] == CASE["symptoms"]

        first_key = client.post("/v1/wearables/device-key", headers=patient).json()["key"]
        next_key = client.post("/v1/wearables/device-key", headers=patient).json()["key"]
        assert store.user_for_sync_key(first_key) is None
        assert store.user_for_sync_key(next_key)["id"] == owner["id"]
        assert client.post("/auth/logout", headers=patient).status_code == 200
        assert client.get("/auth/me", headers=patient).status_code == 401

        monkeypatch.setenv("SUPABASE_URL", "https://storage.example.test")
        monkeypatch.setenv("SUPABASE_SECRET_KEY", "synthetic")
        cloud.save("vitals", {"user_id": owner["id"], "days": [{"steps": 321}]})
        assert cloud.latest_pending("vitals", owner["id"])["days"][0]["steps"] == 321
        assert cloud.pending(owner["id"]) == 1
        with patch.object(cloud, "_upload") as upload:
            cloud.flush()
        upload.assert_called_once()
        assert cloud.pending(owner["id"]) == 0
