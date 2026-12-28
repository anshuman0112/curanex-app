"""Storage retries and owner separation, using a temporary local account database."""
from contextlib import closing
from unittest.mock import patch

import httpx
import pytest
from cryptography.fernet import Fernet

from api import cloud


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://storage.example.test")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "synthetic")
    monkeypatch.setenv("RECORDS_KEY", Fernet.generate_key().decode())


def test_retry_uses_encrypted_persistent_queue(configured, monkeypatch):
    cloud.save("vitals", {"user_id": 31, "note": "synthetic-test-reading"})
    assert cloud.pending(31) == 1
    assert cloud.pending(32) == 0
    with patch.object(cloud, "_upload", side_effect=httpx.ConnectError("offline")) as upload:
        cloud.flush()
    with closing(cloud._queue()) as con, con:
        data, attempts = con.execute("SELECT payload, attempts FROM cloud_pending").fetchone()
        assert attempts == 1 and b"synthetic-test-reading" not in data
        con.execute("UPDATE cloud_pending SET due=0")
    monkeypatch.setenv("SUPABASE_URL", "https://other.example.test")
    assert cloud.pending(31) == 0
    monkeypatch.setenv("SUPABASE_URL", "https://storage.example.test")
    with patch.object(cloud, "_upload") as retry:
        cloud.flush()
    assert retry.call_args.args == upload.call_args.args
    assert cloud.pending(31) == 0


def test_missing_cloud_does_not_look_like_an_empty_account(client, configured):
    from tests.test_auth_records import signup

    headers, _ = signup(client, "sync@cloud.test", "patient")
    with patch("api.cloud.httpx.Client.post", side_effect=httpx.ConnectError("offline")):
        assert client.get("/me/data", headers=headers).status_code == 503


def test_prevent_wrong_owner_and_partial_history(configured):
    url = "https://storage.example.test"
    with patch("api.cloud.httpx.Client.post", return_value=httpx.Response(
        200, request=httpx.Request("POST", url), json=[{"name": "qa.json"}],
    )), patch("api.cloud.httpx.Client.get") as read:
        for row in ({"user_id": 20}, {"user_id": 19, "file_path": "20/qa.jpg"}):
            read.return_value = httpx.Response(200, request=httpx.Request("GET", url), json=row)
            with pytest.raises(cloud.StorageUnavailable):
                cloud.rows("uploads", 19)
        read.side_effect = httpx.ReadTimeout("test")
        with pytest.raises(cloud.StorageUnavailable):
            cloud.rows("uploads", 19)


def test_queued_readings_survive_restart_and_another_user_can_sync(configured):
    from api.routers import wearables

    user = 8321
    days = [{"date": "2026-12-12", "steps": 5240}]
    cloud.save("vitals", {"user_id": user, "days": days})
    cloud.save("vitals", {"user_id": user, "days": days, "live": {"steps": 5240}})
    cloud.save("vitals", {"user_id": user + 1, "days": days})
    with patch.object(cloud, "_upload", side_effect=[httpx.ConnectError("offline"), None]) as upload:
        cloud.flush()
    assert upload.call_count == 2
    assert cloud.pending(user) == 2 and cloud.pending(user + 1) == 0
    assert cloud.latest_pending("vitals", user + 1) is None
    try:
        wearables._restore(user)
        assert wearables.LIVE[user]["live"]["steps"] == 5240
    finally:
        wearables.LIVE.pop(user, None)
