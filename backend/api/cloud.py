"""Per-user storage in Supabase (owner, 2026-11-13: "every detail stored, chat history to reports, individually per user").

Server-side only, with the secret key from backend/.env (SUPABASE_URL, SUPABASE_SECRET_KEY). Everything lives in the private
Storage bucket BUCKET, one folder per user: <user_id>/<kind>/<time>-<id>.json for records (chats, results, reports, cases, plans)
and <user_id>/<file> for uploaded images and reports. (The API keys cannot create database tables, so records are JSON objects;
backend/supabase/schema.sql is the table version if a database password is added later.) Nothing here is public.
Writes are queued on disk before returning. Stable object paths make retries safe after a restart.
"""
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import httpx

from api.auth import store
from api.core.logging import log

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
BUCKET = "curanex-uploads"
TIMEOUT = 20


def _env(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    if "PYTEST_CURRENT_TEST" in os.environ or not ENV_FILE.exists():
        return ""
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip()
    return ""


def _conf() -> tuple[str, str]:
    return _env("SUPABASE_URL").rstrip("/"), _env("SUPABASE_SECRET_KEY")


def _bucket() -> str:
    return _env("SUPABASE_STORAGE_BUCKET") or BUCKET


def _queue_project() -> str:
    url, _ = _conf()
    bucket = _bucket()
    # Preserve existing queued records for the default bucket.
    return url if bucket == BUCKET else f"{url}/{bucket}"


def enabled() -> bool:
    url, key = _conf()
    return bool(url and key)


def _headers(extra: dict | None = None) -> dict:
    _, key = _conf()
    return {"apikey": key, "Authorization": f"Bearer {key}", **(extra or {})}


class StorageUnavailable(Exception):
    """Storage is configured but the server could not confirm the operation."""


_wake = threading.Event()
_drain_lock = threading.Lock()


def _queue():
    if store.postgres_enabled():
        return store.connect()
    path = store.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS cloud_pending (
        seq INTEGER PRIMARY KEY, project TEXT NOT NULL, object_path TEXT NOT NULL,
        content_type TEXT NOT NULL, payload BLOB NOT NULL, attempts INTEGER DEFAULT 0,
        due REAL DEFAULT 0, UNIQUE(project, object_path))""")
    return db


def _enqueue(path: str, data: bytes, mime: str) -> None:
    # Use the same private key as the local health records. Never queue the Supabase key.
    encrypted = store.records_cipher().encrypt(data)
    with closing(_queue()) as db, db:
        db.execute("INSERT INTO cloud_pending(project, object_path, content_type, payload) VALUES (?, ?, ?, ?)",
                   (_queue_project(), path, mime, encrypted))
    _wake.set()


def pending(user_id: int) -> int:
    if not enabled():
        return 0
    with closing(_queue()) as db:
        return db.execute("SELECT count(*) AS pending FROM cloud_pending WHERE project=? AND object_path LIKE ?",
                          (_queue_project(), f"{int(user_id)}/%")).fetchone()["pending"]


def flush() -> None:
    """One uploader per API process. Retries use the same path even after an ambiguous network failure."""
    if not enabled():
        return
    with _drain_lock, closing(_queue()) as db:
        project = _queue_project()
        query = """SELECT seq, object_path, content_type, payload, attempts FROM cloud_pending
                   WHERE project=? AND due<=? AND NOT EXISTS (
                       SELECT 1 FROM cloud_pending older
                       WHERE older.project=cloud_pending.project AND older.seq<cloud_pending.seq
                       AND substr(older.object_path, 1, instr(older.object_path, '/')) =
                           substr(cloud_pending.object_path, 1, instr(cloud_pending.object_path, '/'))
                   ) ORDER BY seq LIMIT 1"""
        if store.postgres_enabled():
            query = query.replace("instr(", "strpos(") + " FOR UPDATE SKIP LOCKED"
        for _ in range(32):
            with db:
                job = db.execute(query, (project, time.time())).fetchone()
                if job is None:
                    return
                seq, attempts = job["seq"], job["attempts"]
                try:
                    _upload(job["object_path"], store.records_cipher().decrypt(bytes(job["payload"])), job["content_type"])
                except Exception as exc:
                    log.warning("cloud_upload_deferred", error=type(exc).__name__, attempt=attempts + 1)
                    db.execute("UPDATE cloud_pending SET attempts=attempts+1, due=? WHERE seq=?",
                               (time.time() + min(300, 2 ** min(attempts + 1, 9)), seq))
                    continue
                db.execute("DELETE FROM cloud_pending WHERE seq=?", (seq,))
        _wake.set()


def sync_loop(stop: threading.Event) -> None:
    while not stop.is_set():
        _wake.clear()
        try:
            flush()
        except Exception as exc:
            log.warning("cloud_queue_error", error=type(exc).__name__)
        _wake.wait(2)


def start_sync():
    stop = threading.Event()
    worker = threading.Thread(target=sync_loop, args=(stop,), daemon=True)
    worker.start()
    return stop


OWNER = {"doctor_plans": "patient_id"}  # whose folder a record belongs in (default user_id)


def save(table: str, row: dict) -> None:
    if not enabled():
        return
    owner = row.get(OWNER.get(table, "user_id"))
    if owner is None:
        return
    now = time.time()
    record = {"id": uuid.uuid4().hex[:12], "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), **row}
    name = f"{int(owner)}/{table}/{int(now * 1000):014d}-{record['id']}.json"
    _enqueue(name, json.dumps(record, ensure_ascii=False, default=str).encode("utf-8"), "application/json")


def _upload(path: str, data: bytes, mime: str) -> None:
    url, _ = _conf()
    response = httpx.post(f"{url}/storage/v1/object/{_bucket()}/{path}", content=data,
                          headers=_headers({"Content-Type": mime, "x-upsert": "true"}), timeout=httpx.Timeout(60, connect=8))
    response.raise_for_status()


def save_file(user_id: int, name: str, data: bytes, mime: str = "application/octet-stream") -> str | None:
    """Store a file under <user_id>/<name> in the private bucket. Returns the queued path."""
    if not enabled():
        return None
    if "/" in name or "\\" in name or name in {"", ".", ".."}:
        raise ValueError("Expected a single filename")
    path = f"{int(user_id)}/{name}"
    _enqueue(path, data, mime)
    return path


def read_session_image(user_id: int, image_id: str) -> bytes | None:
    """Read a validated image scoped to the account that uploaded it."""
    if not enabled():
        raise StorageUnavailable("Screening upload storage is unavailable")
    path = f"{int(user_id)}/{image_id}.jpg"
    with closing(_queue()) as db:
        queued = db.execute("SELECT payload FROM cloud_pending WHERE project=? AND object_path=? ORDER BY seq DESC LIMIT 1",
                            (_queue_project(), path)).fetchone()
    if queued:
        return store.records_cipher().decrypt(bytes(queued["payload"]))
    url, _ = _conf()
    try:
        response = httpx.get(f"{url}/storage/v1/object/authenticated/{_bucket()}/{path}",
                             headers=_headers(), timeout=TIMEOUT)
        if response.status_code == 404:
            return None
        if response.status_code == 400:
            # Supabase also returns HTTP 400 for an absent object in a private bucket.
            try:
                error = response.json()
            except ValueError:
                error = None
            if isinstance(error, dict) and str(error.get("statusCode")) == "404" and error.get("error") == "not_found":
                return None
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise StorageUnavailable("Screening upload storage is unavailable") from exc
    return response.content


def ensure_bucket() -> None:
    if not enabled():
        return
    url, _ = _conf()
    try:
        r = httpx.post(f"{url}/storage/v1/bucket", json={"id": _bucket(), "name": _bucket(), "public": False},
                       headers=_headers(), timeout=TIMEOUT)
        if r.status_code not in (200, 201, 400, 409):
            log.warning("cloud_bucket_error", status=r.status_code)
    except Exception as e:
        log.warning("cloud_bucket_error", error=type(e).__name__)


def latest_pending(table: str, user_id: int) -> dict | None:
    """A restart can precede the next successful sync. Prefer the latest unsent snapshot."""
    if not enabled():
        return None
    with closing(_queue()) as db:
        job = db.execute("""SELECT payload FROM cloud_pending WHERE project=? AND object_path LIKE ?
                            ORDER BY seq DESC LIMIT 1""", (_queue_project(), f"{int(user_id)}/{table}/%")).fetchone()
    if not job:
        return None
    return json.loads(store.records_cipher().decrypt(bytes(job["payload"])))


def rows(table: str, user_id: int, limit: int = 100, user_column: str = "user_id") -> list[dict]:
    """The user's own records of one kind, newest first (only files inside that user's folder are read)."""
    if not enabled():
        return []
    url, _ = _conf()
    prefix = f"{int(user_id)}/{table}/"
    try:
        with httpx.Client(headers=_headers(), timeout=TIMEOUT, transport=httpx.HTTPTransport(retries=2)) as client:
            result = client.post(f"{url}/storage/v1/object/list/{_bucket()}", json={
                "prefix": prefix, "limit": limit, "sortBy": {"column": "name", "order": "desc"},
            })
            result.raise_for_status()
            names = [item["name"] for item in result.json() if item.get("name", "").endswith(".json")]

            def read(name: str) -> dict:
                if "/" in name or "\\" in name:
                    raise StorageUnavailable("Unexpected object name")
                obj = client.get(f"{url}/storage/v1/object/{_bucket()}/{prefix}{name}")
                obj.raise_for_status()
                row = obj.json()
                if int(row[user_column]) != int(user_id):
                    raise StorageUnavailable("Storage owner mismatch")
                path = row.get("file_path")
                if path and (not path.startswith(f"{int(user_id)}/") or len(path.split("/")) != 2 or "%" in path or "\\" in path):
                    raise StorageUnavailable("File owner mismatch")
                return row

            with ThreadPoolExecutor(8) as pool:
                records = list(pool.map(read, names))
        return sorted(records, key=lambda row: row.get("created_at", ""), reverse=True)
    except Exception as exc:
        log.warning("cloud_read_error", table=table, error=type(exc).__name__)
        raise StorageUnavailable("Could not load saved records. Please retry.") from exc


def signed_url(path: str, seconds: int = 3600) -> str | None:
    """A temporary link so the owner can open their own file."""
    if not (enabled() and path):
        return None
    if not re.fullmatch(r"[0-9]+/[A-Za-z0-9_-]+\.[A-Za-z0-9]+", path):
        raise StorageUnavailable("Invalid file location")
    url, _ = _conf()
    try:
        r = httpx.post(f"{url}/storage/v1/object/sign/{_bucket()}/{path}", json={"expiresIn": seconds}, headers=_headers(), timeout=TIMEOUT)
        r.raise_for_status()
        return f"{url}/storage/v1{r.json()['signedURL']}"
    except Exception as exc:
        raise StorageUnavailable("Could not open saved file. Please retry.") from exc
