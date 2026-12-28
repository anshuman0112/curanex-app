"""Curanex library search for the doctor module: keyword (SQLite FTS5, BM25) + meaning (all-MiniLM-L6-v2 vectors), merged by
reciprocal-rank fusion. Every hit carries its source, title, section, url and licence so answers can cite it.
Built by backend/knowledge/ingest.py into backend/data/knowledge/. Works with keyword search alone if vectors are missing.
"""

import json
import os
import re
import sqlite3
import threading
from functools import lru_cache

import numpy as np

from knowledge.common import DATA
from api.knowledge.library import hosted_index, semantic_assets, LibraryUnavailable
from api.core.logging import log

DB = DATA / "library.db"
EMB = DATA / "embeddings.npy"
EMB_IDS = DATA / "embedding_ids.json"
RRF_K = 60
_lock = threading.Lock()
STOP = {"the", "and", "for", "with", "from", "this", "that", "have", "has", "had", "are", "was", "were", "what", "which", "patient", "days"}


@lru_cache(maxsize=1)
def _vectors() -> tuple[np.ndarray, list[str]] | None:
    if os.getenv("HOSTED_DOCTOR_LIBRARY") == "1":
        matrix, ids = semantic_assets()
        return np.load(matrix, mmap_mode="r", allow_pickle=False).astype(np.float32, copy=False), json.loads(ids.read_text())
    if not (EMB.exists() and EMB_IDS.exists()):
        return None
    return np.load(EMB).astype(np.float32), json.loads(EMB_IDS.read_text())


def _embedder():
    from api.orchestrator.retriever import warming_up, get_embedder

    return None if warming_up.is_set() else get_embedder()


def _connect() -> sqlite3.Connection:
    if os.getenv("HOSTED_DOCTOR_LIBRARY") == "1":
        path = hosted_index()
        con = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, check_same_thread=False)
        con.row_factory = sqlite3.Row
        return con
    if not DB.exists():
        raise FileNotFoundError("The Curanex library is not built yet: run `python -m knowledge.ingest` in backend/.")
    con = sqlite3.connect(DB, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def _fts_query(text: str) -> str:
    words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower()) if w not in STOP]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words)) or '""'


def _row(r: sqlite3.Row) -> dict:
    out = {k: r[k] for k in ("id", "source", "title", "section", "url", "licence", "part", "text")}
    out.update(json.loads(r["extra"] or "{}"))
    return out


def search(query: str, k: int = 8, sources: tuple[str, ...] | None = None, pool: int = 60) -> list[dict]:
    """Top-k passages for the query. Each result has `score` (fused rank) and `similarity` (cosine, None without vectors)."""
    con = _connect()
    with _lock:
        where = f" AND c.source IN ({','.join('?' * len(sources))})" if sources else ""
        kw = con.execute(
            f"SELECT c.id FROM chunks_fts f JOIN chunks c ON c.rowid = f.rowid WHERE chunks_fts MATCH ?{where} ORDER BY bm25(chunks_fts) LIMIT ?",
            (_fts_query(query), *(sources or ()), pool)).fetchall()
    ranks: dict[str, float] = {}
    for i, r in enumerate(kw):
        ranks[r["id"]] = ranks.get(r["id"], 0) + 1 / (RRF_K + i + 1)
    sims: dict[str, float] = {}
    try:
        vec = _vectors()
        embed = _embedder() if vec else None
    except (LibraryUnavailable, OSError, ValueError, RuntimeError, ImportError) as exc:
        log.warning("doctor_keyword_only", error=type(exc).__name__)
        vec = embed = None
    if vec and embed:
        matrix, ids = vec
        q = np.asarray(embed([query]), dtype=np.float32)[0]
        scores = matrix @ q
        allowed = None
        if sources:
            with _lock:
                allowed = {r["id"] for r in con.execute(f"SELECT id FROM chunks WHERE source IN ({','.join('?' * len(sources))})", sources)}
        order = [i for i in np.argsort(-scores) if allowed is None or ids[i] in allowed][:pool]
        for rank, i in enumerate(order):
            ranks[ids[i]] = ranks.get(ids[i], 0) + 1 / (RRF_K + rank + 1)
            sims[ids[i]] = float(scores[i])
    best = sorted(ranks, key=ranks.get, reverse=True)[:k]
    if not best:
        con.close()
        return []
    with _lock:
        rows = {r["id"]: _row(r) for r in con.execute(f"SELECT * FROM chunks WHERE id IN ({','.join('?' * len(best))})", best)}
    con.close()
    return [{**rows[i], "score": round(ranks[i], 5), "similarity": sims.get(i)} for i in best if i in rows]


def drug_sections(drug: str, fields: tuple[str, ...]) -> list[dict]:
    """Exact label sections for one medicine (copied text only). Empty if the medicine has no label in the library."""
    con = _connect()
    with _lock:
        rows = [_row(r) for r in con.execute("SELECT * FROM chunks WHERE source LIKE 'Drug label%' AND lower(json_extract(extra, '$.drug')) = ?",
                                              (drug.strip().lower(),))]
    con.close()
    return sorted([r for r in rows if r.get("field") in fields], key=lambda r: (fields.index(r["field"]), r["part"]))


def chapters(titles: list[str], section: str) -> list[dict]:
    """Fetch only the requested clinical section of each exact reference chapter."""
    if not titles or (os.getenv("HOSTED_DOCTOR_LIBRARY") != "1" and not DB.exists()):
        return []
    con = _connect()
    try:
        rows = con.execute(
            f"SELECT * FROM chunks WHERE source='StatPearls' AND section=? "
            f"AND title COLLATE NOCASE IN ({','.join('?' * len(titles))}) ORDER BY part",
            (section, *titles))
        return [_row(r) for r in rows]
    finally:
        con.close()


@lru_cache(maxsize=2)
def label_names() -> tuple[str, ...]:
    """Index only public label metadata, never patient queries."""
    if os.getenv("HOSTED_DOCTOR_LIBRARY") != "1" and not DB.exists():
        return ()
    con = _connect()
    try:
        return tuple(row[0] for row in con.execute(
            "SELECT DISTINCT lower(json_extract(extra, '$.drug')) FROM chunks WHERE source LIKE 'Drug label%'"
        ) if row[0] and len(row[0]) > 3)
    finally:
        con.close()


@lru_cache(maxsize=1)
def clinical_titles() -> dict[str, str]:
    """Public chapter titles with evaluation or management coverage."""
    if os.getenv("HOSTED_DOCTOR_LIBRARY") != "1" and not DB.exists():
        return {}
    con = _connect()
    try:
        rows = con.execute("""SELECT DISTINCT title FROM chunks WHERE source='StatPearls'
                              AND section IN ('Evaluation','Treatment / Management')
                              ORDER BY length(title), title""")
        return {r["title"].casefold(): r["title"] for r in rows}
    finally:
        con.close()
