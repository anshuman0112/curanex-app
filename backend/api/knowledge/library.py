"""Restore the reference-only FTS index to writable storage on a cold instance."""
import gzip
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir

import httpx

from api.core.logging import log

MANIFEST = Path(__file__).resolve().parents[2] / "knowledge" / "hosted_library.json"
_lock = threading.Lock()


class LibraryUnavailable(Exception):
    pass


def hosted_index() -> Path:
    """Only accept the complete SQLite file that matches the release manifest."""
    return _restore(MANIFEST, ".db")


def semantic_assets() -> tuple[Path, Path]:
    return (_restore(MANIFEST.with_name("embeddings.npy.json"), ".npy"),
            _restore(MANIFEST.with_name("embedding_ids.json.json"), ".json"))


def _restore(manifest: Path, extension: str) -> Path:
    with _lock:
        temporary = None
        try:
            meta = json.loads(manifest.read_text())
            digest = meta["sha256"]
            directory = Path(gettempdir()) / "curanex-knowledge"
            directory.mkdir(mode=0o700, exist_ok=True)
            target = directory / f"{digest}{extension}"
            if target.is_file():
                return target
            url = os.environ["SUPABASE_URL"].rstrip("/")
            key = os.environ["SUPABASE_SECRET_KEY"]
            base = f"{url}/storage/v1/object/authenticated/curanex-vercel-models/library/{digest}"
            headers = {"apikey": key, "Authorization": f"Bearer {key}"}
            with httpx.Client(headers=headers, timeout=30, transport=httpx.HTTPTransport(retries=1)) as client:
                def part(index: int) -> bytes:
                    response = client.get(f"{base}/{index:02d}.gz")
                    response.raise_for_status()
                    return gzip.decompress(response.content)

                with NamedTemporaryFile(dir=directory, delete=False) as output:
                    temporary = Path(output.name)
                    checksum = hashlib.sha256()
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        for start in range(0, meta["parts"], 4):
                            for chunk in pool.map(part, range(start, min(start + 4, meta["parts"]))):
                                checksum.update(chunk)
                                output.write(chunk)
                if temporary.stat().st_size != meta["size"] or checksum.hexdigest() != digest:
                    raise ValueError("Reference index checksum mismatch")
                temporary.replace(target)
            return target
        except (OSError, httpx.HTTPError, ValueError, KeyError, EOFError) as exc:
            log.warning("reference_index_unavailable", error=type(exc).__name__)
            raise LibraryUnavailable("The reference library could not be loaded. Please retry shortly.") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
