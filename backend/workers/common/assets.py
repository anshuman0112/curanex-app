"""Load packaged weights, or an integrity-checked private copy on Vercel."""
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from urllib.request import Request, urlopen

WORKERS = Path(__file__).resolve().parents[1]


def model_asset(packaged: Path) -> Path:
    if packaged.is_file():
        return packaged
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    key = os.getenv("SUPABASE_SECRET_KEY", "")
    if not url or not key:
        return packaged
    manifest = json.loads(Path(__file__).with_name("hosted_assets.json").read_text())
    asset = manifest.get(packaged.relative_to(WORKERS).as_posix())
    if asset is None:
        return packaged

    digest = asset["sha256"]
    cache = Path(gettempdir()) / "curanex-models"
    cache.mkdir(exist_ok=True)
    target = cache / f"{digest}.onnx"
    if target.is_file():
        return target
    temporary = None
    try:
        with NamedTemporaryFile(dir=cache, delete=False) as out:
            temporary = Path(out.name)
            for index in range(asset["parts"]):
                endpoint = f"{url}/storage/v1/object/authenticated/curanex-vercel-models/{digest}/{index:02d}"
                request = Request(endpoint, headers={"apikey": key, "Authorization": f"Bearer {key}"})
                with urlopen(request, timeout=35) as response:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
        with temporary.open("rb") as model:
            if temporary.stat().st_size != asset["size"] or hashlib.file_digest(model, "sha256").hexdigest() != digest:
                raise RuntimeError("Downloaded model did not match its shipped checksum")
        temporary.replace(target)
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
