"""Replay the two image checks locally. Run in backend with the optional MURA and BBBC041 fixtures."""
import base64
import io
import json
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workers.torch.adapters.joystonmenezes_xray_vision import Adapter as Arm  # noqa: E402
from workers.torch.adapters.malaria_cell_check import Adapter as Malaria  # noqa: E402

DATA = ROOT / "data/eval"


def encode(image, fmt="PNG"):
    out = io.BytesIO()
    image.save(out, fmt, quality=95)
    return base64.b64encode(out.getvalue()).decode()


def malaria():
    model = Malaria()
    model.load()
    rng = random.Random(42)  # noqa: S311 reproducible sampling
    counts = Counter()
    with zipfile.ZipFile(DATA / "bbbc041/data.zip") as z:
        names = z.namelist()
        paths = {Path(n).name: n for n in names if n.lower().endswith(".png")}
        groups = {0: [], 1: []}
        for table in (n for n in names if n.endswith(("training.json", "test.json"))):
            for page in json.loads(z.read(table)):
                name = Path(page["image"]["pathname"]).name
                for obj in page["objects"]:
                    c = obj["category"]
                    if c in {"red blood cell", "ring", "trophozoite", "schizont", "gametocyte"}:
                        groups[int(c != "red blood cell")].append((name, obj["bounding_box"]))
        sample = [(n, rect, y) for y in (0, 1) for n, rect in rng.sample(groups[y], 800)]
        page_name = None
        for name, rect, y in sorted(sample, key=lambda item: item[0]):
            if name not in paths:
                counts["missing"] += 1
                continue
            if name != page_name:
                slide = Image.open(io.BytesIO(z.read(paths[name]))).convert("RGB")
                page_name = name
            lo, hi = rect["minimum"], rect["maximum"]
            cell = slide.crop((lo["c"], lo["r"], hi["c"], hi["r"]))
            try:
                result = model.predict({"image_b64": encode(cell)})
            except ValueError:
                counts[y, "rejected"] += 1
                continue
            counts[y, result.label] += 1
    print("Cell labels by reference (1 = parasitized):", counts)


def elbow():
    model = Arm()
    model.load()
    groups = Counter()
    for study in sorted((DATA / "mura/MURA-v1.1/valid/XR_ELBOW").glob("*/study*_*")):
        views = []
        for path in sorted(study.glob("image*.png"))[:4]:
            image = Image.open(path).convert("RGB")
            image.thumbnail((1100, 1100))
            views.append(encode(image, "JPEG"))
        if not views:
            continue
        label = study.name.split("_")[-1]
        try:
            single = model.predict({"image_b64": views[0]})
            combined = model.predict({"image_b64": views[0], "additional_views": views[1:]})
        except ValueError:
            groups[label, "rejected"] += 1
            continue
        groups[label, single.label, combined.label] += 1
    print("Study reference, first view, combined:", groups)


if __name__ == "__main__":
    elbow()
    malaria()

