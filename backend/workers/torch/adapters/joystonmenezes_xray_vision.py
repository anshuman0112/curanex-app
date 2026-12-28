"""Upper-limb X-ray check: DenseNet-121 by Joyston Menezes (MIT), trained on Stanford MURA, served as the repo's ONNX.
Preprocessing matches the repo; the threshold comes from tools/evaluate_bone.py.
"""

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from workers.common.adapter import ModelAdapter, Prediction

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "joystonmenezes_xray_vision"
MIN_SIDE = 90  # MURA images themselves can be this narrow
MAX_COLOUR = 12.0  # mean channel difference: X-rays are grey, so a colour photo is refused


def prep(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    s = 256 / max(img.size)
    img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (256, 256))
    canvas.paste(img, ((256 - img.width) // 2, (256 - img.height) // 2))
    return np.asarray(canvas, dtype=np.float32)[16:240, 16:240][np.newaxis] / 255.0


class Adapter(ModelAdapter):
    id = "joystonmenezes_xray_vision"

    def load(self) -> None:
        self.meta = json.loads((MODEL_DIR / "model_meta.json").read_text())
        path = MODEL_DIR / "model.onnx"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.meta["onnx_sha256"]:
            raise RuntimeError("model.onnx SHA-256 mismatch")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def validate(self, inputs: dict) -> list[str]:
        if not inputs.get("image_b64"):
            return ["image_b64: missing"]
        views = inputs.get("additional_views", [])
        if not isinstance(views, list) or len(views) > 3 or any(not isinstance(x, str) for x in views):
            return ["Use up to four views of the same X-ray study."]
        return []

    def predict(self, inputs: dict) -> Prediction:
        views = inputs.get("additional_views", [])
        errors = self.validate(inputs)
        if errors:
            raise ValueError(errors[0])
        images = [inputs["image_b64"], *views]
        if len(set(images)) != len(images):
            raise ValueError("please remove duplicate X-ray views")
        # The registry threshold was evaluated on the arithmetic mean of raw study scores.
        p = sum(self._score(encoded) for encoded in images) / len(images)
        t = self.meta["threshold"]
        label = "Possible abnormality" if p >= t else "No clear abnormality"
        warnings = ["This check reads arm and hand X-rays only: shoulder, upper arm, elbow, forearm, wrist, hand and fingers."]
        if len(images) == 1:
            warnings.append("Single view only. Other views may show a missed finding. Ask for a review of the full study.")
        else:
            warnings.append(f"Combined {len(images)} views. Have the full study reviewed by a radiologist.")
        return Prediction(
            model_id=self.id,
            label=label,
            warnings=warnings,
            probabilities={},  # threshold-adjusted scores are not calibrated probabilities
        )

    def _score(self, encoded: str) -> float:
        try:
            img = Image.open(io.BytesIO(base64.b64decode(encoded)))
            img.load()
        except (UnidentifiedImageError, OSError, ValueError) as e:
            raise ValueError("the image could not be read") from e
        if min(img.size) < MIN_SIDE:
            raise ValueError("the image is too small; please upload a clearer one")
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
        if float(np.abs(rgb[..., 0] - rgb[..., 2]).mean()) > MAX_COLOUR:
            raise ValueError("this looks like a colour photo, not an X-ray. Please upload the X-ray image")
        return float(self.session.run(["densenet121/probability:0"], {"inputs:0": prep(img)})[0][0, 1])
