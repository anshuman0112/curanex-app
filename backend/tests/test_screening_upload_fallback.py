import io
from unittest.mock import patch

from cryptography.fernet import Fernet
from PIL import Image

from api import vision
from api.clients.workers import WorkerError
from api.core.config import get_settings
from api.uploads_store import load_image, save_image


def test_guest_upload_is_ephemeral_and_tamper_resistant(monkeypatch):
    monkeypatch.setenv("RECORDS_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(get_settings(), "cloud_session_uploads", True)
    data = io.BytesIO()
    Image.new("RGB", (160, 160), "white").save(data, "PNG")
    ticket = save_image(data.getvalue())
    assert ticket.startswith("guest.")
    assert load_image(ticket).startswith(b"\xff\xd8")
    assert load_image(ticket, 42) is None
    assert load_image(ticket[:40] + "!" + ticket[41:]) is None
    with patch("cryptography.fernet.time.time", return_value=2**34):
        assert load_image(ticket) is None


def test_guest_teeth_screening_and_opt_in_description(client, monkeypatch):
    monkeypatch.setenv("RECORDS_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(get_settings(), "cloud_session_uploads", True)
    data = io.BytesIO()
    Image.new("RGB", (180, 180), "white").save(data, "JPEG")
    result = client.post("/upload", files={"file": ("sample.jpg", data.getvalue(), "image/jpeg")})
    assert result.status_code == 200
    body = {"session_id": "synthetic", "model_id": vision.route("teeth photo"), "image_id": result.json()["image_id"]}
    with patch("api.orchestrator.loop.workers.predict", side_effect=WorkerError("unavailable", 503)), patch("api.vision.identify") as reader:
        client.post("/chat", json=body)
        reader.assert_not_called()
        reader.return_value = {"kind": "teeth photo", "findings": ["The lighting is uneven."]}
        body["allow_vision_fallback"] = True
        blocks = client.post("/chat", json=body).json()["blocks"]
        assert "AI image description only" in blocks[0]["text"]
        assert all(block["type"] != "model_result" for block in blocks)
        reader.return_value = {"kind": "other", "findings": ["unexpected"]}
        assert "unexpected" not in client.post("/chat", json=body).text
