"""Session image store. Uploads are validated, re-encoded (which drops EXIF, including GPS) and kept by random id."""
import io
import base64
import hashlib
import hmac
import re
import uuid

from cryptography.fernet import Fernet, InvalidToken
from PIL import Image, UnidentifiedImageError

from api import cloud
from api.auth import store
from api.core.config import get_settings

ALLOWED = {"JPEG", "PNG", "WEBP"}
_ID = re.compile(r"^[0-9a-f]{32}$")


class UploadRejected(Exception):
    pass


def _guest_cipher() -> Fernet:
    """Use a separate key for short-lived cross-instance screening tickets."""
    key = store.env_value("RECORDS_KEY").encode()
    if not key:
        raise cloud.StorageUnavailable("Temporary screening uploads are unavailable")
    secret = hmac.digest(key, b"guest-image-v1", hashlib.sha256)
    return Fernet(base64.urlsafe_b64encode(secret))


def save_image(data: bytes, owner_id: int | None = None) -> str:
    s = get_settings()
    if len(data) > s.upload_max_bytes:
        raise UploadRejected(f"File is larger than {s.upload_max_bytes // (1024 * 1024)} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise UploadRejected("Not a supported image (JPEG, PNG or WebP)") from e
    if img.format not in ALLOWED:
        raise UploadRejected("Not a supported image (JPEG, PNG or WebP)")
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    image_id = uuid.uuid4().hex
    if s.cloud_session_uploads:
        clean_image = io.BytesIO()
        img.save(clean_image, format="JPEG", quality=95)
        if owner_id is None:
            # The client carries the encrypted image back to /chat. No anonymous files on disk.
            if clean_image.tell() > 2_500_000:
                raise UploadRejected("Please choose a smaller photo. For larger images, sign in and try again.")
            return "guest." + _guest_cipher().encrypt(clean_image.getvalue()).decode("ascii")
        if cloud.save_file(owner_id, f"{image_id}.jpg", clean_image.getvalue(), "image/jpeg") is None:
            raise cloud.StorageUnavailable("Screening upload storage is unavailable")
        return image_id
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    img.save(s.uploads_dir / f"{image_id}.jpg", format="JPEG", quality=95)  # fresh file: no EXIF
    return image_id


def load_image(image_id: str, owner_id: int | None = None) -> bytes | None:
    if image_id and image_id.startswith("guest.") and get_settings().cloud_session_uploads:
        if owner_id is not None or len(image_id) > 3_400_000:
            return None
        try:
            return _guest_cipher().decrypt(image_id[6:].encode("ascii"), ttl=600)
        except (InvalidToken, UnicodeEncodeError):
            return None
    if not _ID.fullmatch(image_id or ""):
        return None
    settings = get_settings()
    if settings.cloud_session_uploads:
        return None if owner_id is None else cloud.read_session_image(owner_id, image_id)
    path = settings.uploads_dir / f"{image_id}.jpg"
    return path.read_bytes() if path.exists() else None
