"""Local image URLs for REES46 recommendation cards."""
import hashlib
import re
from pathlib import Path

IMAGE_DIR = Path(__file__).resolve().parent / "static" / "images"


def top_category(code):
    if not isinstance(code, str):
        return ""
    category = code.strip().lower().split(".", 1)[0]
    return category if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", category) else ""


def image_for(product_id, category):
    """Return a static URL. Keep the downloaded set fixed across deployments."""
    folder = top_category(category)
    photos = sorted((IMAGE_DIR / folder).glob("pexels-*.jpg")) if folder else []
    if not photos:
        return "/static/images/placeholder.svg"
    # SHA-256 stays stable across Python processes and server restarts.
    digest = hashlib.sha256(str(product_id).encode("utf-8")).digest()
    photo = photos[int.from_bytes(digest, "big") % len(photos)]
    return f"/static/images/{folder}/{photo.name}"
