"""Two independently configured OpenAI-compatible services."""

import base64
import hashlib
import io
import json
import math
import os
import struct
from pathlib import Path

import httpx
from dotenv import load_dotenv
from PIL import Image

load_dotenv(Path.cwd() / ".env", interpolate=False)


def required(name):
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Set {name} in .env or the environment")
    return value


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def settings():
    style = os.getenv("EMBED_STYLE", "prefix")
    if style not in ("prefix", "server", "nim"):
        raise ValueError("EMBED_STYLE must be prefix, server, or nim")
    images = os.getenv("IMAGE_EMBED", "0")
    if images not in ("0", "1") or (images == "1" and style != "nim"):
        raise ValueError(
            "IMAGE_EMBED=1 requires EMBED_STYLE=nim and a compatible NIM server"
        )
    return {
        "model": required("EMBED_MODEL"),
        "style": style,
        "images": images == "1",
        "tag": os.getenv("INDEX_TAG", "v1"),
        "base_id": digest(required("EMBED_BASE").rstrip("/")),
    }


def post(role, route, **payload):
    url = required(role + "_BASE").rstrip("/") + route
    model = required(role + "_MODEL")
    headers = {}
    if key := os.getenv(role + "_KEY"):
        headers["Authorization"] = "Bearer " + key
    try:
        r = httpx.post(
            url,
            json={"model": model, **payload},
            headers=headers,
            timeout=float(os.getenv("TIMEOUT", "120")),
            trust_env=False,
        )
    except httpx.HTTPError as e:
        raise RuntimeError(
            f"{role} connection failed ({type(e).__name__}). Check host, port, TLS and timeout."
        ) from None
    if r.is_error:
        raise RuntimeError(
            f"{role} {route} returned HTTP {r.status_code}. Check the model alias, credentials, payload support and server logs."
        )
    return r.json()


def image_url(image, limit):
    im = image.convert("RGB")
    im.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def embed(text, role="passage", image=False):
    cfg = settings()
    kwargs = {}
    if image and not cfg["images"]:
        raise ValueError("Image embedding disabled")
    if cfg["style"] == "prefix":
        text = f"{role}: {text}"
    elif cfg["style"] == "nim":
        kwargs["input_type"] = role
        kwargs["modality"] = "image" if image else "text"
    result = post(
        "EMBED", "/embeddings", input=[text], encoding_format="float", **kwargs
    )
    rows = result.get("data", [])
    if len(rows) != 1 or "embedding" not in rows[0]:
        raise ValueError("Expected one vector from /embeddings")
    v = rows[0]["embedding"]
    if isinstance(v, str):
        raw = base64.b64decode(v, validate=True)
        v = struct.unpack(f"<{len(raw) // 4}f", raw)
    norm = math.hypot(*v)
    if not norm or not math.isfinite(norm):
        raise ValueError("Embedding is zero or nonfinite")
    return [x / norm for x in v]


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError(
            "Embedding dimensions changed. Check the configuration and reindex."
        )
    return sum(x * y for x, y in zip(a, b))


def chat(parts):
    result = post(
        "CHAT",
        "/chat/completions",
        messages=[{"role": "user", "content": parts}],
        temperature=0,
        stream=False,
        max_tokens=int(os.getenv("MAX_TOKENS", "1200")),
    )
    choice = result["choices"][0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError("Inkling ran out of output tokens. Raise MAX_TOKENS.")
    answer = choice["message"].get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError(
            "No final Inkling response. Check the chat template and reasoning budget."
        )
    return answer.strip(), result.get("usage", {})


def picture(url):
    return {"type": "image_url", "image_url": {"url": url}}


def words(text):
    return {"type": "text", "text": text}
