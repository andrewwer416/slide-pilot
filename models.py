"""Two independently configured OpenAI-compatible services."""

import base64
import hashlib
import io
import json
import math
import os
import re
import secrets
import socket
import ssl
import struct
from functools import lru_cache
from pathlib import Path

import certifi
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
    exact = os.getenv("EMBED_URL", "").strip()
    return {
        "model": required("EMBED_MODEL"),
        "style": style,
        "images": images == "1",
        "tag": os.getenv("INDEX_TAG", "v1"),
        "base_id": digest(
            ["exact", exact] if exact else required("EMBED_BASE").rstrip("/")
        ),
    }


class ModelError(RuntimeError):
    """Only locally generated, credential-free messages may cross the API boundary."""


def endpoint_field(role):
    if role == "EMBED" and os.getenv("EMBED_URL", "").strip():
        return "EMBED_URL"
    return role + "_BASE"


def endpoint(role, route):
    field = endpoint_field(role)
    base = required(field).strip()
    try:
        url = httpx.URL(base)
    except httpx.InvalidURL:
        raise ModelError(f"{role} invalid {field} URL.") from None
    if (
        url.scheme not in ("https", "http")
        or not url.host
        or url.userinfo
        or url.fragment
    ):
        raise ModelError(
            f"{role} set {field} to an HTTP(S) URL without credentials or fragments."
        )
    if field == "EMBED_URL":
        return url
    path = url.path.rstrip("/")
    if role == "EMBED" and path.endswith("/chat/completions"):
        raise ModelError(
            "EMBED_BASE ends in /chat/completions. Use the shared API base or set EMBED_URL to the exact vector endpoint."
        )
    if not path.endswith(route):
        path += route
    return url.copy_with(path=path)


MODEL_CA = Path("certs/model-ca.pem")


@lru_cache(maxsize=2)
def tls_context(role):
    # Keep the image's system trust as well as HTTPX's default certificate roots.
    ctx = ssl.create_default_context()
    ctx.load_verify_locations(cafile=certifi.where())
    try:
        if MODEL_CA.exists():
            ctx.load_verify_locations(cafile=str(MODEL_CA))
    except OSError:
        raise ModelError(
            f"{role} cannot load certs/model-ca.pem. Check PEM format and read permissions."
        ) from None
    return ctx


def connection_hint(exc):
    cause = exc
    while cause is not None:
        if isinstance(cause, ssl.SSLCertVerificationError):
            if cause.verify_code in {62, 64}:
                return "TLS hostname mismatch. Use a hostname covered by the gateway certificate."
            if cause.verify_code in {9, 10}:
                return "TLS certificate expired or not yet valid. Check the gateway and system clock."
            return "TLS certificate verification failed. Check certs/model-ca.pem and the server's certificate chain."
        if isinstance(cause, ssl.SSLError):
            return "TLS handshake failed. Check HTTPS, port and client certificate requirements."
        if isinstance(cause, socket.gaierror):
            return "DNS lookup failed. Check the gateway hostname and container DNS."
        if isinstance(cause, ConnectionRefusedError):
            return "Connection refused. Check host, port and service listener."
        cause = cause.__cause__ or cause.__context__
    if isinstance(exc, httpx.TimeoutException):
        return "Request timed out. Check routing, gateway latency and TIMEOUT."
    return f"Connection failed ({type(exc).__name__}). Check the gateway and network."


def origin(url):
    return url.scheme, url.host, url.port


def credentials(role, url):
    field = role + "_KEY"
    share = os.getenv("EMBED_USE_CHAT_KEY", "0")
    if role == "EMBED" and share != "0":
        if share != "1":
            raise ModelError("EMBED_USE_CHAT_KEY must be 0 or 1.")
        try:
            chat_url = endpoint("CHAT", "/chat/completions")
        except (ModelError, ValueError):
            raise ModelError("EMBED key sharing requires a valid CHAT_BASE.") from None
        if origin(url) != origin(chat_url):
            raise ModelError(
                "EMBED refused to send CHAT_KEY to another origin. Use EMBED_KEY with EMBED_USE_CHAT_KEY=0."
            )
        field = "CHAT_KEY"
    key = os.getenv(field, "").strip()
    if not key and field == "CHAT_KEY" and role == "EMBED":
        raise ModelError("EMBED key sharing requires CHAT_KEY.")
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if not key.isascii() or any(c.isspace() or not c.isprintable() for c in key):
        raise ModelError(
            f"{role} invalid {field}. Use the raw bearer token on one line."
        )
    return field, key


def route_label(role, route):
    return "exact EMBED_URL" if endpoint_field(role) == "EMBED_URL" else route


def auth_hint(role, field, key, response):
    # Only allowlisted challenge codes are safe to pass to the CLI and chat.
    if not key:
        return f"No Bearer token was sent. Set {field}."
    challenge = response.headers.get("www-authenticate", "")
    if re.search(r'\berror\s*=\s*"?invalid_token\b', challenge, re.I):
        return f"The gateway reports invalid_token. Check {field}, expiry and token audience."
    if re.search(r'\berror\s*=\s*"?insufficient_scope\b', challenge, re.I):
        return f"The gateway reports insufficient_scope. Check {field} access to the route and model."
    return (
        f"Bearer token sent. Check {field}, expiry and route access for {role}_MODEL."
    )


def post(role, route, **payload):
    url = endpoint(role, route)
    model = required(role + "_MODEL").strip()
    field, key = credentials(role, url)
    headers = {"Authorization": "Bearer " + key} if key else {}
    try:
        r = httpx.post(
            url,
            json={"model": model, **payload},
            headers=headers,
            verify=tls_context(role) if url.scheme == "https" else True,
            timeout=float(os.getenv("TIMEOUT", "120")),
            trust_env=False,
            follow_redirects=False,
        )
    except httpx.HTTPError as exc:
        raise ModelError(f"{role} {connection_hint(exc)}") from None
    if not r.is_success:
        source = endpoint_field(role)
        hint = {
            404: f"Check {source} including the API prefix (often /v1) and {role}_MODEL.",
            405: f"Check {source} and the POST route.",
            413: "Input exceeds the gateway payload limit.",
            429: "Gateway rate limit or quota reached.",
        }.get(r.status_code, "Check gateway and model service logs.")
        if r.status_code in {401, 403}:
            hint = auth_hint(role, field, key, r)
        if r.is_redirect:
            hint = f"Redirect refused. Use the final API URL for {source}."
        if r.status_code in {400, 422}:
            hint = f"Check {role}_MODEL and " + (
                "EMBED_STYLE."
                if role == "EMBED"
                else "image support and request limits."
            )
        raise ModelError(
            f"{role} POST {route_label(role, route)} returned HTTP {r.status_code}. {hint}"
        )
    try:
        data = r.json()
    except ValueError:
        raise ModelError(
            f"{role} response was not JSON. Check the API route and gateway authentication."
        ) from None
    if not isinstance(data, dict) or data.get("error"):
        raise ModelError(
            f"{role} unexpected API response. Check the model gateway logs."
        )
    return data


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
    if (
        not isinstance(rows, list)
        or len(rows) != 1
        or not isinstance(rows[0], dict)
        or "embedding" not in rows[0]
    ):
        raise ModelError(
            "EMBED expected one vector in data[0].embedding. Check the gateway response format."
        )
    v = rows[0]["embedding"]
    try:
        if isinstance(v, str):
            raw = base64.b64decode(v, validate=True)
            v = struct.unpack(f"<{len(raw) // 4}f", raw)
        if not isinstance(v, (list, tuple)):
            raise ValueError
        norm = math.hypot(*v)
    except (ValueError, TypeError, struct.error, OverflowError):
        raise ModelError(
            "EMBED expected a float vector or base64 float32 data."
        ) from None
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
    try:
        choice = result["choices"][0]
        answer = choice["message"].get("content")
    except (IndexError, KeyError, TypeError, AttributeError):
        raise ModelError(
            "CHAT expected an OpenAI chat completion. Check the API route and model."
        ) from None
    if choice.get("finish_reason") == "length":
        raise ModelError("CHAT Inkling ran out of output tokens. Raise MAX_TOKENS.")
    if not isinstance(answer, str) or not answer.strip():
        raise ModelError(
            "CHAT No final Inkling response. Check the chat template and reasoning budget."
        )
    return answer.strip(), result.get("usage", {})


def picture(url):
    return {"type": "image_url", "image_url": {"url": url}}


def words(text):
    return {"type": "text", "text": text}


def compare_gateway():
    """Show only comparisons, never private URLs, identifiers, tokens or hashes."""
    try:
        embed_url = endpoint("EMBED", "/embeddings")
        chat_url = endpoint("CHAT", "/chat/completions")
        _, embed_key = credentials("EMBED", embed_url)
        _, chat_key = credentials("CHAT", chat_url)
    except (ModelError, ValueError):
        return  # Independent checks below report the configuration error.
    if origin(embed_url) != origin(chat_url):
        gateway = "different origins"
    elif embed_url.path.endswith("/embeddings") and embed_url.path.removesuffix(
        "/embeddings"
    ) == chat_url.path.removesuffix("/chat/completions"):
        gateway = "same origin and API prefix"
    else:
        gateway = "same origin, different or custom paths"
    if embed_key and chat_key:
        tokens = "match" if secrets.compare_digest(embed_key, chat_key) else "differ"
    else:
        tokens = "one or both missing"
    print(f"Gateway comparison: {gateway}. Effective Bearer tokens: {tokens}.")


def check_endpoints():
    """Probe the same routes as indexing and vision chat without using any documents."""
    print(
        "Trust store: system + public roots"
        + (
            " + certs/model-ca.pem"
            if MODEL_CA.is_file()
            else " (no certs/model-ca.pem)"
        )
    )
    compare_gateway()
    ok = True
    for role, route in (("EMBED", "/embeddings"), ("CHAT", "/chat/completions")):
        try:
            url = endpoint(role, route)
            field, key = credentials(role, url)
            auth = "Bearer from " + field if key else "no key"
            label = route_label(role, route)
            if label == route:
                label = (
                    ".../v1" + route
                    if url.path.endswith("/v1" + route)
                    else "..." + route
                )
            print(f"{role} POST {label} ({auth})", flush=True)
            if role == "EMBED":
                v = embed("Slide Pilot connection test")
                print(f"EMBED OK ({len(v)} dimensions)")
            else:
                with Image.new("RGB", (256, 256), "blue") as im:
                    chat(
                        [
                            words("Reply with just the color of this image."),
                            picture(image_url(im, 256)),
                        ]
                    )
                print("CHAT OK (test image accepted)")
        except ModelError as exc:
            print(f"FAILED: {exc}")
            ok = False
        except (ValueError, TypeError, KeyError, struct.error) as exc:
            print(
                f"{role} FAILED. Check {role}_BASE, {role}_MODEL, payload settings and response format ({type(exc).__name__})."
            )
            ok = False
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if check_endpoints() else 1)
