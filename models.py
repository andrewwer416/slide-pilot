"""Two independently configured OpenAI-compatible services."""

import hashlib
import json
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
from PIL import Image, ImageDraw

from slide_core import cosine as cosine
from slide_core import embedding_payload, embedding_vector, picture, vllm_path, words
from slide_core import image_url as image_url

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
    if style not in ("prefix", "server", "nim", "vllm", "vllm-v1"):
        raise ValueError("EMBED_STYLE must be prefix, server, nim, vllm or vllm-v1")
    images = os.getenv("IMAGE_EMBED", "0")
    if images not in ("0", "1") or (
        images == "1" and style not in ("nim", "vllm", "vllm-v1")
    ):
        raise ValueError(
            "IMAGE_EMBED=1 needs a multimodal server and EMBED_STYLE=vllm, vllm-v1 or nim"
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
    if route == "/v2/embed":
        path = vllm_path(path)
    elif not path.endswith(route):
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


def missing_endpoint_hint(response, source, role):
    # Only use the error body for classification. It can echo credentials and input.
    try:
        body = response.json()
    except ValueError:
        body = {}
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            message = str(error.get("message", "")).lower()
            code = str(error.get("code", "")).lower()
            if code == "model_not_found" or (
                "model" in message
                and any(
                    x in message
                    for x in ("does not exist", "not found", "unknown model")
                )
            ):
                return f"The server reports an unknown model. Check {role}_MODEL against its served model ID."
    return f"Check {source}, the gateway route and {role}_MODEL. A 404 alone cannot distinguish these."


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
            405: f"Check {source} and the POST route.",
            413: "Input exceeds the gateway payload limit.",
            429: "Gateway rate limit or quota reached.",
        }.get(r.status_code, "Check gateway and model service logs.")
        if r.status_code == 404:
            hint = missing_endpoint_hint(r, source, role)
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


def embedding_route():
    return "/v2/embed" if os.getenv("EMBED_STYLE") == "vllm" else "/embeddings"


def embed(text, role="passage", image=False):
    cfg = settings()
    if image and not cfg["images"]:
        raise ValueError("Image embedding disabled")
    payload = embedding_payload(cfg["style"], text, role, image)
    return embedding_vector(post("EMBED", embedding_route(), **payload), cfg["style"])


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


def compare_gateway():
    """Show only comparisons, never private URLs, identifiers, tokens or hashes."""
    try:
        embed_url = endpoint("EMBED", embedding_route())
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
    for role, route in (("EMBED", embedding_route()), ("CHAT", "/chat/completions")):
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


def check_model_id(cfg):
    # Query only the configured v1 provider, never another host or a guessed custom URL.
    if endpoint_field("EMBED") != "EMBED_BASE":
        print("Exact EMBED_URL overrides EMBED_BASE. Skipping model listing.")
        return
    url = endpoint("EMBED", "/models")
    if not url.path.endswith("/v1/models"):
        print(
            "Skipping model listing. Use the provider base ending in /v1 for /v1/models."
        )
        return
    _, key = credentials("EMBED", url)
    try:
        response = httpx.get(
            url,
            headers={"Authorization": "Bearer " + key} if key else {},
            verify=tls_context("EMBED") if url.scheme == "https" else True,
            timeout=10,
            trust_env=False,
            follow_redirects=False,
        )
        if not response.is_success:
            print(
                f"GET .../v1/models returned HTTP {response.status_code}. Testing embeddings directly."
            )
            return
        items = response.json()["data"]
        if not isinstance(items, list):
            raise ValueError
        found = any(
            isinstance(item, dict) and item.get("id") == cfg["model"].strip()
            for item in items
        )
        print(
            "MODEL ID listed."
            if found
            else "MODEL ID not listed. Check the exact served alias. Testing it anyway."
        )
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        print("Model listing unavailable. Testing embeddings directly.")


def check_embed():
    """No files or cache. Test passage, query and optional text-to-image ranking."""
    try:
        cfg = settings()
        route = embedding_route()
        url = endpoint("EMBED", route)
        field, key = credentials("EMBED", url)
        label = route_label("EMBED", route)
        if label == route:
            label = "..." + ("/v1" if url.path.endswith("/v1" + route) else "") + route
        auth = f"Bearer from {field}" if key else "no key"
        print(f"EMBED POST {label} ({cfg['style']}, {auth})", flush=True)
        check_model_id(cfg)
        text = embed("A red circle on a white background.")
        print(f"TEXT OK ({len(text)} dimensions)", flush=True)
        query = embed("red circle", "query")
        cosine(query, text)
        print(f"QUERY OK ({len(query)} dimensions)", flush=True)
        if not cfg["images"]:
            print(
                "Image test skipped. Set IMAGE_EMBED=1 with a compatible EMBED_STYLE to test slides."
            )
            return True
        vectors = []
        for shape, color in (("ellipse", "red"), ("rectangle", "blue")):
            with Image.new("RGB", (512, 384), "white") as im:
                draw = ImageDraw.Draw(im)
                getattr(draw, shape)((116, 52, 396, 332), fill=color)
                vectors.append(embed(image_url(im, 1280), image=True))
        red, blue = vectors
        if red == blue:
            raise ValueError(
                "Distinct images returned identical vectors. Check multimodal processing."
            )
        red_score, blue_score = cosine(query, red), cosine(query, blue)
        print(f"IMAGE OK (two distinct {len(red)}-dimensional vectors)")
        print(
            f"Red circle query vs red circle {red_score:.4f}, vs blue square {blue_score:.4f}"
        )
        if red_score <= blue_score:
            print(
                "VISUAL MATCH REVIEW. The red circle did not rank first. Check the model and template."
            )
            return False
        print("VISUAL MATCH OK")
        return True
    except (ModelError, ValueError) as exc:
        print(f"EMBED FAILED. {exc}")
        return False


if __name__ == "__main__":
    raise SystemExit(0 if check_endpoints() else 1)
