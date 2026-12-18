"""
title: Slide Pilot
description: Retrieve prepared slides, read visual evidence and cite deck names and slide numbers.
version: 1.2.0
"""

import asyncio
import base64
import io
import json
import zlib
from functools import lru_cache
from urllib.parse import urlsplit

from PIL import Image
from pydantic import BaseModel, Field

from slide_core import (
    diagram_report,
    embedding_payload,
    embedding_vector,
    inventory,
    parse_question,
    prepare_views,
    question_parts,
    rank_slides,
    validate_answer,
    vllm_path,
)

# The packager replaces this constant with compressed JSON data only.
SNAPSHOT = ""


@lru_cache(maxsize=1)
def library():
    return json.loads(zlib.decompress(base64.b64decode(SNAPSHOT, validate=True)))


def last_question(body):
    for msg in reversed(body.get("messages", [])):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        value = msg.get("content")
        if isinstance(value, list):
            value = " ".join(
                part["text"]
                for part in value
                if isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            )
        return value.strip() if isinstance(value, str) else ""
    return ""


def select_views(snapshot, question, deck, pins, query, count, mode="detail"):
    rows = [r for r in snapshot["slides"] if not deck or r["deck"] == deck]
    if pins:
        by_number = {row["slide"]: row for row in rows}
        chosen = [by_number[number] for number in pins]
    else:
        chosen = rank_slides(rows, question, query, snapshot["vectors"].__getitem__)[
            :count
        ]
    views = []
    for row in chosen:
        raw = base64.b64decode(snapshot["images"][row["image"]], validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            views.append(prepare_views(im, row, question, mode))
    return chosen, views


async def vllm_query(request, user, model_info, payload):
    # Open WebUI's standard helper appends /embeddings. vLLM v2 is a sibling
    # route on the same admin-managed provider. Never read a URL from a chat.
    from open_webui.routers import openai

    url, key, config = await openai.get_openai_connection(model_info["urlIdx"])
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("https", "http")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or config.get("azure")
        or config.get("provider") == "azure"
    ):
        raise ValueError("Expected an OpenAI-compatible vLLM connection")
    target = parsed._replace(path=vllm_path(parsed.path)).geturl()
    payload["model"] = openai.strip_provider_model_prefix(
        payload["model"], config.get("prefix_id")
    )
    headers, cookies = await openai.get_headers_and_cookies(
        request, url, key, config, user=user
    )
    session = await openai.get_session()
    async with session.post(
        target,
        json=payload,
        headers=headers,
        cookies=cookies,
        allow_redirects=False,
        ssl=openai.AIOHTTP_CLIENT_SESSION_SSL,
        timeout=openai.get_client_timeout(),
    ) as response:
        if response.status != 200:
            raise ValueError("vLLM embedding request failed")
        return await response.json()


async def query_embedding(request, user, model, question, style):
    from open_webui.routers.openai import embeddings
    from open_webui.utils.models import check_model_access

    # Never let a missing model fall back to Open WebUI's first provider.
    model_info = request.app.state.OPENAI_MODELS.get(model)
    if not model_info or model_info.get("owner_id"):
        raise ValueError("Unregistered embedding model")
    if user.role != "admin":
        await check_model_access(user, model_info)
    payload = {"model": model, **embedding_payload(style, question, "query")}
    if style == "vllm":
        response = await vllm_query(request, user, model_info, payload)
    else:
        response = await embeddings(request, payload, user)
    return embedding_vector(response, style)


async def read_slides(request, user, model, parts):
    from open_webui.utils.chat import generate_chat_completion

    info = request.app.state.MODELS.get(model)
    if not info or info.get("pipe") or info.get("arena") or info.get("owner_id"):
        raise ValueError("Select a server-hosted vision model")
    response = await generate_chat_completion(
        request,
        {
            "model": model,
            "messages": [{"role": "user", "content": parts}],
            "temperature": 0,
            "stream": False,
        },
        user,
    )
    choice = response["choices"][0]
    text = choice["message"]["content"]
    if (
        choice.get("finish_reason") == "length"
        or not isinstance(text, str)
        or not text.strip()
    ):
        raise ValueError("No complete vision response")
    return text.strip()


class Pipe:
    class Valves(BaseModel):
        ALLOWED_USERS: str = Field(
            default="",
            description="Comma-separated Open WebUI account IDs or trusted account emails. Empty denies everyone, including admins.",
        )
        VISION_MODEL: str = Field(
            default="",
            description="Exact model ID of an approved vision model already connected in Open WebUI.",
        )
        EMBED_MODEL: str = Field(
            default="",
            description="Hybrid packages only. Open WebUI ID of the same embedding model used for packaging. Blank uses keywords.",
        )
        TOP_SLIDES: int = Field(
            default=2, ge=1, le=2, description="Slides to read per search."
        )

    def __init__(self):
        self.valves = self.Valves()

    def allowed(self, identity):
        if (
            not isinstance(identity, dict)
            or identity.get("role") not in {"user", "admin"}
            or not identity.get("id")
        ):
            return False
        entries = {
            v.strip().casefold()
            for v in self.valves.ALLOWED_USERS.split(",")
            if v.strip()
        }
        return (
            str(identity["id"]).casefold() in entries
            or str(identity.get("email") or "").casefold() in entries
        )

    async def pipe(
        self, body: dict, __user__: dict = None, __request__=None, __task__=None
    ):
        # Check only the identity supplied by Open WebUI, before even opening the snapshot.
        if not self.allowed(__user__):
            return "Access denied. Contact the Slide Pilot administrator."
        if __task__:
            return ""
        question = last_question(body)
        if not question or len(question) > 4000:
            return "Ask a text question of up to 4,000 characters."
        if not SNAPSHOT:
            return "Import the packaged Slide Pilot Function with its slide library."
        snapshot = await asyncio.to_thread(library)
        rows = snapshot["slides"]
        command, sep, rest = question.partition(":")
        command = command.strip().casefold() if sep else ""
        if command in {"keywords", "zoom"}:
            question = rest.strip()
            if not question:
                return "Include a slide question after the prefix."
        hybrid = (
            bool(snapshot["style"] and self.valves.EMBED_MODEL.strip())
            and command != "keywords"
        )
        immediate, deck, pins = parse_question(question, rows, hybrid)
        if immediate:
            if hybrid and any("image_vector" in row for row in rows):
                immediate += "\n\nSlide image vectors included. Ask without slide numbers to test live search."
            return immediate
        report = question.casefold().startswith("show connections")
        if report or command == "zoom":
            if not pins or len(pins) != 1:
                return (
                    "Include a single slide number and the exact deck filename.\n\n"
                    + inventory(rows, hybrid)
                )
            if report:
                row = next(
                    r
                    for r in rows
                    if r["slide"] == pins[0] and (not deck or r["deck"] == deck)
                )
                return diagram_report(row, question)
        model = self.valves.VISION_MODEL.strip()
        if not model or model == body.get("model"):
            return "Set VISION_MODEL in the Function valves to an existing vision model ID."
        from open_webui.models.users import Users

        user = await Users.get_user_by_id(__user__["id"])
        if not user:
            return "Access denied."
        query, notice = (
            None,
            "Keyword search only.\n\n" if command == "keywords" and not pins else "",
        )
        if hybrid and not pins:
            try:
                query = await query_embedding(
                    __request__,
                    user,
                    self.valves.EMBED_MODEL.strip(),
                    question,
                    snapshot["style"],
                )
                if len(query) != snapshot["dimensions"]:
                    raise ValueError("Embedding dimensions changed")
                notice = (
                    "Hybrid search used text and slide image vectors.\n\n"
                    if any("image_vector" in row for row in rows)
                    else "Hybrid search used text vectors.\n\n"
                )
            except Exception:
                query = None
                notice = "Embedding search unavailable. Used keywords.\n\n"
        chosen, views = await asyncio.to_thread(
            select_views,
            snapshot,
            question,
            deck,
            pins,
            query,
            self.valves.TOP_SLIDES,
            "zoom" if command == "zoom" else "detail",
        )
        if not chosen:
            return (
                notice
                + "No matching labels. Ask about a specific slide by number.\n\n"
                + inventory(rows, False)
            )
        try:
            answer = await read_slides(
                __request__, user, model, question_parts(question, views, chosen)
            )
        except Exception:
            return (
                notice
                + "Slide reading failed. Check VISION_MODEL, your model access and image support in Open WebUI."
            )
        status, text = validate_answer(answer, views)
        sources = [
            f"[S{i}] {r['deck']} · slide {r['slide']} · revision {r['revision'][:10]}"
            for i, r in enumerate(chosen, 1)
        ]
        if status != "answered":
            hint = "Slides inspected"
            if command != "zoom":
                hint += (
                    ". To inspect both halves of one slide, try `Zoom: In "
                    + chosen[0]["deck"]
                    + " slide "
                    + str(chosen[0]["slide"])
                    + ", ...`"
                )
            return notice + "\n\n".join([text, hint, *sources])
        return notice + "\n\n".join([text, *sources])
