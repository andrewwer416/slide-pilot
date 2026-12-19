"""
title: Slide Pilot
description: Retrieve prepared slides, read visual evidence and cite deck names and slide numbers.
version: 1.5.0
"""

import asyncio
import base64
import io
import json
import re
import zlib
from functools import lru_cache
from urllib.parse import urlsplit

from PIL import Image
from pydantic import BaseModel, Field

from slide_core import (
    detail_targets,
    diagram_report,
    embedding_payload,
    embedding_vector,
    image_url,
    inventory,
    parse_question,
    picture,
    prepare_views,
    question_parts,
    rank_slides,
    validate_answer,
    vllm_path,
    words,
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


def slide_views(snapshot, row, question, mode):
    raw = base64.b64decode(snapshot["images"][row["image"]], validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        return prepare_views(im, row, question, mode)


def select_views(snapshot, question, deck, pins, query, count, mode="detail"):
    rows = [r for r in snapshot["slides"] if not deck or r["deck"] == deck]
    if pins:
        by_number = {row["slide"]: row for row in rows}
        chosen = [by_number[number] for number in pins]
    else:
        chosen = rank_slides(rows, question, query, snapshot["vectors"].__getitem__)[
            :count
        ]
    return chosen, [slide_views(snapshot, row, question, mode) for row in chosen]


def review_views(snapshot, question, chosen, views, targets):
    """Keep citation order and cap a second request at four images."""
    result = []
    for i, row in enumerate(chosen, 1):
        if i in targets:
            zoomed = slide_views(snapshot, row, question, "zoom")
            # For two targets, both overlapping halves cover each entire slide.
            result.append(zoomed[1:] if len(targets) == 2 else zoomed)
        else:
            result.append(views[i - 1][:1])
    return result


MAX_ZOOMS = 2
ZOOM_HELP = (
    "Use zoom_slide when a closer look could resolve a detail before you answer. "
    "Choose the relevant region yourself, leaving a little surrounding context. "
    "view is a shown slide (S1, S2) or an earlier zoom (Z1). "
    "box is [left, top, right, bottom] in percentages of that view, "
    "from 0 at the top left to 100 at the bottom right. "
    "You may inspect another region after seeing the result. "
    "Answer directly when the evidence is clear."
)


def zoom_tool(views):
    return {
        "type": "function",
        "function": {
            "name": "zoom_slide",
            "description": "Enlarge a rectangle from a displayed slide or crop using the original render.",
            "parameters": {
                "type": "object",
                "properties": {
                    "view": {"type": "string", "enum": list(views)},
                    "box": {
                        "type": "array",
                        "description": "Percentages [left, top, right, bottom] relative to view.",
                        "items": {"type": "number", "minimum": 0, "maximum": 100},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
                "required": ["view", "box"],
                "additionalProperties": False,
            },
        },
    }


class InvalidZoom(ValueError):
    pass


def parse_action(raw):
    if isinstance(raw, str) and len(raw) <= 1024:
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise InvalidZoom() from exc
    if not isinstance(raw, dict):
        raise InvalidZoom()
    return raw


def zoom_requests(message, remaining):
    """Accept only explicit native tool calls or an entire JSON zoom action."""
    calls = message.get("tool_calls")
    result = []
    if calls:
        if not isinstance(calls, list) or len(calls) > remaining:
            raise InvalidZoom()
        for call in calls:
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise InvalidZoom()
            ident = call.get("id")
            if not isinstance(ident, str) or not re.fullmatch(r"[\w.:-]{1,128}", ident):
                raise InvalidZoom()
            fn = call.get("function")
            if not isinstance(fn, dict) or fn.get("name") != "zoom_slide":
                raise InvalidZoom()
            result.append((ident, parse_action(fn.get("arguments"))))
    else:
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty vision response")
        action = text.strip()
        if action.startswith("```json") and action.endswith("```"):
            action = action[7:-3].strip()
        if not action.startswith("{") or '"tool"' not in action:
            return []
        args = parse_action(action)
        if not remaining or args.pop("tool", None) != "zoom_slide":
            raise InvalidZoom()
        result.append((None, args))
    for _, args in result:
        box = args.get("box")
        if (
            set(args) != {"view", "box"}
            or not isinstance(args["view"], str)
            or not isinstance(box, list)
            or len(box) != 4
            or not all(type(n) in (float, int) and 0 <= n <= 100 for n in box)
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            raise InvalidZoom()
    return result


def zoom_slide(snapshot, chosen, source, parent, box):
    """Map a relative crop to original pixels, even when zooming inside a zoom."""
    row = chosen[source - 1]
    raw = base64.b64decode(snapshot["images"][row["image"]], validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        x, y, r, b = parent or (0, 0, *im.size)
        rect = tuple(
            offset + round(span * pct / 100)
            for offset, span, pct in zip(
                (x, y, x, y), (r - x, b - y, r - x, b - y), box
            )
        )
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        if min(w, h) < 8 or rect == (x, y, r, b):
            raise InvalidZoom()
        crop = im.crop(rect).convert("RGB")
        scale = min(4, 1600 / max(w, h))
        if scale > 1:
            crop = crop.resize(
                (round(w * scale), round(h * scale)), Image.Resampling.LANCZOS
            )
        bounds = [round(100 * v / n, 2) for v, n in zip(rect, im.size * 2)]
        return rect, bounds, image_url(crop, 1600)


def vision_messages(question, views, chosen, rounds, native, remaining):
    """Send images in user content so providers need only text for tool results."""
    parts = question_parts(question, views, chosen)
    messages = [{"role": "user", "content": parts}]
    for batch in rounds:
        if native:
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": item["id"],
                            "function": {
                                "name": "zoom_slide",
                                "arguments": json.dumps(item["args"]),
                            },
                        }
                        for item in batch
                    ],
                }
            )
            for item in batch:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item["id"],
                        "content": item["label"] + ". Image follows.",
                    }
                )
            parts = []
            messages.append({"role": "user", "content": parts})
        for item in batch:
            parts.extend([words(item["label"]), picture(item["url"])])
    if native and rounds:
        parts.append(words("Question: " + question))
    if remaining:
        instruction = ZOOM_HELP + f" Remaining zoom requests {remaining}."
        if not native:
            instruction += (
                " To request a crop, return only a JSON object like "
                '{"tool":"zoom_slide","view":"S1","box":[10,20,60,70]}.'
            )
        parts.append(words(instruction))
    else:
        parts.append(
            words(
                "This is the final inspection. Answer now with slide citations. "
                "If a detail remains uncertain, identify it without guessing."
            )
        )
    return messages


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


class ToolProtocolError(ValueError):
    pass


async def read_slides(request, user, model, messages, tool=None):
    from open_webui.utils.chat import generate_chat_completion

    info = request.app.state.MODELS.get(model)
    if not info or info.get("pipe") or info.get("arena") or info.get("owner_id"):
        raise ValueError("Select a server-hosted vision model")
    payload = {"model": model, "messages": messages, "temperature": 0, "stream": False}
    if tool:
        payload.update(tools=[tool], tool_choice="auto")
    try:
        response = await generate_chat_completion(request, payload, user)
    except Exception as exc:
        if getattr(exc, "status_code", None) in (400, 422):
            raise ToolProtocolError() from exc
        raise
    if getattr(response, "status_code", None) in (400, 422):
        raise ToolProtocolError()
    choice = response["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Incomplete vision response")
    return choice["message"]


def crop_batch(snapshot, chosen, available, requests, used_ids):
    """Scope each tool to this turn's images. Never accept a path, URL or deck ID."""
    batch = []
    displayed = set(available)
    for ident, args in requests:
        if args["view"] not in displayed or (ident and ident in used_ids):
            raise InvalidZoom()
        source, parent = available[args["view"]]
        rect, bounds, url = zoom_slide(snapshot, chosen, source, parent, args["box"])
        if (source, rect) in available.values():
            raise InvalidZoom()
        name = f"Z{len(available) - len(chosen) + 1}"
        available[name] = (source, rect)
        if ident:
            used_ids.add(ident)
        label = f"{name} from [S{source}] at {bounds}% of full slide (left, top, right, bottom)"
        left, top, right, bottom = bounds
        area = f"x {left:g}–{right:g}% · y {top:g}–{bottom:g}%"
        batch.append(
            dict(id=ident, args=args, label=label, url=url, source=source, area=area)
        )
    return batch


async def inspect_slides(
    request, user, model, snapshot, chosen, views, question, auto, native, progress
):
    available = {f"S{i}": (i, None) for i in range(1, len(chosen) + 1)}
    rounds, used_ids = [], set()
    notice = ""
    numbers = ", ".join(str(row["slide"]) for row in chosen)
    await progress(f"Reading {'slide' if len(chosen) == 1 else 'slides'} {numbers}")
    # A rejected tool schema also consumes a request. No retry can repeat search.
    for attempt in range(MAX_ZOOMS + 1):
        remaining = (
            min(MAX_ZOOMS - sum(map(len, rounds)), MAX_ZOOMS - attempt) if auto else 0
        )
        messages = vision_messages(question, views, chosen, rounds, native, remaining)
        tool = zoom_tool(available) if native and remaining else None
        try:
            message = await read_slides(request, user, model, messages, tool)
        except ToolProtocolError:
            if native and (tool or rounds) and attempt < MAX_ZOOMS:
                native = False
                await progress("Retrying with JSON zoom requests")
                notice += "Retried without the native tool format.\n\n"
                continue
            raise
        except Exception:
            if rounds or (not auto and attempt):
                return (
                    "UNSUPPORTED. Slide reading failed while checking the enlarged image.",
                    notice,
                )
            raise
        requests = zoom_requests(message, remaining)
        if requests:
            if not requests[0][0] or not native:
                native = False
            batch = await asyncio.to_thread(
                crop_batch, snapshot, chosen, available, requests, used_ids
            )
            mode = "native tool" if native else "JSON"
            for n, item in enumerate(batch, start=1 + sum(map(len, rounds))):
                source = item["source"]
                number = chosen[source - 1]["slide"]
                await progress(
                    f"Zoom {n} of {MAX_ZOOMS} · slide {number} · {item['area']}"
                )
                notice += f"Zoomed ({mode}) · [S{source}] · {item['area']}\n\n"
            rounds.append(batch)
            continue
        answer = message["content"].strip()
        if (
            remaining
            and not rounds
            and (targets := detail_targets(answer, len(chosen)))
        ):
            # Compatibility for models which describe unreadability without
            # requesting a rectangle. Use one final overlapping view pass.
            await progress("Checking overlapping views for finer detail")
            views = await asyncio.to_thread(
                review_views, snapshot, question, chosen, views, targets
            )
            auto = False
            notice += (
                "Checked overlapping views of "
                + ", ".join(f"[S{i}]" for i in sorted(targets))
                + ".\n\n"
            )
            continue
        return answer, notice
    raise InvalidZoom()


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
        AUTO_ZOOM: bool = Field(
            default=True,
            description="Let the vision model inspect up to two regions. At most three vision requests per question.",
        )
        NATIVE_TOOLS: bool = Field(
            default=True,
            description="Offer zoom_slide using native function calls. Disable to use JSON zoom requests with gateways lacking tool support.",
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
        self,
        body: dict,
        __user__: dict = None,
        __request__=None,
        __task__=None,
        __event_emitter__=None,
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
        started = False

        async def progress(description, done=False):
            nonlocal started
            if __event_emitter__ is None:
                return
            event = {
                "type": "status",
                "data": {"description": description, "done": done},
            }
            try:
                await asyncio.wait_for(__event_emitter__(event), timeout=1.0)
                started = True
            except Exception:
                # An absent or disconnected browser must not interrupt inference.
                pass

        try:
            return await self._answer(body, question, __user__, __request__, progress)
        finally:
            if started:
                await progress("Slide review finished", done=True)

    async def _answer(self, body, question, __user__, __request__, progress):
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
        if pins:
            await progress("Opening the requested slides")
        else:
            await progress(
                "Searching slides with embeddings and keywords"
                if hybrid
                else "Searching slide text"
            )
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
                await progress("Embedding search unavailable. Searching slide text")
        auto = self.valves.AUTO_ZOOM and command != "zoom"
        chosen, views = await asyncio.to_thread(
            select_views,
            snapshot,
            question,
            deck,
            pins,
            query,
            self.valves.TOP_SLIDES,
            "overview" if auto else "zoom" if command == "zoom" else "detail",
        )
        if not chosen:
            return (
                notice
                + "No matching labels. Ask about a specific slide by number.\n\n"
                + inventory(rows, False)
            )
        inspection = ""
        try:
            answer, inspection = await inspect_slides(
                __request__,
                user,
                model,
                snapshot,
                chosen,
                views,
                question,
                auto,
                self.valves.NATIVE_TOOLS,
                progress,
            )
        except InvalidZoom:
            answer = "UNSUPPORTED. The model requested an invalid, repeated or unavailable zoom."
        except Exception:
            return (
                notice
                + "Slide reading failed. Check VISION_MODEL, model access and image support. If your provider rejects tools, disable NATIVE_TOOLS."
            )
        status, text = validate_answer(answer, views)
        sources = [
            f"[S{i}] {r['deck']} · slide {r['slide']} · revision {r['revision'][:10]}"
            for i, r in enumerate(chosen, 1)
        ]
        if inspection:
            sources.append(
                "<details>\n<summary>Slide inspection details</summary>\n\n"
                + inspection
                + "</details>"
            )
        unclear = detail_targets(answer, len(chosen))
        if status != "answered" or unclear:
            if status == "invalid_citations" and unclear:
                text = "I couldn't verify the visual detail from these slides."
            return notice + "\n\n".join([text, "Slides inspected", *sources])
        return notice + "\n\n".join([text, *sources])
