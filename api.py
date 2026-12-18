"""Single-scope OpenAI-compatible adapter. No per-user access control."""

import json
import secrets
import time
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel

from models import required
from slide_chat import reply


class Request(BaseModel):
    model: str
    messages: list[dict]
    stream: bool = False


def create_app(webui_url=None):
    key = required("PILOT_KEY")

    def auth(authorization: Annotated[str | None, Header()] = None):
        if not secrets.compare_digest(
            (authorization or "").encode(), ("Bearer " + key).encode()
        ):
            raise HTTPException(401, "Unauthorized")

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    protected = APIRouter(dependencies=[Depends(auth)])
    if webui_url:

        @app.get("/")
        def home():
            return RedirectResponse(webui_url)
    else:
        from web import register

        register(app, protected)
    model = "slide-pilot"

    @protected.get("/v1/models")
    def listing():
        return {
            "object": "list",
            "data": [
                {"id": model, "object": "model", "created": 0, "owned_by": "local"}
            ],
        }

    @protected.post("/v1/chat/completions")
    def answer(req: Request):
        if req.model != model:
            raise HTTPException(404, "Unknown model")
        user = next(
            (
                m.get("content")
                for m in reversed(req.messages)
                if m.get("role") == "user"
            ),
            None,
        )
        if isinstance(user, list):
            user = " ".join(
                p["text"]
                for p in user
                if isinstance(p, dict)
                and p.get("type") == "text"
                and isinstance(p.get("text"), str)
            )
        if not isinstance(user, str) or not user.strip() or len(user) > 4000:
            raise HTTPException(400, "Expected a text question up to 4000 characters")
        try:
            text = reply(user)
        except Exception as error:
            print("Pilot request failed:", type(error).__name__, flush=True)
            raise HTTPException(
                502, "Slide retrieval or inference failed. Check the CLI configuration."
            ) from None
        meta = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "model": model,
            "created": int(time.time()),
        }
        msg = {"role": "assistant", "content": text}
        if not req.stream:
            return {
                **meta,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            }

        def events():
            for delta, reason in ((msg, None), ({}, "stop")):
                yield (
                    "data: "
                    + json.dumps(
                        {
                            **meta,
                            "object": "chat.completion.chunk",
                            "choices": [
                                {"index": 0, "delta": delta, "finish_reason": reason}
                            ],
                        }
                    )
                    + "\n\n"
                )
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    app.include_router(protected)
    return app
