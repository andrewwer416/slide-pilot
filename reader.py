"""Small companion Pipe for an already installed Slide Pilot library."""

import asyncio
import re

from pydantic import BaseModel, Field

from pipe import Pipe as SlidePilot
from pipe import decode_snapshot


def extract_library(content):
    # Read a single data literal. Never import or execute the other Function.
    prefix = '\nSNAPSHOT = "'
    start = content.index(prefix) + len(prefix)
    end = content.index('"', start)
    if not content.startswith("\n", end + 1) or prefix in content[end:]:
        raise ValueError("Invalid slide library")
    data = decode_snapshot(content[start:end])
    if not isinstance(data.get("slides"), list) or not isinstance(
        data.get("images"), dict
    ):
        raise ValueError("Invalid slide library")
    return data


async def source_settings(request, identity, source_id):
    from open_webui.config import BYPASS_ADMIN_ACCESS_CONTROL
    from open_webui.models.functions import Functions
    from open_webui.models.users import Users
    from open_webui.utils.models import check_model_access

    entry = request.app.state.MODELS.get(source_id)
    if (
        not entry
        or entry.get("id") != source_id
        or not entry.get("pipe")
        or entry.get("owner_id")
    ):
        raise PermissionError
    user = await Users.get_user_by_id(identity["id"])
    if not user or user.role != identity["role"]:
        raise PermissionError
    if user.role != "admin" or not BYPASS_ADMIN_ACCESS_CONTROL:
        await check_model_access(user, entry)
    return await Functions.get_function_valves_by_id(source_id)


async def source_revision(source_id):
    """Check activation every turn without loading a large source string."""
    from open_webui.internal.db import get_async_db_context
    from open_webui.models.functions import Function
    from sqlalchemy import select

    # Older servers without version IDs skip caching to avoid stale grants/data.
    revision = getattr(Function, "version_id", None)
    query = select(Function.id, revision).where(
        Function.id == source_id, Function.is_active.is_(True), Function.type == "pipe"
    )
    async with get_async_db_context() as db:
        row = (await db.execute(query)).first()
    if row is None:
        raise PermissionError
    return row[1]


async def fetch_snapshot(source_id, revision):
    from open_webui.models.functions import Functions

    source = await Functions.get_function_by_id(source_id)
    if (
        not source
        or not source.is_active
        or source.type != "pipe"
        or getattr(source, "version_id", None) != revision
    ):
        raise PermissionError
    return await asyncio.to_thread(extract_library, source.content)


class Pipe(SlidePilot):
    class Valves(BaseModel):
        SOURCE_ID: str = Field(
            default="",
            description="ID of the active Slide Pilot Function that already contains your slides.",
        )
        ALLOWED_USERS: str = Field(
            default="",
            description="Approved account IDs or verified emails, comma-separated. Each account must also have access to the original Slide Pilot Function.",
        )
        SINGLE_IMAGE: bool = Field(
            default=True,
            description="Read one slide, up to 1200 pixels per image. Each zoom replaces the previous image. Turn off for slide comparisons.",
        )
        VISION_TIMEOUT_SECONDS: int = Field(
            default=60,
            ge=5,
            le=600,
            description="Maximum wait in seconds per vision request. A timeout ends the inspection.",
        )

    def __init__(self):
        self.valves = self.Valves()
        self._cached = None
        self._lock = asyncio.Lock()

    async def source_snapshot(self, source_id):
        async with self._lock:
            revision = await source_revision(source_id)
            key = (source_id, revision)
            if revision and self._cached and self._cached[0] == key:
                return self._cached[1]
            self._cached = None
            snapshot = await fetch_snapshot(source_id, revision)
            if revision:
                self._cached = (key, snapshot)
            return snapshot

    async def pipe(
        self,
        body: dict,
        __user__: dict = None,
        __request__=None,
        __task__=None,
        __event_emitter__=None,
    ):
        if not self.allowed(__user__):
            return "Access denied. Contact the Slide Pilot administrator."
        if __task__:
            return ""
        source_id = self.valves.SOURCE_ID.strip()
        if not re.fullmatch("[a-z][a-z0-9_]{0,62}", source_id) or source_id == body.get(
            "model"
        ):
            return "Set SOURCE_ID to the original Slide Pilot Function ID in the Reader Valves."
        # Request-scoped settings prevent cross-user state changes. Both
        # allowlists and the original model's grants still apply on cache hits.
        pilot = SlidePilot()
        try:
            settings = await source_settings(__request__, __user__, source_id)
            pilot.valves = pilot.Valves(
                **{k: v for k, v in settings.items() if v is not None}
            )
            if not pilot.allowed(__user__):
                raise PermissionError
            pilot.valves.SINGLE_IMAGE = self.valves.SINGLE_IMAGE
            pilot.valves.VISION_TIMEOUT_SECONDS = self.valves.VISION_TIMEOUT_SECONDS
            pilot._snapshot = await self.source_snapshot(source_id)
        except Exception:
            return "Cannot open the Slide Pilot library. Check SOURCE_ID, original Function activation, both access lists and Open WebUI compatibility."
        return await pilot.pipe(
            body, __user__, __request__, __task__, __event_emitter__
        )
