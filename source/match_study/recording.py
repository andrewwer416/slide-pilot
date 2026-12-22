"""Offline playback that verifies the entire visual reader request.

No configuration can fall through to a model endpoint during playback. The
transport accepts exactly one stored model response for each matching request.
This allows local regression work without reserving GPU memory.
"""

import hashlib
import io
import json

from match_reader.backend import Session


class Mismatch(ValueError):
    """The experiment requires a fresh live observation."""


class Transport:
    def __init__(self, events, inspect=None):
        self.inspect = inspect
        self.events = list(events)
        self.n = 0

    def open(self, request, timeout):
        digest = hashlib.sha256(request.data).hexdigest()
        if self.n >= len(self.events):
            raise Mismatch(f"Missing observation {self.n + 1} / {digest[:10]}")
        stored = self.events[self.n]
        if digest != stored["request"]:
            raise Mismatch(f"Changed observation {self.n + 1} / {digest[:10]}")
        if self.inspect is not None:
            self.inspect(stored, request.data)
        self.n += 1
        response = {
            "choices": [
                {
                    "message": {"content": stored["text"]},
                    "finish_reason": stored["finish"],
                }
            ],
            "usage": stored.get("usage"),
        }
        return io.BytesIO(json.dumps(response).encode())

    def finish(self, calls):
        if self.n != len(self.events) or len(calls) != self.n:
            raise Mismatch("Different number of observations")
        fields = ("request", "stage", "images", "finish", "text")
        for current, original in zip(calls, self.events):
            if any(current[k] != original[k] for k in fields):
                raise Mismatch("The current observation differs from the recording.")


def session(recording, protocol="llama", inspect=None):
    reader = Session(recording["reader"], model=recording["model"], protocol=protocol)
    reader.client = Transport(recording["events"], inspect)
    return reader


def play(page, question, recording, inspect=None):
    from match_reader.process import process

    reader = session(recording, inspect=inspect)
    result = process(page, question, reader)
    reader.client.finish(reader.calls)
    result["trial"] = "exact request playback"
    return result
