"""Per-question adapter for the authenticated Open WebUI vision gateway."""

import asyncio
import json
import re

from .backend import observation


class ReaderError(Exception):
    """A short, display-safe problem. Never include server or slide text."""


class _FormatRejected(ReaderError):
    pass


class _Truncated(ReaderError):
    """Discard the answer, including well-formed JSON, on a length finish."""

    def __init__(self, usage):
        usage = usage if isinstance(usage, dict) else {}
        details = usage.get("completion_tokens_details")
        details = details if isinstance(details, dict) else {}
        counts = []
        for field, source in (
            ("completion_tokens", usage),
            ("reasoning_tokens", details),
        ):
            count = source.get(field)
            if type(count) is int and 0 <= count <= 10**9:
                counts.append(f"{field}={count}")
        super().__init__(", ".join(counts))


# The small per-observation numbers describe the structured answer alone.
# Reasoning models count their preceding reasoning against the same budget.
_INITIAL = 2048
_EXPANDED = 8192


def _effort(profile):
    return "low" if profile == "muse" else "minimal"


def _limits(max_tokens):
    ceiling = min(max_tokens or _EXPANDED, _EXPANDED)
    return min(_INITIAL, ceiling), ceiling


def policy(profile, protocol, max_tokens):
    """Report the same ceilings used for the live probe and diagram reads."""
    first, ceiling = _limits(max_tokens)
    if protocol == "llama":
        return (
            f"Diagram requests · llama.cpp grammar limits · up to {ceiling} "
            "completion tokens including one larger retry when possible"
        )
    effort = ""
    if protocol in ("vllm", "auto"):
        effort = f" · vLLM reasoning_effort={_effort(profile)}"
    retry = (
        f" · one retry up to {ceiling} on truncation"
        if first < ceiling
        else " · no room for a larger retry"
    )
    return f"Diagram requests · {first} completion tokens{retry}{effort}"


def _request(base, profile, protocol, grammar, stage):
    # Open WebUI adapters may change nested message dictionaries in place.
    # Each attempt gets fresh containers, sharing only immutable image strings.
    import copy

    payload = copy.deepcopy(base)
    if protocol == "llama":
        payload["chat_template_kwargs"] = {
            "reasoning_effort": 0.0 if profile == "inkling" else "low"
        }
        first, *more = grammar.splitlines()
        if profile == "inkling":
            first = "<|message_model|> <|content_text|> " + first + " <|end_message|>"
        else:
            first = '" to=user" <|message|> ' + first
        payload["grammar"] = "root ::= " + "\n".join([first] + more)
    elif protocol == "vllm":
        payload["structured_outputs"] = {"grammar": "root ::= " + grammar}
    elif protocol == "openai":
        payload["response_format"] = {"type": "json_object"}
        # The direction grammar is the one non-object observation.
        if stage == "direction":
            payload["messages"][-1]["content"][-1]["text"] += (
                '\nReturn JSON only, {"group":"A"}, {"group":"B"} or {"group":"?"}.'
            )
    else:
        raise ReaderError("Select a supported MATCH_PROTOCOL.")
    return payload


def _provider_error(status, detail, failure):
    # Inspect only for known error categories. Never forward the response body,
    # credentials, URL, prompt, request object, or user-supplied text.
    if isinstance(status, str) and status.isdecimal() and len(status) == 3:
        status = int(status)
    if status in (400, 422):
        text = str(detail)[:4096].casefold()
        if re.search(
            r"content[_ ]filter|moderation|content policy|safety policy|context[_ ]length|context window|too many tokens|image (?:size|limit)|maximum context",
            text,
        ):
            raise ReaderError(str(failure(status, detail)))
        if re.search(r"\breasoning_effort\b", text):
            raise ReaderError(
                f"HTTP {status}. The server rejected the diagram reasoning setting. "
                "Use Check reader to verify the model profile and MATCH_PROTOCOL."
            )
        if re.search(
            r"\b(structured_outputs?|response_format|grammar|gbnf|xgrammar|chat_template_kwargs)\b",
            text,
        ):
            raise _FormatRejected(
                f"HTTP {status}. The server rejected the structured response format."
            )
    raise ReaderError(str(failure(status, detail)))


def _content(data, failure):
    status = getattr(data, "status_code", None)
    if isinstance(status, int) and status >= 400:
        _provider_error(status, getattr(data, "body", b""), failure)
    if not isinstance(data, dict):
        # Some WebUI integrations return a JSONResponse instead of a dict.
        raw = getattr(data, "body", None)
        if isinstance(raw, (bytes, str)) and len(raw) <= 2_000_000:
            try:
                data = json.loads(raw)
            except (ValueError, RecursionError):
                pass
    if not isinstance(data, dict):
        raise ReaderError(
            "Expected a non-streaming chat completion. Check the vision connection in Open WebUI."
        )
    if data.get("error") or ("detail" in data and not data.get("choices")):
        error = data.get("error") or data.get("detail")
        status = data.get("status_code") or data.get("status") or data.get("code")
        if isinstance(error, dict):
            status = status or error.get("status_code") or error.get("code")
        _provider_error(status, error, failure)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ReaderError(
            "The server returned no completion choices. Check the vision model and chat endpoint."
        )
    choice = choices[0]
    finish = choice.get("finish_reason", "stop")
    message = choice.get("message")
    if (
        finish == "content_filter"
        or isinstance(message, dict)
        and message.get("refusal")
    ):
        raise ReaderError("The provider declined this vision request.")
    if finish == "length":
        raise _Truncated(data.get("usage"))
    if finish != "stop" or not isinstance(message, dict) or message.get("tool_calls"):
        raise ReaderError("Expected one finished text response from the vision model.")
    text = message.get("content")
    if isinstance(text, list):
        text = "\n".join(
            part["text"]
            for part in text
            if isinstance(part, dict)
            and part.get("type") in ("text", "output_text")
            and isinstance(part.get("text"), str)
        )
    if not isinstance(text, str) or not text.strip():
        raise ReaderError(
            "The model returned no answer text. Check the server's reasoning parser and token limit."
        )
    if len(text) > 65536:
        raise ReaderError("The model reply exceeded the diagram reader's limit.")
    return text.strip()


def _validate(text, stage):
    """Accept complete observations only. No guessing from prose or reasoning."""
    if stage == "direction" and text in ("A", "B", "?"):
        return text
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        obj = None
    if isinstance(obj, dict):
        if stage == "direction" and obj.get("group") in ("A", "B", "?"):
            return obj["group"]
        if stage == "probe" and obj.get("color") in ("red", "blue"):
            return text
        if stage == "select" and type(obj.get("view")) is int:
            return text
        if stage in ("inventory", "subjects_inventory"):
            groups = (
                ("items", "destinations") if stage == "inventory" else ("subjects",)
            )
            if all(
                isinstance(obj.get(key), list)
                and len(obj[key]) <= 40
                and all(isinstance(s, str) and len(s) <= 80 for s in obj[key])
                for key in groups
            ) and (
                stage == "inventory"
                or obj.get("kind") in ("diagram", "chart", "table", "other")
            ):
                return text
        if stage in ("transcribe", "photographs", "subjects"):
            if (
                obj
                and len(obj) <= 32
                and all(
                    key.isdecimal() and isinstance(value, str) and 0 < len(value) <= 80
                    for key, value in obj.items()
                )
            ):
                return text
        fields = {
            "describe": ("listEach", "assignTo", "A", "B", "listGroup"),
            "role_examples": ("type", "example", "target", "oneTarget"),
        }
        if stage in fields and all(
            isinstance(obj.get(key), str) for key in fields[stage]
        ):
            return text
    raise ReaderError(
        "The model did not return the required structured answer. Check MATCH_PROTOCOL and the vision server's structured output support."
    )


class Gateway:
    def __init__(self, model, profile, protocol, generate, failure, *, max_tokens=0):
        self.model, self.profile = model, profile
        self.automatic = protocol == "auto"
        self.protocol = "vllm" if self.automatic else protocol
        self.generate = generate
        self.failure = failure
        self.calls = 0
        self.stage = "setup"
        self.first, self.ceiling = _limits(max_tokens)
        self.expanded = False

    def _configure(self, payload):
        # llama.cpp applies the grammar at the start of the response. Keep
        # its tested requests unchanged unless capped or recovering a cutoff.
        limit = self.ceiling if self.expanded else self.first
        if self.protocol == "llama" and not self.expanded:
            limit = min(payload.get("max_tokens", self.first), self.ceiling)
        if self.protocol == "vllm":
            # Use the canonical field. WebUI can otherwise inject a saved
            # max_completion_tokens default that replaces our max_tokens.
            payload.pop("max_tokens", None)
            payload["max_completion_tokens"] = limit
            payload["reasoning_effort"] = _effort(self.profile)
        else:
            payload["max_tokens"] = limit
        return limit

    async def _complete(self, payload):
        self.calls += 1
        try:
            data = await self.generate(payload)
        except (TimeoutError, asyncio.TimeoutError):
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
            _provider_error(status, getattr(exc, "detail", exc), self.failure)
        return _content(data, self.failure)

    async def observe(self, base, grammar, stage):
        if base.get("model") != self.model or base.get("stream") is not False:
            raise ReaderError(
                "The reader requested an unexpected model or streaming response."
            )
        self.stage = stage
        while True:
            payload = _request(base, self.profile, self.protocol, grammar, stage)
            limit = self._configure(payload)
            try:
                text = await self._complete(payload)
            except _Truncated as exc:
                # One increase for this question. Repeat just this observation,
                # then retain the larger allowance for subsequent observations.
                if not self.expanded and limit < self.ceiling:
                    self.expanded = True
                    continue
                counts = f", {exc}" if str(exc) else ""
                hint = (
                    "Set VISION_MAX_TOKENS to 0 for automatic diagram limits."
                    if self.ceiling < _EXPANDED
                    else "An administrator can send Check vision settings to review model limits and reasoning overrides."
                )
                raise ReaderError(
                    f"The vision model reached its token limit (requested {limit}{counts}). "
                    f"The incomplete answer was discarded. {hint}"
                ) from None
            except _FormatRejected as exc:
                # One format retry across this entire question, to the same
                # registered model. Never retry access or input size errors.
                if self.automatic and self.protocol == "vllm":
                    self.protocol = "openai"
                    continue
                hint = (
                    "Set MATCH_PROTOCOL to vllm for a vLLM server."
                    if self.protocol == "llama"
                    else "Verify MATCH_PROTOCOL with Check reader live."
                )
                raise ReaderError(f"{exc} {hint}") from None
            return _validate(text, stage)

    async def probe(self):
        """Exercise the exact visual transport with no history or slide data."""
        from PIL import Image

        example = Image.new("RGB", (256, 256), (0, 0, 255))
        prompt = 'Is the solid image red or blue? Reply only with JSON containing a single "color" field, lowercase.'
        grammar = r'''"{\"color\":\"" ("red" | "blue") "\"}"'''
        answer = await self.observe(
            observation([example], self.model, prompt, 256), grammar, "probe"
        )
        if json.loads(answer)["color"] != "blue":
            raise ReaderError(
                "The server returned valid JSON but identified the test color incorrectly. Check image support."
            )
