"""Build a companion chat Function from an existing generated Slide Pilot Pipe."""

import argparse
import json
from pathlib import Path

from .__main__ import persist
from .service import profile as normalize_reader


def patch(code, profile, protocol):
    if profile not in ("inkling", "muse") or protocol not in (
        "llama",
        "openai",
        "vllm",
    ):
        raise ValueError("Unsupported model profile")
    # Hook only the high-effort, local PDF, automatic path. A comparison or
    # an explicit search retains the original reader and its own policies.
    early = """        if relation:
            try:
                direct = await asyncio.to_thread(
                    attachment_answer,"""
    ranked = """        candidates = candidates[:5]
        if guarded:"""
    if (
        code.count(early) != 1
        or code.count(ranked) != 1
        or "from match_reader.webui import" in code
        or "async def _answer(self, body, question, identity, request, timer)"
        not in code
    ):
        raise ValueError(
            "Choose an original supported Slide Pilot 4.3 or 4.4 chat Function."
        )
    gate = """        measured = False
        if (
            level == "high" and command not in ("keywords", "search")
            and reader.EVIDENCE_MODE == "Auto" and not reader.RENDER_URL.strip()
            and reader.HIGH_FULL_PAGE_FIRST and not comparison
            and (not pins or len(pins) == 1) and snapshot.get("sources")
        ):
            from match_reader.webui import eligible as _reader_eligible
            measured = _reader_eligible(question)
        if relation and not measured:
            try:
                direct = await asyncio.to_thread(
                    attachment_answer,"""
    late = """        candidates = candidates[:5]
        if measured:
            from open_webui.utils.chat import generate_chat_completion
            from match_reader.webui import respond as _measured_answer, shortlist as _scope
            from match_reader.locator import SelectionError as _NoSlide
            try:
                check_vision_model(request, model)
                scoped, method = _scope(
                    allowed, candidates, pinned=bool(pins), document_tools=reader.DOCUMENT_TOOLS
                )
                timer.stage = "Checking diagram subjects and lines"
                async def _observation(payload):
                    return await generate_chat_completion(request, payload, user)
                output, effort = await _measured_answer(
                    lambda r: selected_pdf(snapshot, r), scoped, question, model, _observation,
                    asyncio.get_running_loop().time() + reader.HIGH_TIMEOUT_SECONDS,
                    profile=PROFILE_VALUE, protocol=PROTOCOL_VALUE, pinned=bool(pins)
                )
            except (_NoSlide, SourceError, VisionFailure) as problem:
                return warning + str(problem)
            except (TimeoutError, asyncio.TimeoutError):
                return warning + "The diagram reader ran out of time. No links were returned."
            except Exception:
                return warning + "The diagram reader could not finish. Check the reader installation, vision model, PDF source and access settings."
            elapsed = asyncio.get_running_loop().time() - timer.start
            return (warning + output + f"\\n\\n<details>\\n<summary>High effort · {elapsed:.1f}s</summary>"
                    + "\\n\\n" + method + " · " + effort + "\\n\\n</details>")
        if guarded:"""
    late = late.replace("PROFILE_VALUE", repr(profile)).replace(
        "PROTOCOL_VALUE", repr(protocol)
    )
    code = code.replace(early, gate).replace(ranked, late)
    compile(code, "slide_pilot_match.py", "exec")
    return code


def build(src, out, reader, protocol):
    if out.suffix != ".json":
        raise ValueError("Choose a new .json file.")
    functions = json.loads(src.read_bytes())
    if (
        not isinstance(functions, list)
        or len(functions) != 1
        or functions[0].get("type") != "pipe"
        or not isinstance(functions[0].get("content"), str)
    ):
        raise ValueError("Choose one exported Slide Pilot chat Pipe.")
    f = functions[0]
    f.update(
        id=f["id"] + "_match",
        name=f["name"] + " · Match",
        is_active=False,
        is_global=False,
        content=patch(f["content"], reader, protocol),
    )
    persist(out, json.dumps([f], ensure_ascii=False))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--reader", choices=["inkling", "muse", "glimmer"], default="inkling"
    )
    parser.add_argument(
        "--protocol", choices=["llama", "openai", "vllm"], default="llama"
    )
    args = parser.parse_args()
    print(build(args.source, args.output, normalize_reader(args.reader), args.protocol))


if __name__ == "__main__":
    main()
