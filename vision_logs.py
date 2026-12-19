"""Filter timestamped Docker logs on stdin. Output only timestamps, categories and counts."""

import re
import sys
from collections import Counter
from datetime import datetime, timezone

TIME = re.compile(rb"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?(Z|[+-]\d\d:\d\d)\s")
STATUS = re.compile(
    rb"""(?:http(?:/\d(?:\.\d)?)?|status(?:_code)?|error code)\b[\s"':=]+(400|413|422)\b""",
    re.I,
)
HINTS = {
    "request size": rb"client intended to send too large body|(?:request(?: entity| body)?|payload|content) too large|body size limit",
    "image count": rb"too many images|images per (?:prompt|request)|at most \d+ images|image count limit",
    "image dimensions": rb"too many pixels|image (?:is )?too large|maximum image (?:width|height|size)|image dimensions exceed|max[_ ]pixels",
    "context length": rb"context[_ ]length[_ ]exceeded|maximum context length|too many (?:input )?tokens|longer than the maximum model length|exceeds? (?:the )?(?:maximum )?context",
    "input validation": rb"validation error|unprocessable entity|invalid (?:input|image|request)|chat template",
    "log access failed": rb"no such container|permission denied|cannot connect to the docker daemon|does not support reading",
}
PATTERNS = [(name, re.compile(expr, re.I)) for name, expr in HINTS.items()]


def utc_stamp(line):
    match = TIME.match(line)
    if match:
        try:
            zone = match[2].decode("ascii").replace("Z", "+0000").replace(":", "")
            stamp = datetime.strptime(
                match[1].decode("ascii") + zone, "%Y-%m-%dT%H:%M:%S%z"
            )
            return stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (ValueError, OverflowError):
            pass
    return "time unavailable"


def summarize(stream):
    totals = Counter()
    # Bound memory even if a logger wrote an entire image into one record.
    for line in iter(lambda: stream.readline(65536), b""):
        labels = {"HTTP " + code.decode("ascii") for code in STATUS.findall(line)}
        labels.update(name for name, pattern in PATTERNS if pattern.search(line))
        if labels:
            stamp = utc_stamp(line)
            for label in labels:
                totals[(stamp, label)] += 1
        while line and not line.endswith(b"\n"):
            line = stream.readline(65536)
    return totals


if __name__ == "__main__":
    counts = summarize(sys.stdin.buffer)
    for (stamp, category), count in sorted(counts.items()):
        print(stamp, category, count, sep=" · ")
    if not counts:
        print(
            "No matching log entries. Check the container, time window and logging configuration."
        )
