"""Run one model on an immutable question list. No answer key is loaded.

A trial reads one document at a time and uses a fresh model session per
question. Results are written atomically and can be resumed. Use a new output
directory after any change to the input, reader, model profile or server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import cv2

import match_reader
from match_reader.service import Settings, read_page
from slide_lab.server import Shelf


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def member(folder, name):
    if not isinstance(name, str) or name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("Expected one local filename.")
    path = folder / name
    if path.is_symlink():
        raise ValueError("Use local copies of the inputs.")
    return path


def fingerprint():
    folder = Path(match_reader.__file__).parent
    records = []
    for pattern in ("*.py", "scene/*.py", "weights/*.onnx", "weights/*.txt"):
        for path in sorted(folder.glob(pattern)):
            records.append(
                (path.relative_to(folder).as_posix(), digest(path.read_bytes()))
            )
    return digest(json.dumps(records).encode())


def inputs(folder):
    raw = member(folder, "jobs.json").read_bytes()
    jobs = json.loads(raw)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("No scheduled questions.")
    ids = set()
    for job in jobs:
        member(folder, job["id"])
        member(folder, job["deck"])
        if job["id"] in ids:
            raise ValueError("Duplicate question ID.")
        ids.add(job["id"])
        if type(job["slide"]) is not int or job["slide"] < 1:
            raise ValueError("Invalid slide number.")
        if "page" in job and (type(job["page"]) is not int or job["page"] < 1):
            raise ValueError("Invalid PDF page number.")
        if (
            not isinstance(job.get("question"), str)
            or not 1 <= len(job["question"].strip()) <= 3000
        ):
            raise ValueError("Expected a question of at most 3000 characters.")
    return jobs, digest(raw)


def store(path, result):
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


@contextmanager
def one_writer(path):
    import fcntl

    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    with member(path, ".reader.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another trial is using this directory.") from None
        yield


def run(folder, output, settings, rendered=False):
    jobs, work = inputs(folder)
    token = settings.session()
    spec = dict(
        input=work,
        method=fingerprint(),
        reader=token.reader,
        model=token.model,
        protocol=token.protocol,
        host=digest(token.url.encode()),
        rendered=rendered,
    )
    batch = digest(json.dumps(spec, sort_keys=True).encode())
    with one_writer(output.parent):
        if output.is_symlink():
            raise ValueError("Choose a local directory for this trial.")
        output.mkdir(mode=0o700, exist_ok=True)
        identity = member(output, ".run.json")
        if identity.exists():
            if json.loads(identity.read_bytes()) != spec:
                raise ValueError("A different trial used this output directory.")
        elif any(output.iterdir()):
            raise ValueError("Choose an empty output directory.")
        else:
            store(identity, spec)
        count = 0
        for deck in dict.fromkeys(j["deck"] for j in jobs):
            planned = [j for j in jobs if j["deck"] == deck]
            source = member(folder / "decks", deck)
            if source.stat().st_size > 128 * 1024**2:
                raise ValueError("Deck exceeds input limit.")
            sha = digest(source.read_bytes())
            if any(sha != j["sha256"] for j in planned):
                raise ValueError("Input revision changed.")
            if rendered:
                path = member(folder / "pdf", Path(deck).stem + ".pdf")
                if path.stat().st_size > 128 * 1024**2:
                    raise ValueError("Export exceeds input limit.")
                supplied = digest(path.read_bytes())
                if any(
                    supplied != j.get("render_sha256") or not j.get("page")
                    for j in planned
                ):
                    raise ValueError("Missing or unmatched PDF digest for " + deck)
            else:
                path = source
            pending = []
            for j in planned:
                out = member(output, j["id"] + ".json")
                if out.exists():
                    previous = json.loads(out.read_bytes())
                    if (
                        previous.get("trial_id") != batch
                        or previous.get("id") != j["id"]
                        or previous.get("reader") != token.reader
                        or previous.get("model") != token.model
                        or (
                            rendered
                            and (
                                previous.get("page") != j["page"]
                                or previous.get("digest") != supplied
                            )
                        )
                        or previous.get("question") != j["question"]
                        or previous.get("deck") != sha
                        or previous.get("slide") != j["slide"]
                    ):
                        raise ValueError("Question and stored result differ.")
                    count += 1
                else:
                    pending.append((out, j))
            if not pending:
                continue
            shelf = Shelf([path])
            try:
                if digest(path.read_bytes()) != (supplied if rendered else sha):
                    raise ValueError("Source changed during the read.")
                for out, j in pending:
                    n = j["page"] if rendered else j["slide"]
                    pg = shelf.page(1, n)
                    if rendered and pg.digest != supplied:
                        raise ValueError("Export changed during the read.")
                    start = time.monotonic()
                    result = read_page(pg, j["question"], settings)
                    result.update(
                        id=j["id"],
                        source=deck,
                        slide=j["slide"],
                        deck=sha,
                        wall=round(time.monotonic() - start, 3),
                        trial_id=batch,
                    )
                    store(out, result)
                    count += 1
                    print(
                        f"{count}/{len(jobs)}  {j['id']}  {result['state']}  {result['wall']:.1f}s",
                        flush=True,
                    )
            finally:
                shelf.close()
    return count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--reader", choices=["inkling", "glimmer", "muse"], required=True)
    cli.add_argument(
        "--rendered",
        action="store_true",
        help="Use original PDF exports bound to the manifest.",
    )
    options = cli.parse_args()
    cv2.setNumThreads(1)
    run(
        options.input,
        options.output,
        Settings.configured(options.reader),
        options.rendered,
    )


if __name__ == "__main__":
    main()
