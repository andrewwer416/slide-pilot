"""Isolate diagram tracing given a transcription of printed names.

This is an intentionally assisted experiment. It does not measure Inkling or
Glimmer. Supply role-separated name lists and slide types, no endpoints, boxes,
pairings or gaps. The regular reader finds all boxes. The first phase collects
the literal crops the reader would see, recognizing clear words with the
built-in glyph tool. Inspect sheets for the remaining crops. Only the second
phase runs the matching process, using those checked literal readings.

Never use the results as a release score. Keep all reference answers separate.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from match_reader import ink, labels, process, reader, spelling
from slide_lab.workspace import Page

from .trial import digest, inputs, member, store


def load(path):
    return json.loads(path.read_bytes())


def cases(folder):
    jobs, _ = inputs(folder)
    last = None
    for job in jobs:
        if last != job["deck"]:
            last = job["deck"]
            if digest(member(folder / "decks", last).read_bytes()) != job["sha256"]:
                raise ValueError("Changed slide deck")
            data = member(folder / "pdf", Path(last).stem + ".pdf").read_bytes()
        if job.get("render_sha256") and digest(data) != job["render_sha256"]:
            raise ValueError("Changed reference PDF")
        yield job, Page(last, data, job.get("page", job["slide"]))


def cards(spec):
    if set(spec) == {"items", "destinations"}:
        return spec["items"] + spec["destinations"]
    if set(spec) == {"subjects", "kind"} and spec["kind"] in (
        "diagram",
        "table",
        "chart",
    ):
        return spec["subjects"]
    raise ValueError("Names or type only.")


def sample_id(im):
    return digest(f"{im.size}".encode() + im.convert("RGB").tobytes())


def heading(lists, job):
    return lists[job["id"]] if job["id"] in lists else lists[job["set"]]


def extract(folder, work, lists):
    if work.exists():
        raise FileExistsError("Use a fresh folder.")
    work.mkdir(mode=0o700, parents=True)
    tiles = work / "tiles"
    tiles.mkdir()
    ambiguous = {}
    for j, p in cases(folder):
        known = set(cards(heading(lists, j)))
        rgb = np.asarray(process.render(p, 1680))
        regions = labels.discover(rgb, ink.predict(rgb, threads=1), p.source, p.number)
        ids = labels.visible_chips(rgb, regions)
        result = []
        for start in range(0, len(ids), 15):
            group = ids[start : start + 15]
            crops = [reader.sample(rgb, regions[i]["box"]) for i in group]
            glyphs = spelling.glyphs(
                [spelling.glyph_chip(rgb, regions[i]["box"]) for i in group]
            )
            words = []
            for im, (name, scores) in zip(crops, glyphs, strict=True):
                crop = Image.fromarray(im)
                ident = sample_id(crop)
                if name in known and scores and min(scores) > 0.84:
                    words.append({"text": name})
                else:
                    if ident not in ambiguous:
                        num = len(ambiguous) + 1
                        ambiguous[ident] = num
                        crop.save(tiles / f"{num}.png")
                    words.append({"review": ambiguous[ident]})
            result.append(dict(hash=sample_id(reader.board(crops)), words=words))
        store(member(work, j["id"] + ".json"), dict(batches=result, document=p.digest))
        print(j["id"], len(ids), "uncertain so far", len(ambiguous), flush=True)
    store(work / "tiles.json", ambiguous)
    sheets(work)


def sheets(work):
    entries = load(work / "tiles.json")
    font = ImageFont.load_default()
    for start in range(0, len(entries), 80):
        img = Image.new("RGB", (5 * 244, 16 * 63), "white")
        draw = ImageDraw.Draw(img)
        for i in range(min(80, len(entries) - start)):
            num = start + i + 1
            x, y = i % 5 * 244, i // 5 * 63
            with Image.open(work / "tiles" / f"{num}.png") as piece:
                piece.thumbnail((203, 59))
                img.paste(piece, (x + 37, y + 31 - piece.height // 2))
            draw.text((x + 2, y + 22), str(num), font=font, fill="#3b5182")
            draw.line((x, y + 62, x + 243, y + 62), fill="#657582")
        img.save(work / f"sheet-{start + 1}.png")


class PrintedInventory:
    reader = model = "given-names-only"

    def __init__(self, spec, batches, checked):
        cards(spec)
        self.spec = spec
        self.batches = iter(batches)
        self.checked = checked
        self.calls = []

    def ask(self, images, prompt, grammar, limit, stage):
        self.calls.append(stage)
        if stage in ("inventory", "subjects_inventory"):
            return json.dumps(self.spec)
        if stage == "photographs":
            # Printed transcripts never supply visual identities for
            # uncaptioned pictures. Keep them unresolved in this control.
            size = grammar.splitlines()[0].count(" word")
            if not 1 <= size <= 12:
                raise ValueError("Unexpected photograph request")
            return json.dumps({str(i + 1): "?" for i in range(size)})
        if stage == "transcribe":
            batch = next(self.batches)
            if sample_id(images[0]) != batch["hash"]:
                raise ValueError("Different crop sheet")
            return json.dumps(
                {
                    str(i): (
                        item["text"]
                        if "text" in item
                        else self.checked[str(item["review"])]
                    )
                    for i, item in enumerate(batch["words"], 1)
                }
            )
        if stage == "describe":
            matches = re.findall(r"\nGroup [AB]: (.+)", prompt)

            def overlap(group):
                g = set(json.loads(group))
                return len(g.intersection(self.spec["items"])) - len(
                    g.intersection(self.spec["destinations"])
                )

            a, b = map(overlap, matches)
            return json.dumps({"listGroup": "A" if a > b else "B" if b > a else "?"})
        raise ValueError("Unexpected stage " + stage)


def run(folder, work, lists, result, limit):
    result.mkdir(mode=0o700, parents=True, exist_ok=True)
    checked = load(work / "transcript.json")
    if {int(k) for k in checked} != set(load(work / "tiles.json").values()):
        raise ValueError("Review all requested crops.")
    start = time.monotonic()
    for j, p in cases(folder):
        dest = member(result, j["id"] + ".json")
        if dest.exists():
            continue
        if time.monotonic() - start > limit:
            print("Time limit reached")
            return
        data = load(member(work, j["id"] + ".json"))
        if data["document"] != p.digest:
            raise ValueError("Page changed.")
        session = PrintedInventory(heading(lists, j), data["batches"], checked)
        record = process.process(p, j["question"], session)
        # Crops were collected before the normal routing decision. Count
        # ordinary routing as its actual non-answer in the score. With any
        # model calls, still require a byte-matched, complete transcription.
        bypassed = not session.calls and record["state"] == "ordinary"
        if not bypassed and next(session.batches, None) is not None:
            raise ValueError("Unconsumed sheets")
        record.update(id=j["id"], deck=j["sha256"], slide=j["slide"], trial="assisted")
        store(dest, record)
        print(j["id"], record["state"], round(time.monotonic() - start), flush=True)
    print("Finished")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["extract", "run"])
    for name in ("input", "crops", "names"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--seconds", type=int, default=420)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    lists = load(args.names)
    if args.mode == "extract":
        extract(args.input, args.crops, lists)
    elif args.output:
        run(args.input, args.crops, lists, args.output, args.seconds)
    else:
        cli.error("Choose an empty output folder.")


if __name__ == "__main__":
    main()
