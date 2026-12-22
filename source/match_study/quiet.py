"""Measure tracing with only an unordered subject inventory.

An overview is the only donated observation. No crops, positions or
links are supplied. This is never a score for either model.
"""

import argparse
import json
import time
from pathlib import Path

import cv2

from match_reader import process
from match_study import label_control as lc
from match_study.trial import digest, fingerprint, member, store


class Silent:
    reader = model = "given-names-only"

    def __init__(self, inventory):
        lc.cards(inventory)
        self.spec = inventory
        self.calls = []
        self.hash = digest(
            json.dumps(inventory, sort_keys=True, ensure_ascii=False).encode()
        )
        self.sizes = []

    def ask(self, images, prompt, grammar, tokens, stage):
        if len(self.calls) >= 32:
            raise ValueError("Observation limit exceeded")
        self.calls.append(stage)
        if stage in ("inventory", "subjects_inventory"):
            if (stage == "inventory") != ("items" in self.spec):
                raise ValueError("Mismatched inventory")
            return json.dumps(self.spec)
        if stage == "describe":
            # No hint about which group supplies the subjects.
            return json.dumps({"listGroup": "?"})
        if stage in ("transcribe", "photographs"):
            size = grammar.splitlines()[0].count(" word")
            if not 1 <= size <= 15:
                raise ValueError("Unexpected request")
            self.sizes.append(size)
            return json.dumps({str(i + 1): "?" for i in range(size)})
        raise ValueError("Unexpected observation request")


def run(source, spec, dest, seconds, subset=()):
    start = time.monotonic()
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    method = fingerprint()
    inventories = lc.load(spec)
    for job, page in lc.cases(source):
        k = job["id"]
        if subset and k not in subset:
            continue
        observation = Silent(lc.heading(inventories, job))
        path = member(dest, k + ".json")
        bind = dict(
            id=k,
            deck=job["sha256"],
            slide=job["slide"],
            question=job["question"],
            roster=observation.hash,
            digest=page.digest,
            trial="assisted",
            ration="roster",
            runtime=method,
        )
        if path.exists():
            prior = lc.load(path)
            if not all(prior.get(key) == v for key, v in bind.items()):
                raise ValueError("Mismatched recording")
            continue
        if time.monotonic() - start > seconds:
            print("Chunk", k)
            return
        record = process.process(page, job["question"], observation)
        record.update(**bind, withheld_cells=sum(observation.sizes))
        store(path, record)
        print(
            k,
            record["state"],
            len(record.get("pairs", [])),
            record["withheld_cells"],
            flush=True,
        )
    print("Finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ("source", "spec", "dest"):
        parser.add_argument(p, type=Path)
    parser.add_argument("--seconds", type=float, default=350)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.source, args.spec, args.dest, args.seconds, args.case)
