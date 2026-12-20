"""Repeatable line-density stress test with randomly permuted destinations.

Known node rectangles isolate path tracing. There are no OCR or provider calls.
"""

import argparse
import io
import random
from collections import Counter

from PIL import Image

from diagram_benchmark import score, summary
from raster_trace import trace_raster
from tests.diagram_cases import Diagram


def permutations(seed, count, density, elbows=False):
    rng = random.Random(seed)
    for i in range(count):
        # A one-to-one permutation is used to generate the drawing, and
        # never passed to the tracer. Include one disconnected pair per page.
        y = [round(165 + j * 610 / (density - 1)) for j in range(density)]
        source = [(f"A{j}", 160, v + rng.randint(-4, 4)) for j, v in enumerate(y)]
        dest = [(f"B{j}", 1440, v + rng.randint(-4, 4)) for j, v in enumerate(y)]
        # For elbows, shift the two sets of lanes apart so separate
        # horizontal runs cannot lie directly on top of one another.
        if elbows:
            dest = [(name, x, v + 36) for name, x, v in dest]
        rng.shuffle(dest)
        columns = list(range(density))
        if elbows:
            rng.shuffle(columns)
        missing = rng.randrange(density)
        lines = []
        truth = {}
        for j, ((a, _, u), (b, _, v)) in enumerate(zip(source, dest)):
            truth[a] = None if j == missing else b
            if j != missing:
                x = round(360 + columns[j] * 880 / (density - 1))
                bends = [(x, u), (x, v)] if elbows else []
                lines.append([(250, u), *bends, (1350, v)])
        rng.shuffle(lines)
        yield Diagram(
            "permutation", f"X-{i}", source + dest, lines, truth, weight=1 + i % 3
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=81273)
    parser.add_argument("--pages", type=int, default=50, help="per density")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument(
        "--elbows", action="store_true", help="Use two orthogonal turns per path"
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        help="Optional lossy screenshot compression, 1 to 95",
    )
    args = parser.parse_args()
    if args.jpeg_quality is not None and not 1 <= args.jpeg_quality <= 95:
        parser.error("Choose a JPEG quality from 1 to 95.")
    if not (512 <= args.width <= 3200 and 1 <= args.pages <= 1000):
        parser.error("Choose a width from 512 to 3200 and 1 to 1000 pages.")
    for density in (3, 5, 8):
        counts = Counter()
        for d in permutations(args.seed, args.pages, density, args.elbows):
            image, regions = d.render(args.width)
            if args.jpeg_quality:
                data = io.BytesIO()
                image.save(data, "JPEG", quality=args.jpeg_quality)
                with Image.open(data) as decoded:
                    image = decoded.convert("RGB")
            paths = trace_raster(image, regions)
            counts.update(score(d.expected, [[p["a"], p["b"]] for p in paths]))
        print(f"{density - 1} connectors · {summary(counts)}", flush=True)


if __name__ == "__main__":
    main()
