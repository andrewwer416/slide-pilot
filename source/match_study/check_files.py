"""Read-only check of an extracted Slide Pilot Match bundle.

Invoke from the bundle root with python checks/check_files.py. Verify the
outer ZIP checksum separately against the one supplied with your delivery.
"""

import argparse
import hashlib
from pathlib import Path


def checksum(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(512 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify(directory):
    result = {}
    root = directory.resolve(strict=True)
    for line in (root / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, relative = line.split("  ", 1)
        target = root / relative
        if (
            not relative
            or target.is_symlink()
            or not target.resolve().is_relative_to(root)
            or relative in result
        ):
            raise ValueError("Invalid bundle entry.")
        if not target.is_file() or checksum(target) != digest:
            raise ValueError("Changed or missing file " + relative)
        result[relative] = digest
    if not result:
        raise ValueError("Missing bundle manifest.")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path("."))
    print("Verified", len(verify(p.parse_args().directory)), "bundled files.")
