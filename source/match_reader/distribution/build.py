"""Stage only the reader and its explicit local dependencies, then build a wheel."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def stage(folder):
    shutil.copy2(HERE / "pyproject.toml", folder / "pyproject.toml")
    shutil.copy2(ROOT / "slide_core.py", folder / "slide_core.py")
    assets = ["templates", "weights"]
    for pkg in ["match_reader", "slide_lab"]:
        (folder / pkg).mkdir()
        for f in (ROOT / pkg).glob("*.py"):
            if pkg == "slide_lab" and f.stem not in (
                "__init__",
                "workspace",
                "kernel",
                "server",
                "library",
                "journal",
            ):
                continue
            shutil.copy2(f, folder / pkg / f.name)
    (folder / "match_reader/scene").mkdir()
    for f in (ROOT / "match_reader/scene").glob("*.py"):
        shutil.copy2(f, folder / "match_reader/scene" / f.name)
    # Include the offline verifier and serial evaluator, never any recorded
    # observations, training code, answer keys or example files.
    (folder / "match_study").mkdir()
    for module in (
        "__init__",
        "recording",
        "example",
        "trial",
        "paired",
        "network_score",
        "score",
        "published",
        "quiet",
        "label_control",
        "check_files",
    ):
        f = ROOT / "match_study" / (module + ".py")
        shutil.copy2(f, folder / "match_study" / f.name)
    for sub in assets:
        shutil.copytree(ROOT / "match_reader" / sub, folder / "match_reader" / sub)
    weights = folder / "match_reader/weights"
    import hashlib
    import json

    manifest = json.loads((HERE / "models.json").read_bytes())
    if set(p.name for p in weights.iterdir()) != set(manifest):
        raise ValueError("Wrong set of auxiliary models")
    for name, expected in manifest.items():
        if hashlib.sha256((weights / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Incorrect auxiliary model " + name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        stage(folder)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--disable-pip-version-check",
                "--no-deps",
                "--no-index",
                "--no-build-isolation",
                str(folder),
                "-w",
                str(dest),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
