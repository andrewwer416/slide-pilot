"""Find a prepared library in an existing WebUI mount, or publish it into a volume."""

import argparse
import inspect
import json
import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath


def backend():
    """Runs under the container's configured user. No changes in check mode."""
    import hashlib
    import json
    import os
    import re
    import sys
    import tempfile
    from pathlib import Path

    action, directory, identifier, name = sys.argv[1:]
    folder = Path(directory)
    if folder.resolve() != folder or not folder.is_absolute():
        sys.exit("Use a real directory without symlinks.")

    def check(index):
        if index.is_symlink() or not index.is_file():
            sys.exit("The index is not visible. Check mount paths and permissions.")
        metadata = json.loads(index.read_bytes())
        if (
            metadata.get("id") != identifier
            or metadata.get("format") != "pdf-folder-v1"
        ):
            sys.exit("Library format or ID mismatch.")
        for key, size in metadata["sources"].items():
            if not re.fullmatch("[0-9a-f]{64}", key):
                sys.exit("Invalid source ID.")
            pdf = folder / (key + ".pdf")
            if pdf.is_symlink() or not pdf.is_file() or pdf.stat().st_size != size:
                sys.exit("Missing or incomplete source PDF.")
            if action == "check":
                with pdf.open("rb") as f:
                    f.read(1)
        return len(metadata["slides"])

    if action == "check":
        print("Readable library. Slide count", check(folder / "library.json"))
        return
    if action == "existing":
        print(
            json.dumps(
                {
                    p.stem: p.stat().st_size
                    for p in folder.glob("*.pdf")
                    if not p.is_symlink() and p.is_file()
                }
            )
        )
        return
    if action != "put" or not re.fullmatch(r"([0-9a-f]{64}\.pdf|library\.json)", name):
        sys.exit("Invalid library file.")
    os.umask(0o077)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp) / name
        digest = hashlib.sha256()
        with staged.open("xb") as f:
            for chunk in iter(lambda: sys.stdin.buffer.read(1024 * 1024), b""):
                f.write(chunk)
                digest.update(chunk)
        if name == "library.json":
            check(staged)
        elif digest.hexdigest() != staged.stem:
            sys.exit("Content mismatch. Previous index unchanged.")
        staged.replace(folder / name)


def mounted_path(library, mounts):
    for m in sorted(mounts, key=lambda m: len(m["Source"]), reverse=True):
        if m["Type"] == "bind" and library.is_relative_to(m["Source"]):
            return PurePosixPath(m["Destination"]) / library.relative_to(m["Source"])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "container", help="Name or ID of the running Open WebUI container"
    )
    parser.add_argument(
        "id", nargs="?", default="slide_pilot_vision", help="Packaged Pipe ID"
    )
    parser.add_argument(
        "--copy-to",
        help="Explicitly stage a copy under this existing private writable mount inside WebUI",
    )
    args = parser.parse_args()
    if not re.fullmatch("[a-z][a-z0-9_]{0,62}", args.id) or not re.fullmatch(
        "[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.container
    ):
        parser.error("Invalid Pipe ID or container name.")
    engine = os.getenv("ENGINE") or ("docker" if shutil.which("docker") else "podman")
    mounts = (
        json.loads(
            subprocess.check_output(
                [engine, "inspect", "--format", "{{json .Mounts}}", args.container]
            )
        )
        or []
    )
    mounts = [m for m in mounts if m["Type"] in ("bind", "volume")]
    root = Path(__file__).resolve().parent / "data" / "packages"
    library = root / (args.id + "_library")
    directory = mounted_path(library, mounts)
    if args.copy_to:
        base = PurePosixPath(args.copy_to)
        if (
            not base.is_absolute()
            or ".." in base.parts
            or not any(str(base) == m["Destination"] and m.get("RW") for m in mounts)
        ):
            parser.error(
                "Select an existing writable mount by its exact container destination."
            )
        directory = base / "slide-pilot" / library.name
    else:
        print("Existing container mounts", flush=True)
        for m in mounts:
            print(
                m["Destination"], m["Type"], "writable" if m.get("RW") else "read-only"
            )
        if not directory:
            print(
                "No direct bind mount for the prepared folder. Use --copy-to with a private writable data mount, or ask for a read-only bind mount."
            )
            return
        if not (library / "library.json").is_file():
            print("Possible bind mount at", directory)
            print(
                "Run sh package.sh --folder with the matching --id, then check again."
            )
            return

    def execute(action, name="", stdin=subprocess.DEVNULL):
        code = inspect.getsource(backend) + "\nbackend()"
        return subprocess.check_output(
            [
                engine,
                "exec",
                "-i",
                args.container,
                "python",
                "-c",
                code,
                action,
                str(directory),
                args.id,
                name,
            ],
            stdin=stdin,
            text=True,
        )

    if (
        library.is_symlink()
        or (library / "library.json").is_symlink()
        or not (library / "library.json").is_file()
    ):
        parser.error("Run sh package.sh --folder with the matching --id first.")
    if args.copy_to:
        with (library / "library.json").open("rb") as index:
            meta = json.load(index)
            if meta["id"] != args.id or meta["format"] != "pdf-folder-v1":
                parser.error("Library format or ID mismatch.")
            existing = json.loads(execute("existing"))
            count = 0
            for key, size in meta["sources"].items():
                if not re.fullmatch("[0-9a-f]{64}", key):
                    parser.error("Invalid source ID.")
                if existing.get(key) == size:
                    continue
                pdf = library / (key + ".pdf")
                if pdf.is_symlink() or not pdf.is_file():
                    parser.error("Missing library PDF.")
                with pdf.open("rb") as f:
                    execute("put", pdf.name, f)
                count += 1
            index.seek(0)
            execute("put", "library.json", index)
            print("Copied", count, "new or changed PDFs and published the index.")
    print(execute("check").strip())
    print("LIBRARY_DIR =", directory)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.returncode) from None
