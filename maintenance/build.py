"""Build a folder Pipe for the Open WebUI admin panel without installing Python packages.

Only maintainer input is compiled, from a reviewed Slide Pilot 4.3/4.4 code-only
folder export and a checked RC8 source tree. The resulting Function contains
ordinary Python definitions. It never runs Python from a library, file upload,
model message, or encoded payload. The encoded constants are model data only.
"""

import argparse
import ast
import base64
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import textwrap
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__" and not Path(__file__).is_file():
    # Python can run the four maintenance source files as a zip application.
    HERE = zipfile.Path(sys.argv[0])
BASE = "slide_pilot_vision"
ARTIFACT = "slide_pilot_vision_match"
READER = "match_reader."
NOTES = ("NOTICE.txt", "Apache-2.0.txt")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected source format at " + repr(old[:80]))
    return source.replace(old, new, 1)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def models(root, compact):
    manifest = json.loads((root / "distribution/models.json").read_bytes())
    folder = root / "weights"
    if len(manifest) != 10 or set(manifest) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected model inventory")
    lines = [
        "# Data only. No Python is loaded from the following resources.",
        "_SP_ASSETS = {",
    ]
    for name, digest in sorted(manifest.items()):
        raw = (folder / name).read_bytes()
        if sha(raw) != digest or not re.fullmatch(r"[a-zA-Z0-9.-]+", name):
            raise ValueError("Model identity changed")
        if name in NOTES:
            continue
        lines.append(f"    {name!r}: ({digest!r}, {len(raw)},")
        if compact:
            lines.append("        None),")
        else:
            blob = base64.b64encode(zlib.compress(raw, 6)).decode("ascii")
            for offset in range(0, len(blob), 4096):
                lines.append("        b'" + blob[offset : offset + 4096] + "'")
            lines[-1] += "),"
    lines.append("}")
    for name in NOTES:
        lines.append("# " + name)
        lines.extend(
            "# " + t for t in (folder / name).read_text(encoding="utf8").splitlines()
        )
    return "\n".join(lines)


def specialize(name, code):
    """Omit unrelated CLI, server, HTML and notebook entry points."""
    if name == "webui":
        code = replace_once(
            code, "    from .service import reading", "    reading = _SP_READING"
        )
        code = replace_once(
            code, "    from slide_lab.workspace import Page", "    Page = _SPPage"
        )
        code = replace_once(
            code, "Session(detect_reader(model, profile),", "Session(profile,"
        )
        code = replace_once(
            code,
            "if stopped.is_set():",
            "if stopped.is_set() or loop.time() >= deadline:",
        )
    elif name == "report":
        code = code.split("\ndef item(result):")[0]
        code = (
            code[: code.index("class Observations:")]
            + code[code.index("def escape(s):") :]
        )
        code = code.replace(
            "Inspect the highlighted section to check the route.",
            "Check the route on the original slide.",
        )
    elif name == "backend":
        # In this edition observations travel only via the authenticated WebUI callback.
        header = (
            code[: code.index("def endpoint(reader):")]
            .replace("import urllib.parse\n", "")
            .replace("import urllib.request\n", "")
        )
        body = code[code.index("class Session:") :]
        body = (
            body[: body.index("        self.url =")]
            + "        self.client = None\n\n"
            + body[body.index("    def ask(") :]
        )
        body = replace_once(
            body,
            "req = urllib.request.Request(self.url, data=payload, headers=self.headers)",
            "req = _SPNamespace(data=payload)",
        )
        code = header + body
    if name in {"ink", "spelling", "breaks", "landing", "second_read"}:
        code = code.replace('Path(__file__).with_name("weights")', "_SP_MODELS")
    if name == "ink":
        code = replace_once(
            code, "str(path), providers=", "_sp_asset(path), providers="
        )
        code = replace_once(code, "min(2, max(threads, 1))", "1")
    if name == "scene.printmap":
        code = replace_once(
            code,
            "ort.InferenceSession(str(weight),",
            "ort.InferenceSession(weight.read_bytes(),",
        )
    if name == "second_read":
        code = replace_once(
            code, 'str(WEIGHTS / "english.onnx")', '_sp_asset("english.onnx")'
        )
    if "__file__" in code:
        raise ValueError("Unexpected filesystem dependency in " + name)
    return code


class InternalImports(ast.NodeTransformer):
    """Resolve RC8 imports as direct calls to private, statically defined factories."""

    def __init__(self, current):
        self.current = current
        self.references = set()

    def visit_ClassDef(self, node):
        # WebUI can compile with postponed annotations, then unregister the
        # Function module before the first chat message. dataclasses would look
        # for the missing module to interpret those strings. Preserve the real
        # field types (including np.ndarray) in the local class at definition.
        self.generic_visit(node)
        if not any(
            isinstance(dec, ast.Name)
            and dec.id == "dataclass"
            or isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Name)
            and dec.func.id == "dataclass"
            for dec in node.decorator_list
        ):
            return node
        keys, types, body = [], [], []
        for line in node.body:
            if not isinstance(line, ast.AnnAssign):
                body.append(line)
                continue
            if not isinstance(line.target, ast.Name) or isinstance(
                line.annotation, ast.Constant
            ):
                raise ValueError("Unexpected annotation in " + self.current)
            keys.append(ast.Constant(line.target.id))
            types.append(line.annotation)
            if line.value is not None:
                body.append(ast.Assign(targets=[line.target], value=line.value))
        fields = ast.Assign(
            targets=[ast.Name(id="__annotations__", ctx=ast.Store())],
            value=ast.Dict(keys=keys, values=types),
        )
        body.insert(1 if ast.get_docstring(node) is not None else 0, fields)
        node.body = body
        return node

    def visit_ImportFrom(self, node):
        if not node.level and (node.module or "").split(".")[0] != "match_reader":
            if (node.module or "").split(".")[0] in {
                "slide_lab",
                "slide_core",
                "match_study",
                "__future__",
            }:
                raise ValueError((self.current, ast.unparse(node)))
            return node
        if node.level:
            parent = (READER + self.current).rsplit(".", 1)[0]
            base = importlib.util.resolve_name(
                "." * node.level + (node.module or ""), parent
            )
        else:
            base = node.module
        resolved = []
        for symbol in node.names:
            if symbol.name == "*" or not (
                base == "match_reader" or base.startswith(READER)
            ):
                raise ValueError(ast.unparse(node))
            is_module = base in {"match_reader", "match_reader.scene"}
            package = (base + "." + symbol.name if is_module else base).removeprefix(
                READER
            )
            self.references.add(package)
            access = f"_sp_load({package!r})"
            if not is_module:
                access += "." + symbol.name
            resolved.append(
                ast.parse((symbol.asname or symbol.name) + " = " + access).body[0]
            )
        return resolved


def factories(root):
    pending = {"webui", "scope", "locator", "ink", "second_read", "scene.printmap"}
    done = {}
    while pending:
        name = min(pending)
        pending.remove(name)
        if name in done:
            continue
        if not re.fullmatch(r"(?:scene\.)?[a-z_][a-z0-9_]*", name):
            raise ValueError(name)
        if name in {"tools", "package", "service", "stdio", "__main__"}:
            raise ValueError("Unexpected service dependency " + name)
        code = specialize(
            name, (root / (name.replace(".", "/") + ".py")).read_text(encoding="utf8")
        )
        rewrite = InternalImports(name)
        tree = rewrite.visit(ast.parse(code))
        for n in ast.walk(tree):
            if isinstance(n, (ast.Global, ast.Nonlocal)):
                raise ValueError((name, ast.unparse(n)))
            if isinstance(n, ast.Import) and any(
                k.name.split(".")[0] in {"match_reader", "slide_lab", "slide_core"}
                for k in n.names
            ):
                raise ValueError(ast.unparse(n))
        done[name] = ast.unparse(ast.fix_missing_locations(tree))
        pending.update(rewrite.references - done.keys())
    pieces = []
    index = {}
    for name, body in sorted(done.items()):
        factory = "_sp_module_" + name.replace(".", "__")
        pieces.append(
            f"# RC8 · {name}\ndef {factory}():\n"
            + textwrap.indent(body, "    ")
            + "\n    return _SPNamespace(**locals())\n"
        )
        index[name] = factory
    pieces.append(
        "_SP_FACTORIES = {\n"
        + "".join(f"    {k!r}: {v},\n" for k, v in index.items())
        + "}\n"
    )
    print("Included", len(index), "reader modules.")
    return "\n\n".join(pieces)


def bind(code):
    if (
        'FOLDER_ID = "slide_pilot_vision"' not in code
        or 'SNAPSHOT = ""' not in code
        or 'DATA_ID = ""' not in code
    ):
        raise ValueError("Use a clean code-only slide_pilot_vision folder Pipe.")
    if (
        "async def _answer(self, body, question, identity, request, timer)" not in code
        or "match_reader.webui" in code
    ):
        raise ValueError("Use an original Slide Pilot chat Pipe.")
    parts = {}
    for item in (HERE / "hooks.txt").read_text(encoding="utf8").split("## ")[1:]:
        key, body = item.split("\n", 1)
        parts[key.strip()] = body.rstrip() + "\n"
    code = replace_once(
        code, "title: Slide Pilot\n", "title: Slide Pilot Vision · Match RC8\n"
    )
    base = re.search(r"^version: (4\.[34]\.\d+(?:rc\d+)?)$", code, re.M)
    if not base:
        raise ValueError("Expected a Slide Pilot 4.3 or 4.4 Pipe")
    code = replace_once(
        code, base[0] + "\n", f"version: 0.2.0rc8\nbase_version: {base[1]}\n"
    )
    code = replace_once(
        code,
        "        LIBRARY_DIR: str = Field(",
        parts["valves"] + "        LIBRARY_DIR: str = Field(",
    )
    code = replace_once(
        code,
        "            FOLDER_ID,\n            owner.library_cache,",
        "            _sp_id(owner.valves),\n            None if owner.library_cache and owner.library_cache[1].get('id') != _sp_id(owner.valves) else owner.library_cache,",
    )
    command = '        if question.casefold() == "check library":'
    code = replace_once(code, command, parts["check"] + command)
    early = "        if relation:\n            try:\n                direct = await asyncio.to_thread("
    code = replace_once(
        code,
        early,
        parts["gate"] + early.replace("if relation:", "if relation and not measured:"),
    )
    ranked = "        candidates = candidates[:5]\n        if guarded:"
    code = replace_once(
        code,
        ranked,
        "        candidates = candidates[:5]\n"
        + parts["answer"]
        + "        if guarded:",
    )
    return code


def write_output(dest, data):
    # Keep the last working output intact if a build runs out of space.
    if dest.is_symlink():
        raise ValueError(f"Refusing to replace a symbolic link at {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        prepared = Path(temp) / dest.name
        prepared.write_bytes(data)
        os.replace(prepared, dest)
    print(dest, len(data), sha(data))


def build(base, root, out, compact=False):
    raw = base.read_text(encoding="utf8")
    if Path(base.name).suffix == ".json":
        [item] = json.loads(raw)
        if item.get("type") != "pipe" or item.get("id") != BASE:
            raise ValueError("Expected one code-only chat Pipe")
        raw = item["content"]
    body = bind(raw)
    runtime = (HERE / "support.txt").read_text(encoding="utf8")
    source = "\n\n".join((body, runtime, factories(root), models(root, compact))) + "\n"
    compile(source, "slide_pilot_vision_match.py", "exec")
    name = ARTIFACT + ("_compact" if compact else "")
    obj = dict(
        id=ARTIFACT,
        name="Slide Pilot Vision · Match RC8",
        type="pipe",
        is_active=False,
        is_global=False,
        content=source,
        created_at=0,
        updated_at=0,
        meta={
            "description": "Use your existing private PDF folder. Check reader verifies local support. No automatic package installation."
        },
    )
    dest = out / (name + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps([obj], ensure_ascii=False) + "\n").encode()
    write_output(dest, data)
    write_output(dest.with_suffix(".py"), source.encode("utf8"))
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "base", type=Path, nargs="?", help="Original code-only folder .py or .json"
    )
    cli.add_argument(
        "root",
        type=Path,
        nargs="?",
        help="Directory containing RC8 match_reader sources",
    )
    cli.add_argument("out", type=Path, nargs="?", default=Path("rebuilt"))
    cli.add_argument("--compact", action="store_true")
    args = cli.parse_args()
    if sys.version_info < (3, 10):  # noqa: UP036 - standalone zip used outside the project environment
        cli.error(
            "Use Python 3.10 or newer. The published files were built with Python 3.10."
        )
    if args.base and not args.root:
        cli.error(
            "Supply both base and root, or omit both for the standard folder Pipe."
        )
    root = args.root or Path("source/match_reader")
    if not (root / "distribution/models.json").is_file():
        cli.error(
            "Run this in the RC8 checkout containing source/match_reader, such as ~/slide-pilot-match-rc8."
        )
    build(args.base or HERE / "base43.py", root, args.out, args.compact)
