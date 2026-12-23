"""Inline the checked-in reader as lazy, plain Python definitions in a folder Pipe.
No model code is downloaded, executed from a string or read from a user library.
"""

import ast
import base64
import hashlib
import importlib.util
import json
import re
import textwrap
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATCH_RELEASE = "RC10"
READER = "match_reader."
NOTES = ("NOTICE.txt", "Apache-2.0.txt")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected source format at " + repr(old[:80]))
    return source.replace(old, new, 1)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _inventory(root):
    manifest = json.loads((root / "models.json").read_bytes())
    folder = root / "weights"
    expected = {
        "ink.onnx",
        "glyphs.onnx",
        "contact.onnx",
        "patterns.onnx",
        "gaps.onnx",
        "english.onnx",
        "english.txt",
        "lettering.onnx",
        *NOTES,
    }
    if set(manifest) != expected or not all(
        (folder / name).is_file() for name in expected
    ):
        raise ValueError("Unexpected model inventory")
    return manifest


def model_id(root):
    """The installed data can survive changes to the Pipe, release and folder ID."""
    manifest = dict(format=1, files=_inventory(root))
    version = sha(json.dumps(manifest, sort_keys=True).encode())[:16]
    return "slide_pilot_models_" + version


def _resources(root):
    manifest = _inventory(root)
    for name, digest in sorted(manifest.items()):
        raw = (root / "weights" / name).read_bytes()
        if sha(raw) != digest:
            raise ValueError(
                f"Reader asset {name} failed verification. Restore the original file."
            )
        if name not in NOTES:
            yield name, digest, raw


def _chunks(raw):
    blob = base64.b64encode(zlib.compress(raw, 6)).decode("ascii")
    for offset in range(0, len(blob), 4096):
        yield blob[offset : offset + 4096]


def _notices(root):
    lines = []
    for name in NOTES:
        lines.append("# " + name)
        lines.extend(
            ("# " + t).rstrip()
            for t in (root / "weights" / name).read_text(encoding="utf8").splitlines()
        )
    return "\n".join(lines)


def model_header(root, identifier):
    return (
        '"""\ntitle: Slide Pilot Reader Models\n'
        "description: Static model data for Slide Pilot. Leave disabled.\n"
        'version: 1.0.0\n"""\n\n'
        "class Filter:\n    pass\n\n"
        f"# {identifier}\n{_notices(root)}\n"
    )


def companion(root):
    """One inert, shareable record. Its payload consists entirely of comments."""
    identifier = model_id(root)
    lines = [model_header(root, identifier).rstrip()]
    for name, _, raw in _resources(root):
        lines.append("# " + name)
        lines.extend("# " + piece for piece in _chunks(raw))
        lines.append("# end")
    return identifier, "\n".join(lines) + "\n"


def models(root, *, separate=False):
    identifier = model_id(root) if separate else ""
    lines = [
        "# Fixed names and digests. Only verified bytes go to the CPU reader.",
        f"_SP_MODEL_ID = {identifier!r}",
        f"_SP_MODEL_HEADER = {model_header(root, identifier) if separate else ''!r}",
        "_SP_ASSETS = {",
    ]
    for name, digest, raw in _resources(root):
        if separate:
            lines.append(f"    {name!r}: ({digest!r}, {len(raw)}, None),")
            continue
        lines.append(f"    {name!r}: ({digest!r}, {len(raw)},")
        for chunk in _chunks(raw):
            lines.append("        b'" + chunk + "'")
        lines[-1] += "),"
    lines.append("}")
    if not separate:
        lines.append(_notices(root))
    return "\n".join(lines)


def specialize(name, code):
    """Match the host's data-only model loader and limit CPU parallelism."""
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
    """Resolve reader imports as direct calls to private, statically defined factories."""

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
            f"# {MATCH_RELEASE} · {name}\ndef {factory}():\n"
            + textwrap.indent(body, "    ")
            + "\n    return _SPNamespace(**locals())\n"
        )
        index[name] = factory
    pieces.append(
        "_SP_FACTORIES = {\n"
        + "".join(f"    {k!r}: {v},\n" for k, v in index.items())
        + "}\n"
    )
    return "\n\n".join(pieces)


def integrate(code, *, separate=False):
    code = replace_once(
        code, "title: Slide Pilot\n", f"title: Slide Pilot · Match {MATCH_RELEASE}\n"
    )
    runtime = (HERE / "runtime.txt").read_text(encoding="utf8")
    runtime = runtime.replace("__MATCH_RELEASE__", MATCH_RELEASE)
    return (
        "\n\n".join(
            (code, runtime, factories(HERE / "reader"), models(HERE, separate=separate))
        )
        + "\n"
    )
