"""Persistent evidence for one local Slide Lab question.

Give Journal a dedicated new or empty directory on a local Linux filesystem.
An acknowledged save has committed its lossless PNGs and a new journal.json.
Reopen with exactly the same question to recover, even in another process.
Image paths are relative to the journal directory. A view's box is normalized
against its page, or null for an image produced by Python. The file hashes
detect damaged evidence. They do not verify a model's interpretation.
"""

import fcntl
import hashlib
import io
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

_MANIFEST = "journal.json"
_STAGING = ".journal-pending"
_LIMIT = 32 * 1024 * 1024
_REVISIONS = 128
_STATUSES = ("supported", "tentative", "withdrawn")


def _label(value, size, empty=False):
    if not isinstance(value, str) or len(value) > size:
        raise ValueError(f"Expected text up to {size} characters")
    value = " ".join(value.split())
    if (not value and not empty) or not value.isprintable():
        raise ValueError("Expected printable text")
    return value


def _read(directory, name, limit):
    # Only regular, bounded files in the pinned directory can be evidence.
    try:
        fd = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
    except OSError as exc:
        raise ValueError(f"Missing or inaccessible journal file {name}") from exc
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular journal file")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Journal size limit exceeded")
        return data


def _commit(directory, name, data):
    """The directory lock permits one staging file, including after a crash."""
    fd = os.open(
        _STAGING, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(fd)
        os.replace(_STAGING, name, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        try:
            os.unlink(_STAGING, dir_fd=directory)
        except FileNotFoundError:
            pass


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _encode(question, history):
    data = dict(version=1, question=question, history=history)
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode()


class Journal:
    """A revision log. A newer key supersedes all earlier versions of that key."""

    def __init__(self, directory: Path, question: str):
        _label(question, 16384)
        self.question = question
        self.directory = Path(directory).absolute()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._locked(create=True):
            pass

    @classmethod
    def open_existing(cls, directory: Path):
        """Recover a completed journal without creating an empty one."""
        directory = Path(directory).absolute()
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            data = json.loads(_read(fd, _MANIFEST, 2 * 1024 * 1024))
        finally:
            os.close(fd)
        if not isinstance(data, dict) or not isinstance(data.get("question"), str):
            raise ValueError("Missing journal question")
        return cls(directory, data["question"])

    @contextmanager
    def _locked(self, create=False):
        # Multiple MCP instances or a recovery process can share one journal.
        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            names = set(os.listdir(fd))
            if create and not names:
                _commit(fd, _MANIFEST, _encode(self.question, []))
                parent = os.open(self.directory.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(parent)
                finally:
                    os.close(parent)
            data = json.loads(_read(fd, _MANIFEST, 2 * 1024 * 1024))
            if not isinstance(data, dict) or data.get("version") != 1:
                raise ValueError("Unknown journal format")
            if data.get("question") != self.question:
                raise ValueError("This journal belongs to a different question")
            rows = data.get("history")
            if not isinstance(rows, list) or len(rows) > _REVISIONS:
                raise ValueError("Invalid journal history")
            try:
                files, size = self._verify(fd, rows)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("Invalid journal record") from exc
            if _STAGING in names:
                # Only a recognized and fully verified journal owns this file.
                os.unlink(_STAGING, dir_fd=fd)
            yield fd, rows, files, size
        finally:
            os.close(fd)

    @staticmethod
    def _verify(fd, rows):
        files = {}
        size = 0
        for revision, row in enumerate(rows, 1):
            if row["revision"] != revision or row["status"] not in _STATUSES:
                raise ValueError("Invalid journal revision")
            _label(row["key"], 160)
            _label(row["finding"], 1200, empty=row["status"] == "withdrawn")
            _label(row["page"], 512)
            if not re.fullmatch("[0-9a-f]{64}", row["source"]):
                raise ValueError("Invalid page identity")
            _check_views([v["id"] for v in row["views"]], row["status"])
            for v in row["views"]:
                name, digest = v["path"], v["sha256"]
                if digest not in files:
                    if not re.fullmatch(r"v[0-9]{3}-[0-2]\.png", name):
                        raise ValueError("Invalid journal image path")
                    blob = _read(fd, name, _LIMIT - size)
                    if _digest(blob) != digest:
                        raise ValueError(f"Damaged evidence image {name}")
                    files[digest] = name
                    size += len(blob)
                elif files[digest] != name:
                    raise ValueError("Inconsistent journal image reference")
        return files, size

    def save(
        self, board, key: str, finding: str, views: list[int], status: str = "supported"
    ) -> str:
        """Commit a finding with 1–3 existing view IDs. Withdrawal permits [] and empty text."""
        return self.save_many(board, {_label(key, 160): finding}, views, status)

    def save_many(
        self,
        board,
        findings: dict[str, str],
        views: list[int],
        status: str = "supported",
    ) -> str:
        """Save a nonempty batch of findings with one shared set of images, all or none."""
        if status not in _STATUSES:
            raise ValueError("Use supported, tentative or withdrawn")
        if not isinstance(findings, dict) or not 1 <= len(findings) <= _REVISIONS:
            raise ValueError("Expected a nonempty mapping of keys to findings")
        items = {
            _label(k, 160): _label(v, 1200, empty=status == "withdrawn")
            for k, v in findings.items()
        }
        if len(items) != len(findings):
            raise ValueError("Repeated journal key in the same batch")
        _check_views(views, status)
        selected = [(i, board.view(i), board.rectangles[i]) for i in views]
        with self._locked() as (fd, rows, files, size):
            rev = len(rows) + 1
            if len(rows) + len(items) > _REVISIONS:
                raise ValueError("Journal revision limit reached")
            common = dict(
                status=status,
                page=_label(board.page.label, 512),
                source=board.page.digest,
                page_number=board.page.number,
                views=[],
            )
            new = {}
            for pos, (i, image, box) in enumerate(selected):
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                blob = buf.getvalue()
                digest = _digest(blob)
                if digest not in files:
                    size += len(blob)
                    if size > _LIMIT:
                        raise ValueError("Journal image budget exceeded")
                    name = f"v{rev:03}-{pos}.png"
                    files[digest] = name
                    new[name] = blob
                common["views"].append(
                    dict(id=i, path=files[digest], sha256=digest, box=box)
                )
            for key, finding in items.items():
                rows.append(
                    dict(revision=len(rows) + 1, key=key, finding=finding, **common)
                )
            data = _encode(self.question, rows)
            if len(data) > 2 * 1024 * 1024:
                raise ValueError("Journal metadata budget exceeded")
            # The manifest is the commit point. Unreferenced PNGs from an
            # interrupted revision are invisible and may be replaced on retry.
            for name, blob in new.items():
                _commit(fd, name, blob)
            _commit(fd, _MANIFEST, data)
        label = next(iter(items)) if len(items) == 1 else f"{len(items)} findings"
        return f"Saved revision {len(rows)} · {status} · {label}"

    def history(self) -> list[dict]:
        """Read all committed revisions, including withdrawn and replaced entries."""
        with self._locked() as (_, rows, _, _):
            return rows

    def records(self) -> list[dict]:
        """Latest active revision of each key, preserving original key order."""
        latest = {row["key"]: row for row in self.history()}
        return [r for r in latest.values() if r["status"] != "withdrawn"]

    def summary(self, include_tentative=True) -> str:
        """Render only current findings. Pass False when recovering partial answers."""
        lines = []
        for r in self.records():
            if r["status"] == "supported" or include_tentative:
                paths = ", ".join(v["path"] for v in r["views"])
                lines.append(
                    f"[{r['status']}] {r['key']} — {r['finding']} ({r['page']} · {paths})"
                )
        return "\n".join(lines)


def _check_views(views, status):
    if (
        not isinstance(views, list)
        or len(views) > 3
        or (not views and status != "withdrawn")
        or any(type(i) is not int or not 0 <= i < 48 for i in views)
        or len(set(views)) != len(views)
    ):
        raise ValueError("Supply one to three distinct existing view IDs")
