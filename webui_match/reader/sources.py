"""Open one authorized, seekable PDF at a time. Never cache document bytes."""

import hashlib
import os
import stat
from contextlib import contextmanager

from .gateway import ReaderError


def _identity(info):
    if not stat.S_ISREG(info.st_mode):
        raise ReaderError("Expected a regular library PDF.")
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _verify(stream, digest, check_running):
    header = stream.read(5)
    if header != b"%PDF-":
        raise ReaderError(
            "The selected file is not a complete PDF. Republish the library."
        )
    observed = hashlib.sha256(header)
    while True:
        check_running()
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        observed.update(chunk)
    if observed.hexdigest() != digest:
        raise ReaderError(
            "The PDF digest does not match the library index. Republish the library."
        )
    stream.seek(0)


class Sources:
    """Per-request integrity checks shared by previews and the one chosen page."""

    def __init__(self, resolve, check_running):
        self.resolve = resolve
        self.check_running = check_running
        self.verified = {}

    @contextmanager
    def open(self, row):
        self.check_running()
        # The host checks scope, digest syntax, regular-file status and length.
        path = self.resolve(row)
        digest = row["source"]
        try:
            flags = (
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0)
            )
            stream = open(
                path, "rb", opener=lambda name, mode: os.open(name, flags | mode)
            )
        except OSError:
            raise ReaderError(
                "Cannot open the selected PDF. Check the library mount."
            ) from None
        with stream:
            before = _identity(os.fstat(stream.fileno()))
            if before != _identity(path.lstat()):
                raise ReaderError(
                    "The library PDF changed while opening. Retry the question."
                )
            if self.verified.get(digest) != before:
                _verify(stream, digest, self.check_running)
                if before != _identity(os.fstat(stream.fileno())):
                    raise ReaderError(
                        "The library PDF changed during verification. Retry the question."
                    )
                self.verified[digest] = before
            yield stream
            if before != _identity(os.fstat(stream.fileno())):
                raise ReaderError(
                    "The library PDF changed during reading. Retry the question."
                )
