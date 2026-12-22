"""A per-slide Python workspace for a trusted local, rootless Podman runtime.

The controller only exchanges bounded text and raw RGB pixels. Python runs
inside the disposable container, never in the caller. Code can access anything
inside the image. Use a trusted, secret-free local slide-lab:python-v1 build.
The container shares the host kernel. This is a local research tool, not a
hardened public service for mutually untrusted users.
"""

import os
import selectors
import struct
import subprocess
import time
import uuid

from PIL import Image

_MAX_CODE = 16_384
_MAX_TEXT = 4_096
_MAX_IMAGES = 3
_MAX_EDGE = 1280
_MAX_PIXELS = 32_000_000
_FRAME = struct.Struct("!II")

# The only executable passed on the command line. Model code and slide pixels
# travel via stdin, never through shell arguments, mounted files or logs.
_WORKER = r'''
import os, sys, struct, io, contextlib, traceback

rx = os.fdopen(os.dup(0), "rb")
tx = os.fdopen(os.dup(1), "wb")
with open(os.devnull, "r+b") as null:
    for fd in range(3):
        os.dup2(null.fileno(), fd)
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageEnhance

cv2.setNumThreads(1)
frame = struct.Struct("!II")
max_text, max_images, edge = map(int, sys.argv[1:])
w, h = frame.unpack(rx.read(frame.size))
im = Image.frombytes("RGB", (w,h), rx.read(w*h*3))

class Output(io.StringIO):
    def write(self, s):
        left = max(0, max_text - self.tell())
        if left:
            super().write(s[:left])
        if len(s) > left:
            self.truncated = True
        return len(s)

def show(image):
    """Snapshot a PIL or NumPy RGB / grayscale image, with a bounded preview."""
    if len(images) >= max_images:
        raise ValueError(f"show() limit is {max_images} images per cell")
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image) or min(image.size) < 1:
        raise ValueError("show expects a non-empty PIL image or NumPy image array")
    panel = image.convert("RGB")
    panel.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    images.append((panel.size, panel.tobytes()))

workspace = dict(__name__="__main__", im=im, show=show, Image=Image, ImageOps=ImageOps,
                 ImageDraw=ImageDraw, ImageEnhance=ImageEnhance, np=np, cv2=cv2)
from slide_lab_figures import install
workspace["plt"] = install(show, edge)
tx.write(b"LAB1")
tx.flush()
while prefix := rx.read(4):
    size, = struct.unpack("!I", prefix)
    source = rx.read(size).decode("utf-8")
    images, out = [], Output()
    width, height = frame.unpack(rx.read(frame.size))
    selected = (Image.frombytes("RGB", (width,height), rx.read(width*height*3))
                if width else im.copy())
    workspace.update(im=selected,show=show)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            exec(compile(source, "<cell>", "exec"), workspace)
        except BaseException as exc:
            out.write("".join(traceback.format_exception_only(type(exc), exc)))
    text = out.getvalue()[:max_text]
    if getattr(out, "truncated", False):
        text = text[:max_text-14] + "\n[truncated]"
    data = text.encode("utf-8", "replace")
    tx.write(frame.pack(len(data), len(images)))
    tx.write(data)
    for shape, pixels in images:
        tx.write(frame.pack(*shape))
        # Avoid flooding the container attach buffer on multi-megabyte images.
        for start in range(0,len(pixels),65536):
            tx.write(pixels[start:start+65536])
            tx.flush()
            if rx.read(1)!=b"+":
                raise SystemExit

    tx.flush()
'''


def _command(name):
    return [
        "podman",
        "--remote=false",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--pull=never",
        "--log-driver=none",
        "--network=none",
        "--http-proxy=false",
        "--no-hosts",
        "--pid=private",
        "--ipc=private",
        "--uts=private",
        "--user=10001:10001",
        "--security-opt=no-new-privileges",
        "--cap-drop=ALL",
        "--read-only",
        "--read-only-tmpfs=false",
        "--image-volume=ignore",
        "--tmpfs=/pilot:ro,notmpcopyup,size=1m",
        "--tmpfs=/tmp:ro,notmpcopyup,size=1m",
        "--workdir=/tmp",
        "--memory=768m",
        "--memory-swap=768m",
        "--pids-limit=24",
        "--shm-size=8m",
        "--ulimit=cpu=60:60",
        "--ulimit=core=0:0",
        "--ulimit=fsize=8388608:8388608",
        "--ulimit=nofile=128:128",
        "--timeout=1800",
        "--stop-timeout=0",
        "--entrypoint=/usr/bin/env",
        "localhost/slide-lab:python-v1",
        "-i",
        "PATH=/opt/slide-pilot/bin:/usr/local/bin:/usr/bin:/bin",
        "LANG=C.UTF-8",
        "HOME=/tmp",
        "OPENBLAS_NUM_THREADS=1",
        "OMP_NUM_THREADS=1",
        "/opt/slide-pilot/bin/python",
        "-I",
        "-B",
        "-u",
        "-c",
        _WORKER,
        str(_MAX_TEXT),
        str(_MAX_IMAGES),
        str(_MAX_EDGE),
    ]


class Kernel:
    """Use one instance in a with block for one slide and one question.

    run() returns (stdout_and_errors, list_of_pil_images). Python variables
    persist until the block ends. Protocol failures or timeouts close the
    container and raise. A normal Python exception is returned as cell text.
    """

    def __init__(self, image, *, timeout=8.0):
        if (
            not isinstance(image, Image.Image)
            or min(image.size) < 1
            or image.width * image.height > _MAX_PIXELS
        ):
            raise ValueError("Expected a nonempty PIL image of at most 32 megapixels")
        if not 0 < timeout <= 60:
            raise ValueError("Timeout must be in (0, 60] seconds")
        self.image = image
        self.timeout = timeout
        self.name = "slide-cell-" + uuid.uuid4().hex
        self._proc = None

    def __enter__(self):
        if self._proc is not None:
            raise RuntimeError("Already inside a slide workspace")
        if os.geteuid() == 0:
            raise RuntimeError("Start the slide workspace as a rootless user")
        try:
            self._proc = subprocess.Popen(
                _command(self.name),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except FileNotFoundError as error:
            raise RuntimeError(
                "Podman is required for isolated Python execution"
            ) from error
        try:
            for stream in (self._proc.stdin, self._proc.stdout):
                os.set_blocking(stream.fileno(), False)
            deadline = time.monotonic() + 20
            self._write(_FRAME.pack(*self.image.size), deadline)
            self._write(self.image.convert("RGB").tobytes(), deadline)
            if self._read(4, deadline) != b"LAB1":
                raise RuntimeError("Slide workspace failed its startup handshake")
            return self
        except BaseException:
            self.close()
            raise

    def _transfer(self, stream, buffer, event, deadline):
        view = memoryview(buffer)
        fd = stream.fileno()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, event)
            while view:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("Slide workspace timed out and was closed")
                try:
                    if event == selectors.EVENT_WRITE:
                        count = os.write(fd, view[:65536])
                    else:
                        count = os.readv(fd, [view])
                except BlockingIOError:
                    continue
                if count == 0:
                    raise RuntimeError(
                        "Slide workspace exited. Check rootless Podman, memory limits and localhost/slide-lab:python-v1."
                    )
                view = view[count:]

    def _read(self, n, deadline):
        block = bytearray(n)
        self._transfer(self._proc.stdout, block, selectors.EVENT_READ, deadline)
        return bytes(block)

    def _write(self, data, deadline):
        self._transfer(self._proc.stdin, data, selectors.EVENT_WRITE, deadline)

    def run(self, code, *, view=None):
        if self._proc is None:
            raise RuntimeError("Open a slide workspace with 'with Kernel(image)' first")
        if view is not None and (
            not isinstance(view, Image.Image)
            or min(view.size) < 1
            or view.width * view.height > _MAX_PIXELS
        ):
            raise ValueError("Invalid view")
        data = code.encode("utf-8")
        if len(data) > _MAX_CODE:
            return f"Cell too large. Use less than {_MAX_CODE} UTF-8 bytes.", []
        deadline = time.monotonic() + self.timeout
        try:
            self._write(struct.pack("!I", len(data)) + data, deadline)
            if view is None:
                self._write(_FRAME.pack(0, 0), deadline)
            else:
                self._write(_FRAME.pack(*view.size), deadline)
                self._write(view.convert("RGB").tobytes(), deadline)
            n, count = _FRAME.unpack(self._read(_FRAME.size, deadline))
            if n > 4 * _MAX_TEXT or count > _MAX_IMAGES:
                raise RuntimeError("Invalid workspace output sizes")
            text = self._read(n, deadline).decode("utf-8")[:_MAX_TEXT]
            images = []
            for _ in range(count):
                w, h = _FRAME.unpack(self._read(_FRAME.size, deadline))
                if not (1 <= w <= _MAX_EDGE and 1 <= h <= _MAX_EDGE):
                    raise RuntimeError("Invalid workspace image size")
                length = w * h * 3
                pixels = bytearray()
                for offset in range(0, length, 65536):
                    pixels.extend(self._read(min(65536, length - offset), deadline))
                    self._write(b"+", deadline)
                images.append(Image.frombytes("RGB", (w, h), bytes(pixels)))
            return text, images
        except BaseException:
            self.close()
            raise

    def close(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()
            proc.stdout.close()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                subprocess.run(
                    [
                        "podman",
                        "--remote=false",
                        "rm",
                        "--force",
                        "--ignore",
                        self.name,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                    check=True,
                )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)

    def __exit__(self, *exc):
        self.close()
