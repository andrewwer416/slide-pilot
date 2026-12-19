"""Exercise host-side mount detection and the actual container copy protocol."""

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import webui_library


class Publish(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.mount = self.home / "volume"
        self.mount.mkdir()
        self.folder = self.home / "data" / "packages" / "test_library"
        self.folder.mkdir(parents=True)
        self.destination = self.mount / "slide-pilot" / self.folder.name
        self.mounts = [
            dict(
                Type="volume",
                Source="container-storage",
                Destination=str(self.mount),
                RW=True,
            )
        ]
        self.pdf = b"%PDF-1.7\n" + b"A" * 1234567
        self.key = hashlib.sha256(self.pdf).hexdigest()
        (self.folder / (self.key + ".pdf")).write_bytes(self.pdf)
        self.index = self.folder / "library.json"
        self.index.write_text(
            json.dumps(
                dict(
                    id="test",
                    format="pdf-folder-v1",
                    sources={self.key: len(self.pdf)},
                    slides=[{}],
                )
            )
        )

    def run_helper(self, *args):
        original = subprocess.check_output

        def engine(cmd, **kwargs):
            if cmd[1] == "inspect":
                return json.dumps(self.mounts).encode()
            self.assertEqual(cmd[1:6], ["exec", "-i", "webui", "python", "-c"])
            return original(
                [sys.executable, *cmd[5:]], stderr=subprocess.PIPE, **kwargs
            )

        buf = io.StringIO()
        with (
            patch.object(sys, "argv", ["webui_library.py", "webui", "test", *args]),
            patch.object(
                webui_library, "__file__", str(self.home / "webui_library.py")
            ),
            patch.object(subprocess, "check_output", side_effect=engine),
            redirect_stdout(buf),
            redirect_stderr(io.StringIO()),
        ):
            webui_library.main()
        return buf.getvalue()

    def test_check_only_and_explicit_volume_copy(self):
        self.assertIn("No direct bind", self.run_helper())
        self.assertFalse(self.destination.exists())
        with self.assertRaises(SystemExit):
            self.run_helper("--copy-to", str(self.home))
        self.mounts[0]["RW"] = False
        with self.assertRaises(SystemExit):
            self.run_helper("--copy-to", str(self.mount))
        self.mounts[0]["RW"] = True
        self.assertIn("Copied 1", self.run_helper("--copy-to", str(self.mount)))
        self.assertEqual(
            (self.destination / "library.json").read_bytes(), self.index.read_bytes()
        )
        self.assertEqual(
            (self.destination / (self.key + ".pdf")).read_bytes(), self.pdf
        )
        self.assertEqual(self.destination.stat().st_mode & 0o077, 0)
        self.assertIn("Copied 0", self.run_helper("--copy-to", str(self.mount)))

    def test_bind_mount_returns_container_path_and_does_not_copy(self):
        self.mounts.append(
            dict(
                Type="bind",
                Source=str(self.home / "data"),
                Destination=str(self.home / "data"),
                RW=False,
            )
        )
        self.assertIn("LIBRARY_DIR = " + str(self.folder), self.run_helper())
        self.assertFalse(self.destination.exists())

    def test_bad_content_cannot_replace_index(self):
        self.run_helper("--copy-to", str(self.mount))
        old = self.index.read_bytes()
        wrong = "0" * 64
        self.index.write_bytes(old.replace(self.key.encode(), wrong.encode()))
        (self.folder / (wrong + ".pdf")).write_bytes(self.pdf)
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_helper("--copy-to", str(self.mount))
        self.assertEqual((self.destination / "library.json").read_bytes(), old)
        self.assertFalse((self.destination / (wrong + ".pdf")).exists())
