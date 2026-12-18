"""Exercise the launcher without a private image, repository or container engine."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class RhelBuild(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.project = root / "checkout"
        self.project.mkdir()
        for filename in ("pilot.sh", ".env.example"):
            shutil.copy(Path(__file__).resolve().parents[1] / filename, self.project)
        engine = root / "builder"
        engine.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        engine.chmod(0o700)
        self.repo = root / "private redhat.repo"
        self.repo.write_text("[test-only]\nenabled=1\n")
        self.env = {"PATH": os.environ["PATH"], "ENGINE": str(engine)}

    def launch(self, **variables):
        return subprocess.run(
            ["sh", "pilot.sh", "build", "--no-cache"],
            cwd=self.project,
            env={**self.env, **variables},
            capture_output=True,
            text=True,
        )

    def test_rhel_and_pip_secrets(self):
        result = self.launch(
            SLIDE_PILOT_BASE_IMAGE="localhost/custom:9",
            SLIDE_PILOT_REDHAT_REPO=str(self.repo),
            SLIDE_PILOT_PIP_CA="/private/ca.pem",
            SLIDE_PILOT_PIP_CONFIG="/private/pip.conf",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        args = result.stdout.splitlines()
        self.assertIn("--no-cache", args)
        self.assertIn("SLIDE_PILOT_BASE_IMAGE=localhost/custom:9", args)
        self.assertIn("REQUIRE_REDHAT_REPO=1", args)
        self.assertIn(f"id=redhat_repo,src={self.repo}", args)
        self.assertIn("id=pip_ca,src=/private/ca.pem", args)
        self.assertIn("id=pip_config,src=/private/pip.conf", args)
        self.assertNotIn("test-only", result.stdout)

    def test_missing_inputs_stop_before_build(self):
        for inputs in [
            {"SLIDE_PILOT_BASE_IMAGE": "localhost/custom:9"},
            {"SLIDE_PILOT_REDHAT_REPO": str(self.repo)},
            {
                "SLIDE_PILOT_BASE_IMAGE": "localhost/custom:9",
                "SLIDE_PILOT_REDHAT_REPO": str(self.repo.with_suffix(".missing")),
            },
        ]:
            with self.subTest(inputs=inputs):
                result = self.launch(**inputs)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("--no-cache", result.stdout)

    def test_default_build(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0)
        self.assertIn("--no-cache", result.stdout)
        self.assertNotIn("--secret", result.stdout)
        self.assertNotIn("--build-arg", result.stdout)
