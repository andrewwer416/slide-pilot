"""Run with python3 -m unittest discover -s docker from the checkout."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from install import install


class PipBuild(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.secrets = Path(directory.name)
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_public_build(self):
        with (
            patch("subprocess.call", return_value=0) as pip,
            self.assertRaises(SystemExit) as exit_code,
        ):
            install(self.secrets)
        self.assertEqual(exit_code.exception.code, 0)
        self.assertNotIn("PIP_CERT", pip.call_args.kwargs["env"])

    def test_required_secrets(self):
        for name in ("pip_ca", "pip_config"):
            with (
                self.subTest(name=name),
                patch.dict(os.environ, {"REQUIRE_" + name.upper(): "1"}),
            ):
                with self.assertRaisesRegex(SystemExit, "missing"):
                    install(self.secrets)
                (self.secrets / name).touch()
                with self.assertRaisesRegex(SystemExit, "empty"):
                    install(self.secrets)
                (self.secrets / name).unlink()

    def test_invalid_ca(self):
        (self.secrets / "pip_ca").write_text("not a PEM")
        with self.assertRaisesRegex(SystemExit, "invalid CA bundle"):
            install(self.secrets)

    def test_secrets_only_in_child_environment(self):
        config = self.secrets / "pip_config"
        ca = self.secrets / "pip_ca"
        config.write_text("[global]")
        ca.write_text("mock PEM")
        with patch("ssl.create_default_context"), patch("subprocess.run") as pip:
            pip.return_value.returncode = 0
            install(self.secrets)
        env = pip.call_args.kwargs["env"]
        self.assertEqual(env["PIP_CERT"], str(ca))
        self.assertEqual(env["PIP_CONFIG_FILE"], str(config))
        self.assertNotIn("PIP_CERT", os.environ)
        self.assertNotIn("PIP_CONFIG_FILE", os.environ)

    def test_private_errors_redacted(self):
        (self.secrets / "pip_config").write_text("[global]")
        with patch("subprocess.run") as pip:
            pip.return_value.returncode = 1
            pip.return_value.stdout = (
                b"SSLERROR: https://user:private-token@packages.example"
            )
            with self.assertRaisesRegex(SystemExit, "TLS verification") as error:
                install(self.secrets)
            self.assertNotIn("private-token", str(error.exception))
