"""Install dependencies with optional build-only pip secrets."""

import os
import ssl
import subprocess
import sys
from pathlib import Path


def install(secrets=Path("/run/secrets")):
    env = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    private = False
    for name, variable, label in (
        ("pip_config", "PIP_CONFIG_FILE", "pip.conf"),
        ("pip_ca", "PIP_CERT", "CA bundle"),
    ):
        path = secrets / name
        if not path.exists() and env.get("REQUIRE_" + name.upper(), "0") == "0":
            continue
        if (
            not path.is_file()
            or not path.stat().st_size
            or not os.access(path, os.R_OK)
        ):
            sys.exit(f"Slide Pilot: missing, empty or unreadable {label} build secret.")
        if name == "pip_ca":
            try:
                ssl.create_default_context(cafile=str(path))
            except OSError:
                sys.exit(
                    "Slide Pilot: invalid CA bundle. Supply a PEM certificate bundle."
                )
        env[variable] = str(path)
        private = True
        print(f"Slide Pilot: mounted {label} for pip.", flush=True)

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-input",
        "--no-cache-dir",
        "-r",
        "requirements.txt",
    ]
    if not private:
        sys.exit(subprocess.call(cmd, env=env))

    # A private index can include credentials or tokens even in its error messages.
    result = subprocess.run(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if result.returncode:
        text = result.stdout.lower()
        if b"certificate_verify_failed" in text or b"sslerror" in text:
            sys.exit(
                "Slide Pilot: pip TLS verification failed. Check SLIDE_PILOT_PIP_CA and the index hostname."
            )
        sys.exit(
            "Slide Pilot: private pip install failed. Check pip.conf, credentials, package availability and network access."
        )
    print("Slide Pilot: private pip install succeeded.")


if __name__ == "__main__":
    install()
