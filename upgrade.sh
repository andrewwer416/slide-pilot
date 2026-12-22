#!/bin/sh
# Install Slide Pilot Match in its own environment and exercise the bundled examples.
set -eu
umask 077
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
cd "$root"
python=${PYTHON:-python3}
env_dir=${SLIDE_MATCH_VENV:-"$root/.venv-match"}
if [ "$#" -ne 0 ]; then
    echo "Run sh upgrade.sh from the package. See UPGRADE.md for chat and MCP setup." >&2
    exit 2
fi
if [ -z "$env_dir" ] || [ -e "$env_dir" ] || [ -L "$env_dir" ]; then
    echo "Choose a new SLIDE_MATCH_VENV directory. No existing environment was changed." >&2
    exit 1
fi
if ! command -v "$python" >/dev/null 2>&1; then
    echo "Set PYTHON to an installed Python with venv support. The tested version is Python 3.10." >&2
    exit 1
fi
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1 OPENCV_OPENCL_RUNTIME=disabled
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
"$python" -I -c 'import sys
if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    raise SystemExit("The pinned dependencies need Python 3.10 to 3.12. Set PYTHON to a compatible executable.")'
"$python" -I checks/check_files.py .
"$python" -I -m venv "$env_dir"
venv_python="$env_dir/bin/python"
"$venv_python" -I -m pip install --only-binary=:all: --no-compile \
    -c wheel/versions.txt wheel/slide_pilot_match-0.2.0rc8-py3-none-any.whl 'mcp>=1.30,<2'
"$venv_python" -I -m pip check
"$venv_python" -I checks/system_check.py examples --mode both
printf '\nInstalled in %s\n' "$env_dir"
printf '%s\n' 'Both recorded readers passed the CLI and MCP checks.' \
    'See UPGRADE.md to connect a live endpoint or generate your own companion Pipe.'
