#!/bin/sh
# Optional private HTTPS renderer, using the existing offline packaging image.
set -eu
cd "$(dirname "$0")"
id="${1:-slide_pilot_vision}"
case "$id" in *[!a-z0-9_]*|"") echo "Pass a Slide Pilot Function ID." >&2; exit 1;; esac
engine="${ENGINE:-docker}"
if ! command -v "$engine" >/dev/null 2>&1; then engine=podman; fi
image="${SLIDE_PILOT_IMAGE:-localhost/slide-pilot:visual-v1}"
# An existing installation can still render older packages.
if [ -z "${SLIDE_PILOT_IMAGE:-}" ] && ! "$engine" image inspect "$image" >/dev/null 2>&1 &&
    "$engine" image inspect localhost/slide-pilot:latest >/dev/null 2>&1; then
    image=localhost/slide-pilot:latest
fi
library="$PWD/data/packages/${id}_data.py"
for file in "$library" "$PWD/certs/renderer.crt" "$PWD/certs/renderer.key"; do
    if [ ! -s "$file" ]; then echo "Missing $file" >&2; exit 1; fi
done
umask 077
mkdir -p data/renderer
token="$PWD/data/renderer/$id.token"
if [ ! -e "$token" ]; then
    python3 -c 'import secrets,sys
with open(sys.argv[1],"x") as f: f.write(secrets.token_urlsafe(40)+"\n")' "$token"
fi
echo "Use the token in data/renderer/$id.token in the Pipe Valves. Keep it private."
set -- --rm --pull=never --read-only --cap-drop=ALL --security-opt=no-new-privileges \
    --user "$(id -u):$(id -g)" --entrypoint python \
    -p "${RENDER_BIND:-127.0.0.1}:${RENDER_PORT:-8443}:8443" \
    -v "$library:/library.py:ro,z" -v "$token:/renderer.token:ro,z" \
    -v "$PWD/certs/renderer.crt:/renderer.crt:ro,z" -v "$PWD/certs/renderer.key:/renderer.key:ro,z"
for script in renderer.py package_model.py slide_core.py; do
    set -- -v "$PWD/$script:/pilot/$script:ro,z" "$@"
done
case "$("$engine" --version)" in *podman*) set -- --userns=keep-id "$@";; esac
exec "$engine" run "$@" "$image" renderer.py /library.py --token /renderer.token --cert /renderer.crt --key /renderer.key
