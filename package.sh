#!/bin/sh
# Build an Open WebUI Function with the existing Slide Pilot image.
set -eu
cd "$(dirname "$0")"
engine="${ENGINE:-docker}"
if ! command -v "$engine" >/dev/null 2>&1; then engine=podman; fi
image="${SLIDE_PILOT_IMAGE:-localhost/slide-pilot:latest}"
if ! "$engine" image inspect "$image" >/dev/null 2>&1; then
    echo "Missing $image. Run sh pilot.sh build or load your existing Slide Pilot image." >&2
    exit 1
fi
mkdir -p decks data/packages
mode=offline
for arg in "$@"; do
    if [ "$arg" = "--hybrid" ]; then mode=hybrid; fi
done
set -- "$image" package_model.py "$@"
if [ "$mode" = hybrid ]; then
    [ -f .env ] || { echo "Configure the embedding gateway in .env for --hybrid." >&2; exit 1; }
    mkdir -p certs
    set -- --network=host --env-file .env -v "$PWD/certs:/pilot/certs:ro,z" "$@"
else
    set -- --network=none "$@"
fi
case "$("$engine" --version)" in
    *podman*) set -- --userns=keep-id "$@" ;;
esac
for script in package_model.py pipe.py slide_core.py documents.py models.py; do
    set -- -v "$PWD/$script:/pilot/$script:ro,z" "$@"
done
"$engine" run --rm --pull=never --entrypoint python --user "$(id -u):$(id -g)" \
    -v "$PWD/decks:/pilot/decks:ro,z" -v "$PWD/examples:/pilot/examples:ro,z" \
    -v "$PWD/data/packages:/pilot/data/packages:z" "$@"
echo "Find the generated files in $PWD/data/packages/"
