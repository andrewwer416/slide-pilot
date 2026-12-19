#!/bin/sh
# Build an Open WebUI Function with the existing Slide Pilot image.
set -eu
cd "$(dirname "$0")"
if [ "$#" = 1 ] && [ "$1" = "--reader" ]; then
    exec python3 package_model.py --reader
fi
engine="${ENGINE:-docker}"
if ! command -v "$engine" >/dev/null 2>&1; then engine=podman; fi
image="${SLIDE_PILOT_IMAGE:-localhost/slide-pilot:latest}"
if ! "$engine" image inspect "$image" >/dev/null 2>&1; then
    echo "Missing $image. Run sh pilot.sh build or load your existing Slide Pilot image." >&2
    exit 1
fi
mode=offline
if [ "$#" = 1 ] && [ "$1" = "--check-embed" ]; then
    mode=check
    set -- "$image" -c 'import models,sys; sys.exit(0 if models.check_embed() else 1)'
else
    mkdir -p decks data/packages
    for arg in "$@"; do
        if [ "$arg" = "--hybrid" ]; then mode=hybrid; fi
    done
    set -- -v "$PWD/decks:/pilot/decks:ro,z" -v "$PWD/examples:/pilot/examples:ro,z" \
        -v "$PWD/data/packages:/pilot/data/packages:z" "$image" package_model.py "$@"
fi
if [ "$mode" != offline ]; then
    [ -f .env ] || { echo "Configure the embedding gateway in .env first." >&2; exit 1; }
    mkdir -p certs
    set -- --network=host --env-file .env -v "$PWD/certs:/pilot/certs:ro,z" "$@"
else
    set -- --network=none "$@"
fi
case "$("$engine" --version)" in
    *podman*) set -- --userns=keep-id "$@" ;;
esac
for script in package_model.py pipe.py slide_core.py connectors.py documents.py models.py; do
    set -- -v "$PWD/$script:/pilot/$script:ro,z" "$@"
done
"$engine" run --rm --pull=never --entrypoint python --user "$(id -u):$(id -g)" "$@"
if [ "$mode" != check ]; then
    echo "Find the generated files in $PWD/data/packages/"
fi
