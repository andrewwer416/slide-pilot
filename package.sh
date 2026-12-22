#!/bin/sh
# Build an Open WebUI Function with the existing Slide Pilot image.
set -eu
cd "$(dirname "$0")"
engine="${ENGINE:-docker}"
if ! command -v "$engine" >/dev/null 2>&1; then engine=podman; fi
image="${SLIDE_PILOT_IMAGE:-localhost/slide-pilot:visual-v1}"
# An existing installation can still refresh code and read older packages.
if [ -z "${SLIDE_PILOT_IMAGE:-}" ] && ! "$engine" image inspect "$image" >/dev/null 2>&1 &&
    "$engine" image inspect localhost/slide-pilot:latest >/dev/null 2>&1; then
    image=localhost/slide-pilot:latest
fi
if ! "$engine" image inspect "$image" >/dev/null 2>&1; then
    echo "Missing $image. Run sh pilot.sh build or select an installed image with SLIDE_PILOT_IMAGE." >&2
    exit 1
fi
mode=offline
if [ "$#" = 1 ] && [ "$1" = "--check-embed" ]; then
    mode=check
    set -- "$image" -c 'import models,sys; sys.exit(0 if models.check_embed() else 1)'
else
    mkdir -p decks data/packages
    folder=0
    for arg in "$@"; do
        if [ "$arg" = "--hybrid" ]; then mode=hybrid; fi
        if [ "$arg" = "--folder" ]; then folder=1; fi
    done
    set -- -v "$PWD/decks:/pilot/decks:ro,z" -v "$PWD/examples:/pilot/examples:ro,z" \
        -v "$PWD/data/packages:/pilot/data/packages:z" "$image" package_model.py "$@"
    if [ "$folder" = 1 ]; then
        # Supply the reader to existing packaging images, even while offline.
        [ -f webui_match/build.py ] || { echo "Missing webui_match/. Update the Slide Pilot checkout." >&2; exit 1; }
        set -- -v "$PWD/webui_match:/pilot/webui_match:ro,z" "$@"
    fi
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
for script in package_model.py pipe.py slide_core.py connector_evidence.py raster_trace.py documents.py models.py native_links.py page_evidence.py render_evidence.py visual_index.py layout_review photo_review endpoint_review stroke_review ownership_review local_review transfer_review; do
    set -- -v "$PWD/$script:/pilot/$script:ro,z" "$@"
done
"$engine" run --rm --pull=never --entrypoint python --user "$(id -u):$(id -g)" "$@"
if [ "$mode" != check ]; then
    echo "Find the generated files in $PWD/data/packages/"
fi
