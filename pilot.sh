#!/bin/sh
# Linux launcher. Run this file with sh from the extracted project.
set -eu
cd "$(dirname "$0")"
if [ ! -f .env ]; then
    cp .env.example .env
    chmod 600 .env
    echo 'Created .env with placeholders. Edit it before running a model request.'
fi
mkdir -p data decks
engine="${ENGINE:-docker}"
if ! command -v "$engine" >/dev/null 2>&1; then engine=podman; fi
image=localhost/slide-pilot:latest
if ! "$engine" image inspect "$image" >/dev/null 2>&1; then
    if [ -f slide-pilot-amd64.tar.gz ]; then
        "$engine" load -i slide-pilot-amd64.tar.gz
    else
        "$engine" build -t "$image" .
    fi
fi
case "$("$engine" --version)" in
  *podman*) set -- --userns=keep-id --user "$(id -u):$(id -g)" "$image" "$@" ;;
  *) set -- --user "$(id -u):$(id -g)" "$image" "$@" ;;
esac
exec "$engine" run --rm --network=host --env-file .env \
    -v "$PWD/data:/pilot/data" -v "$PWD/decks:/pilot/decks:ro" -v "$PWD/examples:/pilot/examples:ro" "$@"
