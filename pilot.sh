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
image="${SLIDE_PILOT_IMAGE:-localhost/slide-pilot:visual-v1}"
rhel="${SLIDE_PILOT_BASE_IMAGE:-}${SLIDE_PILOT_REDHAT_REPO:-}"
build_pilot() {
    if [ -n "$rhel" ]; then
        : "${SLIDE_PILOT_BASE_IMAGE:?Set SLIDE_PILOT_BASE_IMAGE to your RHEL 9 image}"
        : "${SLIDE_PILOT_REDHAT_REPO:?Set SLIDE_PILOT_REDHAT_REPO to the absolute path of redhat.repo}"
        if [ ! -f "$SLIDE_PILOT_REDHAT_REPO" ] || [ ! -r "$SLIDE_PILOT_REDHAT_REPO" ] || [ ! -s "$SLIDE_PILOT_REDHAT_REPO" ]; then
            echo "Missing, empty or unreadable redhat.repo" >&2
            exit 1
        fi
        set -- "$@" --build-arg "SLIDE_PILOT_BASE_IMAGE=$SLIDE_PILOT_BASE_IMAGE" \
            --secret "id=redhat_repo,src=$SLIDE_PILOT_REDHAT_REPO" --build-arg REQUIRE_REDHAT_REPO=1
    fi
    if [ -n "${SLIDE_PILOT_PIP_CA:-}" ]; then
        set -- "$@" --secret "id=pip_ca,src=$SLIDE_PILOT_PIP_CA" --build-arg REQUIRE_PIP_CA=1
    fi
    if [ -n "${SLIDE_PILOT_PIP_CONFIG:-}" ]; then
        set -- "$@" --secret "id=pip_config,src=$SLIDE_PILOT_PIP_CONFIG" --build-arg REQUIRE_PIP_CONFIG=1
    fi
    "$engine" build "$@" -t "$image" .
}

if [ "${1:-}" = build ]; then
    shift
    build_pilot "$@"
    exit 0
fi
if ! "$engine" image inspect "$image" >/dev/null 2>&1; then
    if [ "$image" = localhost/slide-pilot:latest ] && [ -f slide-pilot-amd64.tar.gz ] && [ -z "${rhel}${SLIDE_PILOT_PIP_CA:-}${SLIDE_PILOT_PIP_CONFIG:-}" ]; then
        "$engine" load -i slide-pilot-amd64.tar.gz
    else
        build_pilot
    fi
fi
case "$("$engine" --version)" in
  *podman*) set -- --userns=keep-id --user "$(id -u):$(id -g)" "$image" "$@" ;;
  *) set -- --user "$(id -u):$(id -g)" "$image" "$@" ;;
esac
exec "$engine" run --rm --network=host --env-file .env \
    -v "$PWD/data:/pilot/data" -v "$PWD/decks:/pilot/decks:ro" -v "$PWD/examples:/pilot/examples:ro" "$@"
