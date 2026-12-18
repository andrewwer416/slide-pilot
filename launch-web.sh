#!/bin/sh
# Run the official Open WebUI with the already-built Slide Pilot image on Linux.
set -eu
cd "$(dirname "$0")"
[ -f .env ] || { echo "Create .env from .env.example and set the model endpoints and PILOT_KEY." >&2; exit 1; }
compose_ui() {
    docker compose -p slide-pilot-ui -f compose.openwebui.yaml "$@"
}
case "${1:-start}" in
    stop) compose_ui down; exit ;;
    logs) compose_ui logs --tail=80; exit ;;
    privacy) compose_ui exec -T openwebui python /webui_link.py privacy; exit ;;
    start|check) ;;
    *) echo "Usage: sh launch-web.sh [start|check|privacy|stop|logs]" >&2; exit 2 ;;
esac
mkdir -p data decks certs
# Check the address from the Docker host before replacing the running services.
owner=$(compose_ui run --rm --no-deps --pull never -T --entrypoint python slides openwebui_backend.py preflight)
# Some Compose runtimes report success even if the one-off container failed.
if ! printf '%s\n' "$owner" | grep -Eq '^[0-9]+:[0-9]+$'; then
    echo "Startup check failed. The existing services were left in place." >&2
    exit 1
fi
export SLIDE_RUN_AS="${SLIDE_RUN_AS:-$owner}"
if [ "${1:-start}" = check ]; then
    # Also check the result marker for runtimes that discard the container exit status.
    output=$(compose_ui run --rm --no-deps --pull never -T --entrypoint python slides models.py) || {
        printf '%s\n' "$output"
        exit 1
    }
    printf '%s\n' "$output"
    printf '%s\n' "$output" | grep -q '^EMBED OK '
    printf '%s\n' "$output" | grep -q '^CHAT OK '
    exit 0
fi
archive=slide-pilot-openwebui-amd64.tar.gz
if [ -f "$archive" ] && ! docker image inspect ghcr.io/open-webui/open-webui:v0.13.4-slim >/dev/null 2>&1; then
    docker load -i "$archive"
fi
echo 'Starting Open WebUI and indexing slides. The first run can take a few minutes.'
if ! compose_ui up -d --no-build --force-recreate --wait --wait-timeout 600; then
    compose_ui logs --tail=20
    exit 1
fi
compose_ui exec -T openwebui python /webui_link.py privacy
compose_ui logs --tail=10 slides | grep -E "Published |Nemotron unavailable" || true
compose_ui exec -T openwebui sh -c 'echo "Open ${WEBUI_URL}/"'
echo 'Select slide-pilot and send "List decks" to see the active slides and search mode.'
