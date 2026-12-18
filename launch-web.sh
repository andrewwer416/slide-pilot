#!/bin/sh
# Reuse the deployed image and data. Leave the old server on 8787 alone.
set -eu
cd "$(dirname "$0")"
port="${SLIDE_WEB_PORT:-8788}"
echo "Open http://127.0.0.1:$port/ on this machine once startup completes."
# On Linux, CLI-created indexes are private to their owner.
set --
if [ "$(uname -s)" = Linux ] && [ "$(id -u)" != 0 ]; then
    mkdir -p data
    if [ -O data/index.json ] || { [ ! -e data/index.json ] && [ -O data ]; }; then
        set -- --user "$(id -u):$(id -g)"
    fi
fi
exec docker compose run --rm --no-deps --pull never "$@" \
    -p "127.0.0.1:$port:8787" \
    -v "$PWD/api.py:/pilot/api.py:ro,Z" \
    -v "$PWD/web.py:/pilot/web.py:ro,Z" \
    pilot serve --host 0.0.0.0 --port 8787
