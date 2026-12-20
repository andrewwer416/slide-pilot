#!/bin/sh
# Generate and score an isolated OCR and connector test library. No provider access.
set -eu
umask 077
cd "$(dirname "$0")"
engine=${ENGINE:-docker}
if ! command -v "$engine" >/dev/null 2>&1; then engine=podman; fi
image="${SLIDE_PILOT_IMAGE:-localhost/slide-pilot:visual-v1}"
mkdir -p data/diagnostics
mode=assembly
case "${1:-}" in --field) mode=field ;; "") ;; *) echo "Usage: sh run_diagram_audit.sh [--field]" >&2; exit 1 ;; esac
out=$(mktemp -d "$PWD/data/diagnostics/diagrams.XXXXXXXX")
printf 'Saving audit in %s\n' "$out"
set -- --rm --network=none --pull=never --user "$(id -u):$(id -g)" \
    --entrypoint sh -w /pilot -v "$out:/pilot/data:z" \
    -v "$PWD/tests:/pilot/tests:ro,z"
case "$("$engine" --version)" in
    *podman*) set -- --userns=keep-id "$@" ;;
esac
for file in field_benchmark.py path_benchmark.py diagram_benchmark.py package_model.py documents.py models.py slide_core.py pipe.py connector_evidence.py raster_trace.py native_links.py render_evidence.py page_evidence.py visual_index.py layout_review photo_review endpoint_review stroke_review ownership_review local_review transfer_review; do
    set -- -v "$PWD/$file:/pilot/$file:ro,z" "$@"
done
if [ "$mode" = field ]; then
    exec "$engine" run "$@" "$image" -ec 'python field_benchmark.py --output /pilot/data/field'
fi
"$engine" run "$@" "$image" -ec '
    umask 077
    for width in 1600 800; do
        dest=/pilot/data/source-$width
        python diagram_benchmark.py --width "$width" --export "$dest" > "$dest-known.log"
        (
            cd "$dest"
            python /pilot/package_model.py --folder --id slide_pilot_benchmark --name "Diagram Benchmark"
        )
        lib=$dest/data/packages/slide_pilot_benchmark_library
        python package_model.py --evaluate "$lib" --cases "$dest/cases.csv" > "$dest/codes.log"
        python package_model.py --evaluate "$lib" --cases "$dest/labels.csv" > "$dest/labels.log"
        python diagram_benchmark.py --library "$lib" > "$dest/endpoints.log"
        echo "Source width $width"
        tail -3 "$dest/codes.log"
        tail -3 "$dest/labels.log"
        cat "$dest/endpoints.log"
        python path_benchmark.py --library "$lib"
    done
'
