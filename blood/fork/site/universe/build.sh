#!/bin/sh
# A standalone package. Sync this directory to a worker with wasm-ld.
set -eu
if [ "${1:-}" = stage ]; then
    site_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
    dir="$site_dir/dist/universe-build"
    mkdir -p "$dir"
    cp "$site_dir"/universe/*.blood "$site_dir/universe/build.sh" "$dir/"
    exit
fi
blood="${BLOOD:-blood}"
if [ ! -d .blood ]; then "$blood" load --stage-only .; fi
"$blood" check .
"$blood" test light_tests.blood
"$blood" build universe --cdylib --target wasm32-unknown-unknown -o universe.wasm
