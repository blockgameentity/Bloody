#!/bin/sh
# Run stage or full build from site/ (or any directory); run compile from the staged directory.
# Only the compile step needs Blood and wasm-ld.
set -eu
if [ "${1:-}" = compile ]; then
    blood="${BLOOD:-blood}"
    if [ ! -d .blood ]; then "$blood" load --stage-only .; fi
    "$blood" check airlock
    "$blood" test airlock
    "$blood" build airlock --cdylib --target wasm32-unknown-unknown -o airlock.wasm
    exit
fi
site_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
repo_root=$(CDPATH='' cd -- "$site_dir/.." && pwd)
dir="$site_dir/dist/airlock-build"
mkdir -p "$dir/airlock" "$dir/pkg/verify"
cp "$site_dir"/airlock/*.blood "$dir/airlock/"
{
    printf 'namespace airlock\n\n'
    sed -n '/^fn has_byte/,/^}/p' "$site_dir/examples.blood"
    cat "$site_dir/airlock/scan.template"
} > "$dir/airlock/scan.blood"
cp "$site_dir/airlock/workspace.template" "$dir/workspace.blood"
cp "$site_dir/airlock/build.sh" "$dir/"
rsync -a --delete "$repo_root/pkg/verify/" "$dir/pkg/verify/"
if [ "${1:-}" = stage ]; then exit; fi
(cd "$dir" && sh build.sh compile)
mkdir -p "$site_dir/wasm-bin"
cp "$dir/airlock.wasm" "$site_dir/wasm-bin/airlock.wasm"