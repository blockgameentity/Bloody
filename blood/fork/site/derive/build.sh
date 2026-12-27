#!/bin/sh
# Run stage or full build from site/ (or any directory); run compile from the staged directory.
# The examples use the nested Star.SoA API.
set -eu
if [ "${1:-}" = compile ]; then
    blood="${BLOOD:-blood}"
    export BLOOD_STD_STORE=0
    if [ ! -d .blood ]; then "$blood" load --stage-only .; fi
    "$blood" check derive
    "$blood" test derive
    "$blood" build derived --cdylib --target wasm32-unknown-unknown -o derived.wasm
    exit
fi

site_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
repo_root=$(CDPATH='' cd -- "$site_dir/.." && pwd)
dir="$site_dir/dist/derive-build"
rev=${REV:-HEAD}
mkdir -p "$dir/derive"
if ! git -C "$repo_root" archive -- "$rev" std pkg/verify pkg/html pkg/schedule pkg/tls pkg/http ':!pkg/http/h3' > "$dir/source.tar"; then
    rm -f "$dir/source.tar"
    exit 1
fi
rm -rf "$dir/std" "$dir/pkg"
tar -xf "$dir/source.tar" -C "$dir"
rm "$dir/source.tar"
cp "$site_dir"/derive/*.blood "$site_dir/Refinements.blood" "$dir/derive/"
cp "$site_dir/derive/build.sh" "$dir/"
cp "$site_dir/derive/workspace.template" "$dir/workspace.blood"
cp "$site_dir/derive/package.template" "$dir/derive/package.blood"
if [ "${1:-}" = stage ]; then exit; fi
(cd "$dir" && sh build.sh compile)
mkdir -p "$site_dir/wasm-bin"
cp "$dir/derived.wasm" "$site_dir/wasm-bin/derived.wasm"