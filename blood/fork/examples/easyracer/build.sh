#!/usr/bin/env bash
# Builds the standalone EasyRacer client binary from a Blood repository checkout.
# Usage: ./build.sh [output-path]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${1:-"$here/easyracer"}
case "$out" in
    /*) ;;
    *) out="$(pwd)/$out" ;;
esac
blood=${BLOOD:-blood}
case "$blood" in
    /*) ;;
    */*) blood="$(pwd)/$blood" ;;
esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$repo/std" "$work/std"
cp -R "$repo/pkg" "$work/pkg"
mkdir -p "$work/examples/easyracer"
cp "$here/package.blood" "$work/examples/easyracer/"
cp -R "$here/src" "$work/examples/easyracer/src"
printf 'Workspace { members: ["std", "pkg/**", "examples/easyracer"] }\n' > "$work/workspace.blood"
(cd "$work" && BLOOD_STD_STORE=0 "$blood" load --stage-only . && BLOOD_STD_STORE=0 "$blood" --read-only-store build --release easyracer.main -o "$out")
