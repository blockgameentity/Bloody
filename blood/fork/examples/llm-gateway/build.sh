#!/usr/bin/env bash
# Builds the standalone LLM gateway binary from a Blood repository checkout.
# Usage: ./build.sh [output-path]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${1:-"$here/llm-gateway"}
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
mkdir -p "$work/examples/llm-gateway"
cp "$here/package.blood" "$work/examples/llm-gateway/"
cp -R "$here/src" "$work/examples/llm-gateway/src"
printf 'Workspace { members: ["std", "pkg/**", "examples/llm-gateway"] }\n' > "$work/workspace.blood"
(cd "$work" && BLOOD_STD_STORE=0 "$blood" load --stage-only . && BLOOD_STD_STORE=0 "$blood" --read-only-store build --release llm_gateway.main -o "$out")
