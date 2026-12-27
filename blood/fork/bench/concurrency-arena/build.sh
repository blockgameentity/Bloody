#!/bin/sh
# Builds the standalone concurrency-arena binary from a Blood repository checkout.
# Usage: ./build.sh [output-path]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${1:-"$here/concurrency-arena"}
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
cleanup_work() { rm -rf "$work"; }
trap cleanup_work EXIT
trap 'cleanup_work; trap - EXIT; exit 130' INT
trap 'cleanup_work; trap - EXIT; exit 143' TERM
cp -R "$repo/std" "$work/std"
cp -R "$repo/pkg" "$work/pkg"
mkdir -p "$work/bench"
cp -R "$here" "$work/bench/concurrency-arena"
rm -rf "$work/bench/concurrency-arena/concurrency-arena" "$work/bench/concurrency-arena/out"
printf 'Workspace { members: ["std", "pkg/**", "bench/concurrency-arena"] }\n' > "$work/workspace.blood"
(cd "$work" && BLOOD_STD_STORE=0 "$blood" load --stage-only . && BLOOD_STD_STORE=0 "$blood" --read-only-store build --release bench.conc.main -o "$out")
