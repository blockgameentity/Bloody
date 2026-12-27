#!/bin/sh
# Build libblood_grammar shared library from pkg/grammar.
# Usage: pkg/grammar/build.sh [-o PATH] [--db DIR] [--emit-header PATH]
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname "$0")" && pwd)
ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd)
BLOOD=${BLOOD:-blood}
BLOOD_CPU=${BLOOD_CPU:-}
DB=${DB:-}
HEADER=${HEADER:-}
OS=$(uname -s)

if [ "$OS" = "Darwin" ]; then
    OUT=${OUT:-"$ROOT/target/libblood_grammar.dylib"}
else
    OUT=${OUT:-"$ROOT/target/libblood_grammar.so"}
fi

while [ "$#" -gt 0 ]; do
    case "$1" in
        -o|--out) OUT=$2; shift 2 ;;
        --db) DB=$2; shift 2 ;;
        --emit-header) HEADER=$2; shift 2 ;;
        -h|--help)
            sed -n '2,3s/^# //p' "$0"
            exit 0
            ;;
        *)
            echo "build.sh: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$(dirname "$OUT")"

TMP_DB=
if [ -z "$DB" ]; then
    TMP_DB=$(mktemp -d "${TMPDIR:-/tmp}/blood-grammar-db.XXXXXX")
    DB=$TMP_DB
    trap 'rm -rf "$TMP_DB"' EXIT INT TERM
fi

cd "$ROOT"
if [ -n "$HEADER" ]; then
    BLOOD_CPU="$BLOOD_CPU" "$BLOOD" --db "$DB" build --cdylib --release --emit-header "$HEADER" grammar -o "$OUT"
else
    BLOOD_CPU="$BLOOD_CPU" "$BLOOD" --db "$DB" build --cdylib --release grammar -o "$OUT"
fi
