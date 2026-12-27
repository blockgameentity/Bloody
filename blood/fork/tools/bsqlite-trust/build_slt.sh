#!/bin/sh
# Build the standalone C11 sqllogictest runner (zero OpenSSL; loads libsqlite3 via dlopen).
# Usage: tools/bsqlite-trust/build_slt.sh [OUT]  (default: tools/bsqlite-trust/slt_runner)
set -eu

CALL_DIR=$(pwd)
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
OUT=${1:-${OUT:-"$SCRIPT_DIR/slt_runner"}}
case "$OUT" in
    */*) ;;
    *) OUT="./$OUT" ;;
esac
case "$OUT" in
    /*) ;;
    *) OUT="${CALL_DIR%/}/${OUT#./}" ;;
esac

COMPILER="${CC:-${CLANG:-}}"
if [ -z "$COMPILER" ]; then
    for cand in clang-23 clang cc; do
        if command -v "$cand" >/dev/null 2>&1; then
            COMPILER="$cand"
            break
        fi
    done
fi
if [ -z "$COMPILER" ] || ! command -v "$COMPILER" >/dev/null 2>&1; then
    printf 'build_slt.sh: clang-23, clang, or cc is required\n' >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
"$COMPILER" -std=c11 -O2 -Wall -Wextra -Werror \
    -o "$OUT" "$SCRIPT_DIR/slt_runner.c" -ldl
printf 'build_slt.sh: built %s (%s)\n' "$OUT" "$COMPILER"
