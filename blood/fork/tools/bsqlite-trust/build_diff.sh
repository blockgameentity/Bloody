#!/bin/sh
# Build the standalone C11 differential fuzzer and ddmin shrinker for bsqlite.
# Usage: tools/bsqlite-trust/build_diff.sh [-o|--out OUT] [--] [OUT]
#   Default OUT: target/bsqlite-trust/diff_fuzz
set -eu
unset CDPATH

CALL_DIR=$(pwd)
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)

OUT=${OUT:-}
OUT_SET=0

abs_path() {
    case "$1" in
        "") printf '' ;;
        /*) printf '%s' "$1" ;;
        *)  printf '%s/%s' "${CALL_DIR%/}" "${1#./}" ;;
    esac
}

set_out() {
    if [ -z "$1" ]; then
        printf 'build_diff.sh: output path must not be empty\n' >&2
        exit 2
    fi
    if [ "$OUT_SET" -ne 0 ]; then
        printf 'build_diff.sh: output path specified more than once: %s\n' "$1" >&2
        exit 2
    fi
    OUT=$1
    OUT_SET=1
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --)
            shift
            break
            ;;
        -o|--out)
            if [ "$#" -lt 2 ]; then
                printf 'build_diff.sh: option %s requires an argument\n' "$1" >&2
                exit 2
            fi
            set_out "$2"
            shift 2
            ;;
        -h|--help)
            awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' < "$0"
            exit 0
            ;;
        -*)
            printf 'build_diff.sh: unknown option: %s\n' "$1" >&2
            exit 2
            ;;
        *)
            set_out "$1"
            shift
            ;;
    esac
done

while [ "$#" -gt 0 ]; do
    set_out "$1"
    shift
done

if [ -z "$OUT" ]; then
    OUT="$ROOT/target/bsqlite-trust/diff_fuzz"
fi
OUT=$(abs_path "$OUT")

if [ "${CC+set}" = "set" ] && [ -n "$CC" ]; then
    COMPILER=$CC
    if ! command -v -- "$COMPILER" >/dev/null 2>&1; then
        printf 'build_diff.sh: compiler not found: %s\n' "$COMPILER" >&2
        exit 1
    fi
else
    COMPILER=''
    for cand in clang-23 clang cc; do
        if command -v -- "$cand" >/dev/null 2>&1; then
            COMPILER=$cand
            break
        fi
    done
    if [ -z "$COMPILER" ]; then
        printf 'build_diff.sh: clang-23, clang, or cc is required\n' >&2
        exit 1
    fi
fi

mkdir -p -- "$(dirname -- "$OUT")"
"$COMPILER" -O2 -std=c11 -Wall -Wextra -Werror -pthread \
    "$SCRIPT_DIR/diff_fuzz.c" -ldl -lm -o "$OUT"
printf 'build_diff.sh: built %s (%s)\n' "$OUT" "$COMPILER"
