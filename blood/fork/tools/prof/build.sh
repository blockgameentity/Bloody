#!/bin/sh
# tools/prof/build.sh — build libcnt.so and libprof.so for Linux LD_PRELOAD profiling.
#
#   tools/prof/build.sh [OUT_DIR]
#
# OUT_DIR defaults to <repo-root>/target/prof.
# CC defaults to clang-23, then clang, then cc.
set -eu

usage() {
    awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"
}

if [ "$#" -gt 0 ]; then
    case "$1" in
        -h | --help)
            usage
            exit 0
            ;;
        -*)
            printf 'build.sh: unknown option: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
fi

if [ "$#" -gt 1 ]; then
    printf 'build.sh: expected at most one argument (OUT_DIR)\n' >&2
    usage >&2
    exit 2
fi

os=$(uname -s)
if [ "$os" != "Linux" ]; then
    printf 'build.sh: Linux is required (detected %s); build these helpers on a Linux host\n' "$os" >&2
    exit 1
fi

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH='' cd -- "$script_dir/../.." && pwd)
out_dir=${1:-${root}/target/prof}

if [ -n "${CC:-}" ]; then
    cc=$CC
elif command -v clang-23 >/dev/null 2>&1; then
    cc=clang-23
elif command -v clang >/dev/null 2>&1; then
    cc=clang
elif command -v cc >/dev/null 2>&1; then
    cc=cc
else
    printf 'build.sh: no C compiler found (tried clang-23, clang, cc; set CC)\n' >&2
    exit 1
fi

if ! command -v "$cc" >/dev/null 2>&1; then
    printf 'build.sh: compiler not found: %s\n' "$cc" >&2
    exit 1
fi

mkdir -p -- "$out_dir"
out_dir=$(CDPATH='' cd -- "$out_dir" && pwd)

cnt_tmp="${out_dir}/libcnt.so.tmp.$$"
prof_tmp="${out_dir}/libprof.so.tmp.$$"
trap 'rm -f -- "$cnt_tmp" "$prof_tmp"' EXIT HUP INT TERM

"$cc" -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC -fno-builtin \
    -o "$cnt_tmp" "$script_dir/cnt_auto.c" -ldl
mv -f -- "$cnt_tmp" "${out_dir}/libcnt.so"

"$cc" -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC \
    -o "$prof_tmp" "$script_dir/prof_auto.c" -ldl
mv -f -- "$prof_tmp" "${out_dir}/libprof.so"

printf 'built %s/libcnt.so and %s/libprof.so (%s)\n' "$out_dir" "$out_dir" "$cc"
