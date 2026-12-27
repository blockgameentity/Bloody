#!/bin/sh
# tools/prof/prof.sh — run a Linux command under libcnt.so, libprof.so or strace.
#
#   tools/prof/prof.sh cnt [--out FILE] [--json] -- <cmd...>
#   tools/prof/prof.sh top [--us N] [--top N] [--obj SUBSTR] [--bin PATH] [--out FILE] -- <cmd...>
#   tools/prof/prof.sh strace [--out FILE] -- <cmd...>
#
# Auto-builds libcnt.so and libprof.so into ${PROF_DIR:-<repo-root>/target/prof} when missing
# or older than the matching C source. Preserves any existing LD_PRELOAD entries.
set -eu

# Clear LD_PRELOAD while running helper commands (uname, find, build.sh) so
# caller-supplied preload libraries do not affect wrapper output or builds.
orig_preload=${LD_PRELOAD:-}
unset LD_PRELOAD

usage() {
    awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"
}

die() {
    printf 'prof.sh: %s\n' "$1" >&2
    exit 2
}

require_value() {
    if [ "$2" -lt 2 ]; then
        die "$1 requires an argument"
    fi
}

require_linux() {
    os=$(uname -s)
    if [ "$os" != "Linux" ]; then
        printf 'prof.sh: Linux is required (detected %s)\n' "$os" >&2
        exit 1
    fi
}

is_newer() {
    [ -n "$(find "$1" -prune -newer "$2" 2>/dev/null)" ]
}

ensure_lib() {
    lib_name=$1
    src_name=$2
    prof_dir=${PROF_DIR:-${root}/target/prof}
    mkdir -p -- "$prof_dir"
    prof_dir=$(CDPATH='' cd -- "$prof_dir" && pwd)
    lib_path="${prof_dir}/${lib_name}"
    src_path="${script_dir}/${src_name}"
    if [ ! -f "$lib_path" ] \
        || is_newer "$src_path" "$lib_path" \
        || is_newer "${script_dir}/build.sh" "$lib_path"; then
        sh "${script_dir}/build.sh" "$prof_dir" >&2
    fi
}

prepend_preload() {
    if [ -n "$orig_preload" ]; then
        LD_PRELOAD="$1:$orig_preload"
    else
        LD_PRELOAD="$1"
    fi
    export LD_PRELOAD
}

if [ "$#" -eq 0 ]; then
    usage >&2
    exit 2
fi

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH='' cd -- "$script_dir/../.." && pwd)
cmd=$1
shift

case "$cmd" in
    -h | --help)
        usage
        exit 0
        ;;
    cnt)
        out=""
        json=0
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --) shift; break ;;
                --out)
                    require_value "$1" "$#"
                    [ -n "$2" ] || die "--out requires a non-empty path"
                    out=$2
                    shift 2
                    ;;
                --out=*)
                    out=${1#--out=}
                    [ -n "$out" ] || die "--out requires a non-empty path"
                    shift
                    ;;
                --json)
                    json=1
                    shift
                    ;;
                -h | --help)
                    usage
                    exit 0
                    ;;
                -*)
                    die "cnt: unknown option: $1"
                    ;;
                *)
                    break
                    ;;
            esac
        done
        [ "$#" -gt 0 ] || die "cnt: missing command after --"
        require_linux
        ensure_lib libcnt.so cnt_auto.c
        if [ -n "$out" ]; then
            CNT_OUT=$out
            export CNT_OUT
        fi
        if [ "$json" -eq 1 ]; then
            CNT_FORMAT=json
            export CNT_FORMAT
        fi
        prepend_preload "$lib_path"
        exec "$@"
        ;;
    top)
        us=""
        top=""
        obj=""
        bin=""
        out=""
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --) shift; break ;;
                --us)
                    require_value "$1" "$#"
                    us=$2
                    shift 2
                    ;;
                --us=*)
                    us=${1#--us=}
                    shift
                    ;;
                --top)
                    require_value "$1" "$#"
                    top=$2
                    shift 2
                    ;;
                --top=*)
                    top=${1#--top=}
                    shift
                    ;;
                --obj)
                    require_value "$1" "$#"
                    obj=$2
                    shift 2
                    ;;
                --obj=*)
                    obj=${1#--obj=}
                    shift
                    ;;
                --bin)
                    require_value "$1" "$#"
                    bin=$2
                    shift 2
                    ;;
                --bin=*)
                    bin=${1#--bin=}
                    shift
                    ;;
                --out)
                    require_value "$1" "$#"
                    [ -n "$2" ] || die "--out requires a non-empty path"
                    out=$2
                    shift 2
                    ;;
                --out=*)
                    out=${1#--out=}
                    [ -n "$out" ] || die "--out requires a non-empty path"
                    shift
                    ;;
                -h | --help)
                    usage
                    exit 0
                    ;;
                -*)
                    die "top: unknown option: $1"
                    ;;
                *)
                    break
                    ;;
            esac
        done
        [ "$#" -gt 0 ] || die "top: missing command after --"
        require_linux
        ensure_lib libprof.so prof_auto.c
        if [ -n "$us" ]; then
            PROF_US=$us
            export PROF_US
        fi
        if [ -n "$top" ]; then
            PROF_TOP=$top
            export PROF_TOP
        fi
        if [ -n "$obj" ]; then
            PROF_OBJ=$obj
            export PROF_OBJ
        fi
        if [ -n "$bin" ]; then
            PROF_BIN=$bin
            export PROF_BIN
        fi
        if [ -n "$out" ]; then
            PROF_OUT=$out
            export PROF_OUT
        fi
        prepend_preload "$lib_path"
        exec "$@"
        ;;
    strace)
        out=""
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --) shift; break ;;
                --out)
                    require_value "$1" "$#"
                    [ -n "$2" ] || die "--out requires a non-empty path"
                    out=$2
                    shift 2
                    ;;
                --out=*)
                    out=${1#--out=}
                    [ -n "$out" ] || die "--out requires a non-empty path"
                    shift
                    ;;
                -h | --help)
                    usage
                    exit 0
                    ;;
                -*)
                    die "strace: unknown option: $1"
                    ;;
                *)
                    break
                    ;;
            esac
        done
        [ "$#" -gt 0 ] || die "strace: missing command after --"
        require_linux
        command -v strace >/dev/null 2>&1 || die "strace not found in PATH"
        if [ -n "$orig_preload" ] && [ -n "$out" ]; then
            exec strace -E "LD_PRELOAD=$orig_preload" -f -c -o "$out" -- "$@"
        elif [ -n "$orig_preload" ]; then
            exec strace -E "LD_PRELOAD=$orig_preload" -f -c -- "$@"
        elif [ -n "$out" ]; then
            exec strace -f -c -o "$out" -- "$@"
        fi
        exec strace -f -c -- "$@"
        ;;
    *)
        die "unknown subcommand: $cmd"
        ;;
esac
