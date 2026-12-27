#!/bin/sh
# Run real-driver compatibility checks and nm -u symbol audits against the
# pkg/bsqlite/compat drop-in libsqlite3 shared library.
#
# Usage: tools/bsqlite-trust/run_drivers.sh [options]
#   --repo DIR        Repository root (default: two levels above this script)
#   --lib PATH        Path to libsqlite3 shared library (stages a temp prefix if --prefix omitted)
#   --prefix DIR      Installed prefix containing lib/, include/, and lib/pkgconfig/sqlite3.pc
#   --blood PATH      Blood compiler binary used when building (default: $BLOOD or blood)
#   --out DIR         Output directory for per-driver logs and summary.json
#   --drivers LIST    Comma-separated drivers or "all" (default: all)
#                     Valid: c,python,python-stdlib,rusqlite,go-sqlite3,bun,better-sqlite3
#   --skip-build      Do not run pkg/bsqlite/compat/build.sh (requires existing --prefix or --lib)
#   --dry-run         Print planned configuration and drivers, then exit 0
#   -h, --help        Show this help text and exit 0
#
# Exit status:
#   0  All required drivers passed (or were skipped / advisory-fail only)
#   1  One or more required drivers failed (or runtime build failure)
#   2  Invalid command-line usage
set -eu
unset CDPATH

CALL_DIR=$(pwd)
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
DEFAULT_REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
OS=$(uname -s)
ARCH=$(uname -m)

ALL_DRIVERS="c python python-stdlib rusqlite go-sqlite3 bun better-sqlite3"

REPO="$DEFAULT_REPO"
LIB_PATH=""
PREFIX=""
BLOOD_BIN="${BLOOD:-}"
OUT_DIR=""
DRIVERS_ARG="all"
SKIP_BUILD=0
DRY_RUN=0

usage() {
    awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' < "$0"
}

abs_path() {
    case "$1" in
        "") printf '' ;;
        /*) printf '%s' "$1" ;;
        *)  printf '%s/%s' "${CALL_DIR%/}" "${1#./}" ;;
    esac
}

strip_trailing_slash() {
    p=$1
    while [ "$p" != "/" ]; do
        case "$p" in
            */) p=${p%/} ;;
            *)  break ;;
        esac
    done
    printf '%s' "$p"
}

need_arg() {
    if [ "$1" -lt 2 ]; then
        printf 'run_drivers.sh: option %s requires an argument\n' "$2" >&2
        exit 2
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --repo)        need_arg "$#" "$1"; REPO=$2; shift 2 ;;
        --repo=*)      REPO=${1#--repo=}; shift ;;
        --lib)         need_arg "$#" "$1"; LIB_PATH=$2; shift 2 ;;
        --lib=*)       LIB_PATH=${1#--lib=}; shift ;;
        --prefix)      need_arg "$#" "$1"; PREFIX=$2; shift 2 ;;
        --prefix=*)    PREFIX=${1#--prefix=}; shift ;;
        --blood)       need_arg "$#" "$1"; BLOOD_BIN=$2; shift 2 ;;
        --blood=*)     BLOOD_BIN=${1#--blood=}; shift ;;
        --out)         need_arg "$#" "$1"; OUT_DIR=$2; shift 2 ;;
        --out=*)       OUT_DIR=${1#--out=}; shift ;;
        --drivers)     need_arg "$#" "$1"; DRIVERS_ARG=$2; shift 2 ;;
        --drivers=*)   DRIVERS_ARG=${1#--drivers=}; shift ;;
        --skip-build)  SKIP_BUILD=1; shift ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        --)
            shift
            if [ "$#" -gt 0 ]; then
                printf 'run_drivers.sh: unexpected argument: %s\n' "$1" >&2
                exit 2
            fi
            ;;
        -*)
            printf 'run_drivers.sh: unknown option: %s\n' "$1" >&2
            exit 2
            ;;
        *)
            printf 'run_drivers.sh: unexpected argument: %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

if [ -z "$REPO" ]; then
    printf 'run_drivers.sh: --repo must not be empty\n' >&2
    exit 2
fi
REPO=$(strip_trailing_slash "$(abs_path "$REPO")")
[ -n "$LIB_PATH" ] && LIB_PATH=$(abs_path "$LIB_PATH")
if [ -n "$PREFIX" ]; then
    PREFIX=$(strip_trailing_slash "$(abs_path "$PREFIX")")
fi
if [ -z "$OUT_DIR" ]; then
    OUT_DIR="$REPO/target/bsqlite-drivers"
else
    OUT_DIR=$(strip_trailing_slash "$(abs_path "$OUT_DIR")")
fi
if [ -n "$BLOOD_BIN" ]; then
    case "$BLOOD_BIN" in
        /*) ;;
        */*) BLOOD_BIN=$(abs_path "$BLOOD_BIN") ;;
    esac
elif command -v blood >/dev/null 2>&1; then
    BLOOD_BIN=$(command -v blood)
fi

if [ "$OS" = "Darwin" ]; then
    LIB_NAME="libsqlite3.0.dylib"
    LIB_LINK="libsqlite3.dylib"
    LIBS_PRIVATE="-lpthread -lm"
    PRELOAD_VAR="DYLD_INSERT_LIBRARIES"
else
    LIB_NAME="libsqlite3.so.0"
    LIB_LINK="libsqlite3.so"
    LIBS_PRIVATE="-lpthread -ldl -lm"
    PRELOAD_VAR="LD_PRELOAD"
fi

# Validate and normalize driver list (preserving order, deduplicating).
if [ -z "$DRIVERS_ARG" ]; then
    printf 'run_drivers.sh: --drivers must not be empty\n' >&2
    exit 2
fi
SELECTED_DRIVERS=""
add_driver() {
    d=$1
    case " $SELECTED_DRIVERS " in
        *" $d "*) ;;
        *) SELECTED_DRIVERS="${SELECTED_DRIVERS:+$SELECTED_DRIVERS }$d" ;;
    esac
}
old_ifs=$IFS
set -f
IFS=,
for tok in $DRIVERS_ARG; do
    IFS=$old_ifs
    case "$tok" in
        all)
            for d in $ALL_DRIVERS; do
                add_driver "$d"
            done
            ;;
        c|python|python-stdlib|rusqlite|go-sqlite3|bun|better-sqlite3)
            add_driver "$tok"
            ;;
        *)
            set +f
            printf 'run_drivers.sh: unknown driver: %s\n' "$tok" >&2
            printf 'Valid drivers: all,c,python,python-stdlib,rusqlite,go-sqlite3,bun,better-sqlite3\n' >&2
            exit 2
            ;;
    esac
done
IFS=$old_ifs
set +f

if [ "$DRY_RUN" = "1" ]; then
    printf 'suite: bsqlite-drivers\n'
    printf 'os: %s/%s\n' "$OS" "$ARCH"
    printf 'drivers: %s\n' "$SELECTED_DRIVERS"
    printf 'skip_build: %s\n' "$SKIP_BUILD"
    if [ -n "$PREFIX" ]; then
        printf 'prefix: set\n'
    else
        printf 'prefix: temporary\n'
    fi
    if [ -n "$LIB_PATH" ]; then
        printf 'lib: set\n'
    else
        printf 'lib: from-prefix\n'
    fi
    exit 0
fi

if [ ! -d "$REPO/pkg/bsqlite/compat" ]; then
    printf 'run_drivers.sh: invalid --repo (missing pkg/bsqlite/compat): %s\n' "$REPO" >&2
    exit 1
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-drivers.XXXXXX")
WORK=$(strip_trailing_slash "$(abs_path "$WORK")")
cleanup() {
    chmod -R u+w -- "$WORK" 2>/dev/null || true
    rm -rf -- "$WORK"
}
trap cleanup EXIT
trap 'trap - EXIT; cleanup; exit 129' HUP
trap 'trap - EXIT; cleanup; exit 130' INT
trap 'trap - EXIT; cleanup; exit 143' TERM

mkdir -p -- "$OUT_DIR"

# Read expected version identity from pkg/bsqlite/compat/sqlite3.h.
SQLITE_VERSION=$(awk '
    /^#define[[:space:]]+SQLITE_VERSION[[:space:]]+"/ {
        sub(/^[^"]*"/, ""); sub(/".*$/, ""); print; exit
    }
' "$REPO/pkg/bsqlite/compat/sqlite3.h")
SQLITE_VERSION_NUMBER=$(awk '
    /^#define[[:space:]]+SQLITE_VERSION_NUMBER[[:space:]]+/ {
        print $3; exit
    }
' "$REPO/pkg/bsqlite/compat/sqlite3.h")
SQLITE_SOURCE_ID=$(awk '
    /^#define[[:space:]]+SQLITE_SOURCE_ID[[:space:]]+"/ {
        sub(/^[^"]*"/, ""); sub(/".*$/, ""); print; exit
    }
' "$REPO/pkg/bsqlite/compat/sqlite3.h")
if [ -z "$SQLITE_VERSION" ] || [ -z "$SQLITE_VERSION_NUMBER" ] || [ -z "$SQLITE_SOURCE_ID" ]; then
    printf 'run_drivers.sh: failed to read version identity from sqlite3.h\n' >&2
    exit 1
fi

render_pc() {
    pc_prefix=$1
    pc_dest=$2
    PREFIX_RAW="$pc_prefix" VERSION="$SQLITE_VERSION" LIBS_PRIVATE="$LIBS_PRIVATE" awk '
        function pc_escape(s,   i, n, ch, out) {
            out = ""
            n = length(s)
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "\\" || ch == " " || ch == "\t" || ch == "#" || ch == "\047" || ch == "\"") {
                    out = out "\\" ch
                } else if (ch == "$") {
                    out = out "$$"
                } else {
                    out = out ch
                }
            }
            return out
        }
        function subst_once(s,   out, best, best_len, best_rep, k, idx) {
            out = ""
            while (length(s) > 0) {
                best = 0
                for (k = 1; k <= 3; k++) {
                    idx = index(s, pats[k])
                    if (idx > 0 && (best == 0 || idx < best)) {
                        best = idx
                        best_len = length(pats[k])
                        best_rep = reps[k]
                    }
                }
                if (best == 0) {
                    return out s
                }
                out = out substr(s, 1, best - 1) best_rep
                s = substr(s, best + best_len)
            }
            return out
        }
        BEGIN {
            pats[1] = "@PREFIX@";       reps[1] = pc_escape(ENVIRON["PREFIX_RAW"])
            pats[2] = "@VERSION@";      reps[2] = ENVIRON["VERSION"]
            pats[3] = "@LIBS_PRIVATE@"; reps[3] = ENVIRON["LIBS_PRIVATE"]
        }
        { print subst_once($0) }
    ' "$REPO/pkg/bsqlite/compat/sqlite3.pc.in" >"$pc_dest"
}

stage_prefix_from_lib() {
    src_lib=$1
    dst_prefix=$2
    mkdir -p -- "$dst_prefix/lib/pkgconfig" "$dst_prefix/include"
    cp -f -- "$src_lib" "$dst_prefix/lib/$LIB_NAME"
    ln -sf -- "$LIB_NAME" "$dst_prefix/lib/$LIB_LINK"
    cp -f -- "$REPO/pkg/bsqlite/compat/sqlite3.h" "$dst_prefix/include/sqlite3.h"
    cp -f -- "$REPO/pkg/bsqlite/compat/bsqlite_ext.h" "$dst_prefix/include/bsqlite_ext.h"
    render_pc "$dst_prefix" "$dst_prefix/lib/pkgconfig/sqlite3.pc"
}

if [ -n "$LIB_PATH" ] && [ -n "$PREFIX" ]; then
    if [ ! -f "$LIB_PATH" ]; then
        printf 'run_drivers.sh: --lib not found: %s\n' "$LIB_PATH" >&2
        exit 1
    fi
    if [ ! -f "${PREFIX%/}/lib/pkgconfig/sqlite3.pc" ] || [ ! -f "${PREFIX%/}/include/sqlite3.h" ]; then
        printf 'run_drivers.sh: --prefix is missing include/sqlite3.h or lib/pkgconfig/sqlite3.pc\n' >&2
        exit 1
    fi
elif [ -n "$LIB_PATH" ]; then
    if [ ! -f "$LIB_PATH" ]; then
        printf 'run_drivers.sh: --lib not found: %s\n' "$LIB_PATH" >&2
        exit 1
    fi
    PREFIX="$WORK/prefix"
    stage_prefix_from_lib "$LIB_PATH" "$PREFIX"
    LIB_PATH="$PREFIX/lib/$LIB_NAME"
elif [ -n "$PREFIX" ]; then
    if [ ! -f "${PREFIX%/}/lib/$LIB_NAME" ] || [ ! -f "${PREFIX%/}/lib/pkgconfig/sqlite3.pc" ]; then
        if [ "$SKIP_BUILD" = "1" ]; then
            printf 'run_drivers.sh: --skip-build set but --prefix is incomplete: %s\n' "$PREFIX" >&2
            exit 1
        fi
        if [ -z "$BLOOD_BIN" ]; then
            printf 'run_drivers.sh: pass --blood PATH or set BLOOD to build %s\n' "$LIB_NAME" >&2
            exit 1
        fi
        printf 'run_drivers.sh: building prefix into %s\n' "$PREFIX"
        if ! BLOOD="$BLOOD_BIN" sh "$REPO/pkg/bsqlite/compat/build.sh" --prefix "$PREFIX" >"$OUT_DIR/build.log" 2>&1; then
            tail -n 40 "$OUT_DIR/build.log" >&2
            exit 1
        fi
    fi
    LIB_PATH="${PREFIX%/}/lib/$LIB_NAME"
else
    if [ "$SKIP_BUILD" = "1" ]; then
        printf 'run_drivers.sh: --skip-build requires --prefix DIR or --lib PATH\n' >&2
        exit 2
    fi
    if [ -z "$BLOOD_BIN" ]; then
        printf 'run_drivers.sh: pass --blood PATH, --prefix DIR, or --lib PATH\n' >&2
        exit 2
    fi
    PREFIX="$WORK/prefix"
    printf 'run_drivers.sh: building temporary prefix\n'
    if ! BLOOD="$BLOOD_BIN" sh "$REPO/pkg/bsqlite/compat/build.sh" --prefix "$PREFIX" >"$OUT_DIR/build.log" 2>&1; then
        tail -n 40 "$OUT_DIR/build.log" >&2
        exit 1
    fi
    LIB_PATH="${PREFIX%/}/lib/$LIB_NAME"
fi

LIB_DIR="${PREFIX%/}/lib"
INC_DIR="${PREFIX%/}/include"
PC_DIR="$LIB_DIR/pkgconfig"

if [ ! -f "$LIB_PATH" ] || [ ! -f "$INC_DIR/sqlite3.h" ] || [ ! -f "$PC_DIR/sqlite3.pc" ]; then
    printf 'run_drivers.sh: incomplete staged prefix\n' >&2
    exit 1
fi

CC_BIN="${CC:-}"
if [ -z "$CC_BIN" ]; then
    for cand in clang-23 clang gcc cc; do
        if command -v "$cand" >/dev/null 2>&1; then
            CC_BIN=$(command -v "$cand")
            break
        fi
    done
fi

TIMEOUT_BIN=""
if command -v timeout >/dev/null 2>&1; then
    TIMEOUT_BIN=$(command -v timeout)
elif command -v gtimeout >/dev/null 2>&1; then
    TIMEOUT_BIN=$(command -v gtimeout)
fi

run_with_timeout() {
    secs=$1
    shift
    if [ -n "$TIMEOUT_BIN" ]; then
        "$TIMEOUT_BIN" "$secs" "$@"
    else
        "$@"
    fi
}

if ! command -v nm >/dev/null 2>&1; then
    printf 'run_drivers.sh: nm is required for symbol audits\n' >&2
    exit 1
fi

# Collect exported sqlite3_* symbols from LIB_PATH.
: >"$WORK/exported.syms"
nm_rc=0
if [ "$OS" = "Darwin" ]; then
    nm -gU -- "$LIB_PATH" >"$WORK/exported.nm" 2>"$WORK/exported.nm.err" || nm_rc=$?
else
    nm -D --defined-only -- "$LIB_PATH" >"$WORK/exported.nm" 2>"$WORK/exported.nm.err" || nm_rc=$?
fi
if [ "$nm_rc" -ne 0 ]; then
    nm_err=$(head -n 1 "$WORK/exported.nm.err")
    printf 'run_drivers.sh: nm failed on %s (exit %s): %s\n' "$LIB_PATH" "$nm_rc" "${nm_err:-no diagnostic}" >&2
    exit 1
fi
if [ "$OS" = "Darwin" ]; then
    awk '$NF ~ /^_sqlite3_/ { s = $NF; sub(/^_/, "", s); print s }' "$WORK/exported.nm" >"$WORK/exported.raw"
else
    awk 'NF >= 3 { s = $3; sub(/@.*$/, "", s); if (s ~ /^sqlite3_/) print s }' "$WORK/exported.nm" >"$WORK/exported.raw"
fi
sort -u "$WORK/exported.raw" >"$WORK/exported.syms"
EXPORTED_COUNT=$(wc -l <"$WORK/exported.syms" | tr -d ' ')
if [ "$EXPORTED_COUNT" -eq 0 ]; then
    printf 'run_drivers.sh: no exported sqlite3_* symbols found in %s\n' "$LIB_PATH" >&2
    exit 1
fi

# Audit undefined sqlite3_* symbols in a dynamic binary/shared lib (mode=dyn) or object (mode=obj).
audit_symbols() {
    mode=$1
    target=$2
    stem=$3
    : >"$stem.needed"
    : >"$stem.missing"
    if [ ! -e "$target" ]; then
        return 0
    fi
    nm_rc=0
    if [ "$OS" = "Darwin" ]; then
        if [ "$mode" = "obj" ]; then
            nm -u -- "$target" >"$stem.nm" 2>"$stem.nm.err" || nm_rc=$?
        else
            nm -gu -- "$target" >"$stem.nm" 2>"$stem.nm.err" || nm_rc=$?
        fi
    else
        if [ "$mode" = "obj" ]; then
            nm -u -- "$target" >"$stem.nm" 2>"$stem.nm.err" || nm_rc=$?
        else
            nm -Du -- "$target" >"$stem.nm" 2>"$stem.nm.err" || nm_rc=$?
        fi
    fi
    if [ "$nm_rc" -ne 0 ]; then
        nm_err=$(head -n 1 "$stem.nm.err")
        printf 'run_drivers.sh: nm failed on %s (exit %s): %s\n' "$target" "$nm_rc" "${nm_err:-no diagnostic}" >&2
        return 1
    fi
    if [ "$OS" = "Darwin" ]; then
        awk '{ s = $NF; sub(/^_/, "", s); if (s ~ /^sqlite3_/) print s }' "$stem.nm" >"$stem.raw"
    else
        awk '{ s = $NF; sub(/@.*$/, "", s); if (s ~ /^sqlite3_/) print s }' "$stem.nm" >"$stem.raw"
    fi
    sort -u "$stem.raw" >"$stem.needed"
    comm -23 "$stem.needed" "$WORK/exported.syms" >"$stem.missing"
}

# Split pkg-config flag output into one argument per line, honoring backslash escapes without eval.
split_pc_flags() {
    awk '
        {
            s = $0
            n = length(s)
            tok = ""
            in_tok = 0
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "\\" && i < n) {
                    i++
                    tok = tok substr(s, i, 1)
                    in_tok = 1
                } else if (ch == " " || ch == "\t") {
                    if (in_tok) {
                        print tok
                        tok = ""
                        in_tok = 0
                    }
                } else {
                    tok = tok ch
                    in_tok = 1
                }
            }
            if (in_tok) {
                print tok
            }
        }
    '
}

HOST_RAW=$(hostname 2>/dev/null || printf '')
HOST_SHORT=${HOST_RAW%%.*}
USER_RAW=$(id -un 2>/dev/null || printf '')
HOME_RAW=${HOME:-}

sanitize_text() {
    S_HOME="$HOME_RAW" S_HOST="$HOST_RAW" S_HSHORT="$HOST_SHORT" S_USER="$USER_RAW" \
    S_WORK="$WORK" S_PREFIX="$PREFIX" S_REPO="$REPO" S_OUT="$OUT_DIR" \
    S_LIB="$LIB_PATH" S_BLOOD="$BLOOD_BIN" awk '
        function rep(s, pat, sub_s,   out, idx, plen) {
            if (pat == "") return s
            out = ""
            plen = length(pat)
            while ((idx = index(s, pat)) > 0) {
                out = out substr(s, 1, idx - 1) sub_s
                s = substr(s, idx + plen)
            }
            return out s
        }
        function rep_word(s, pat, sub_s,   out, idx, plen, before, after) {
            if (pat == "") return s
            out = ""
            plen = length(pat)
            while ((idx = index(s, pat)) > 0) {
                before = (idx > 1) ? substr(s, idx - 1, 1) : ""
                after = (idx + plen <= length(s)) ? substr(s, idx + plen, 1) : ""
                if ((before == "" || before !~ /[A-Za-z0-9_]/) && (after == "" || after !~ /[A-Za-z0-9_]/)) {
                    out = out substr(s, 1, idx - 1) sub_s
                } else {
                    out = out substr(s, 1, idx + plen - 1)
                }
                s = substr(s, idx + plen)
            }
            return out s
        }
        {
            line = $0
            line = rep(line, ENVIRON["S_LIB"], "<lib>")
            line = rep(line, ENVIRON["S_WORK"], "<work>")
            line = rep(line, ENVIRON["S_PREFIX"], "<prefix>")
            line = rep(line, ENVIRON["S_OUT"], "<out>")
            line = rep(line, ENVIRON["S_REPO"], "<repo>")
            if (ENVIRON["S_BLOOD"] != "" && index(ENVIRON["S_BLOOD"], "/") > 0) {
                line = rep(line, ENVIRON["S_BLOOD"], "<blood>")
            }
            line = rep(line, ENVIRON["S_HOME"], "<home>")
            line = rep(line, ENVIRON["S_HOST"], "<host>")
            if (length(ENVIRON["S_HSHORT"]) >= 4) {
                line = rep_word(line, ENVIRON["S_HSHORT"], "<host>")
            }
            if (length(ENVIRON["S_USER"]) >= 4 && ENVIRON["S_USER"] != "root" && ENVIRON["S_USER"] != "user") {
                line = rep_word(line, ENVIRON["S_USER"], "<user>")
            }
            gsub(/[A-Za-z0-9._-]+\.ts\.net/, "<host>", line)
            gsub(/ses_[0-9A-Za-z][0-9A-Za-z][0-9A-Za-z][0-9A-Za-z][0-9A-Za-z][0-9A-Za-z][0-9A-Za-z][0-9A-Za-z][0-9A-Za-z][0-9A-Za-z]+/, "<session>", line)
            print line
        }
    '
}

json_escape() {
    awk '
        BEGIN { ORS = "" }
        NR > 1 { printf "\\n" }
        {
            n = length($0)
            for (i = 1; i <= n; i++) {
                c = substr($0, i, 1)
                if (c == "\\") printf "\\\\"
                else if (c == "\"") printf "\\\""
                else if (c == "\t") printf "\\t"
                else if (c == "\r") printf "\\r"
                else if (c < " ") printf " "
                else printf "%s", c
            }
        }
    '
}

RESULTS_DIR="$WORK/results"
mkdir -p -- "$RESULTS_DIR"
REQUIRED_FAIL=0

record_result() {
    r_name=$1
    r_status=$2
    r_reason=$3
    r_elapsed=$4
    r_log=$5
    r_needed=$6
    r_missing_file=$7
    r_metrics_json=$8

    r_reason_clean=$(printf '%s' "$r_reason" | tr '\r\n' '  ' | sanitize_text)
    r_reason_esc=$(printf '%s' "$r_reason_clean" | json_escape)
    r_log_esc=$(printf '%s' "$r_log" | json_escape)

    if [ -n "$r_missing_file" ] && [ -s "$r_missing_file" ]; then
        r_missing_json=$(awk '
            BEGIN { printf "[" }
            NR > 1 { printf ", " }
            {
                gsub(/\\/, "\\\\"); gsub(/"/, "\\\"")
                printf "\"%s\"", $0
            }
            END { printf "]" }
        ' "$r_missing_file")
        r_missing_count=$(wc -l <"$r_missing_file" | tr -d ' ')
    else
        r_missing_json="[]"
        r_missing_count=0
    fi

    printf '    {\n      "name": "%s",\n      "status": "%s",\n      "reason": "%s",\n      "elapsed_s": %s,\n      "log_file": "%s",\n      "needed_symbols": %s,\n      "missing_symbol_count": %s,\n      "missing_symbols": %s,\n      "metrics": %s\n    }' \
        "$r_name" "$r_status" "$r_reason_esc" "$r_elapsed" "$r_log_esc" \
        "$r_needed" "$r_missing_count" "$r_missing_json" "$r_metrics_json" \
        >"$RESULTS_DIR/$r_name.json"
    if [ "$r_status" = "fail" ]; then
        REQUIRED_FAIL=1
    fi
    printf '  %-15s %-13s %3ss  needed=%-3s missing=%-2s  %s\n' \
        "$r_name" "$r_status" "$r_elapsed" "$r_needed" "$r_missing_count" "$r_reason_clean"
}

# ---------------------------------------------------------------------------
# Driver 1: c (C99 + pkg-config)
# ---------------------------------------------------------------------------
run_c() {
    t0=$(date +%s)
    log="c.log"
    logp="$OUT_DIR/$log"
    : >"$logp"

    if [ -z "$CC_BIN" ]; then
        record_result "c" "skipped" "no C compiler found" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    if ! command -v pkg-config >/dev/null 2>&1; then
        record_result "c" "skipped" "pkg-config not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi

    if ! PKG_CONFIG_PATH="$PC_DIR" pkg-config --validate sqlite3 >>"$logp" 2>&1; then
        record_result "c" "fail" "pkg-config --validate sqlite3 failed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    pc_ver=$(PKG_CONFIG_PATH="$PC_DIR" pkg-config --modversion sqlite3 2>>"$logp" || true)
    pc_flags=$(PKG_CONFIG_PATH="$PC_DIR" pkg-config --cflags --libs sqlite3 2>>"$logp" || true)
    printf 'pkg-config --modversion: %s\n' "$pc_ver" >>"$logp"
    printf 'pkg-config --cflags --libs: %s\n' "$pc_flags" >>"$logp"
    if [ "$pc_ver" != "$SQLITE_VERSION" ]; then
        record_result "c" "fail" "pkg-config version $pc_ver != $SQLITE_VERSION" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi

    cat >"$WORK/c_driver.c" <<'CSRC'
#include <sqlite3.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;

#define CHK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); \
        return 1; \
    } \
} while (0)

#define CHK_INT(got, want) do { \
    int _g = (int)(got); \
    int _w = (int)(want); \
    g_checks++; \
    if (_g != _w) { \
        fprintf(stderr, "FAIL line %d: %s == %d, want %d\n", __LINE__, #got, _g, _w); \
        return 1; \
    } \
} while (0)

static void dummy_udf(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    (void)ctx; (void)argc; (void)argv;
}

int main(int argc, char **argv) {
    sqlite3 *db = NULL;
    sqlite3 *db2 = NULL;
    sqlite3_stmt *s1 = NULL;
    sqlite3_stmt *s2 = NULL;
    sqlite3_stmt *ins = NULL;
    char *errmsg = NULL;
    const char *wal_path = (argc > 1) ? argv[1] : ":memory:";
    const char *want_ver = (argc > 2) ? argv[2] : SQLITE_VERSION;
    const char *want_sid = (argc > 3) ? argv[3] : SQLITE_SOURCE_ID;
    int want_num = (argc > 4) ? atoi(argv[4]) : SQLITE_VERSION_NUMBER;

    /* 1. Version & sourceid identity */
    CHK(strcmp(sqlite3_libversion(), want_ver) == 0);
    CHK(strcmp(sqlite3_libversion(), SQLITE_VERSION) == 0);
    CHK_INT(sqlite3_libversion_number(), want_num);
    CHK_INT(sqlite3_libversion_number(), SQLITE_VERSION_NUMBER);
    CHK(strcmp(sqlite3_sourceid(), want_sid) == 0);
    CHK(strcmp(sqlite3_sourceid(), SQLITE_SOURCE_ID) == 0);

    /* 2. Open, extended result codes, CRUD, NULL/""/X'' */
    CHK_INT(sqlite3_open_v2(":memory:", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, NULL), SQLITE_OK);
    CHK(db != NULL);
    CHK_INT(sqlite3_extended_result_codes(db, 1), SQLITE_OK);
    CHK_INT(sqlite3_get_autocommit(db), 1);
    CHK_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    CHK_INT(sqlite3_exec(db,
        "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT UNIQUE, raw BLOB, score REAL);",
        NULL, NULL, &errmsg), SQLITE_OK);
    sqlite3_free(errmsg);
    errmsg = NULL;

    CHK_INT(sqlite3_prepare_v2(db, "INSERT INTO items(name, raw, score) VALUES(:a, @b, $c)", -1, &s1, NULL), SQLITE_OK);
    CHK_INT(sqlite3_stmt_readonly(s1), 0);
    CHK_INT(sqlite3_stmt_busy(s1), 0);
    CHK_INT(sqlite3_bind_parameter_count(s1), 3);
    CHK_INT(sqlite3_bind_parameter_index(s1, ":a"), 1);
    CHK_INT(sqlite3_bind_parameter_index(s1, "@b"), 2);
    CHK_INT(sqlite3_bind_parameter_index(s1, "$c"), 3);
    CHK(strcmp(sqlite3_bind_parameter_name(s1, 1), ":a") == 0);
    CHK(strcmp(sqlite3_bind_parameter_name(s1, 2), "@b") == 0);
    CHK(strcmp(sqlite3_bind_parameter_name(s1, 3), "$c") == 0);

    /* Row 1: empty string, empty blob, NULL */
    CHK_INT(sqlite3_bind_text(s1, 1, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHK_INT(sqlite3_bind_blob(s1, 2, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHK_INT(sqlite3_bind_null(s1, 3), SQLITE_OK);
    CHK_INT(sqlite3_step(s1), SQLITE_DONE);
    CHK_INT(sqlite3_changes(db), 1);
    CHK(sqlite3_last_insert_rowid(db) == 1);
    CHK_INT(sqlite3_stmt_busy(s1), 0);

    /* Row 2: NULL name, binary blob, float */
    CHK_INT(sqlite3_reset(s1), SQLITE_OK);
    CHK_INT(sqlite3_clear_bindings(s1), SQLITE_OK);
    CHK_INT(sqlite3_bind_null(s1, 1), SQLITE_OK);
    CHK_INT(sqlite3_bind_blob(s1, 2, "\x00\x01\xff", 3, SQLITE_TRANSIENT), SQLITE_OK);
    CHK_INT(sqlite3_bind_double(s1, 3, 2.5), SQLITE_OK);
    CHK_INT(sqlite3_step(s1), SQLITE_DONE);
    CHK(sqlite3_last_insert_rowid(db) == 2);
    CHK_INT(sqlite3_finalize(s1), SQLITE_OK);
    s1 = NULL;

    /* Duplicate named parameter reuse */
    CHK_INT(sqlite3_prepare_v2(db, "SELECT :x || '-' || :x", -1, &s1, NULL), SQLITE_OK);
    CHK_INT(sqlite3_bind_parameter_count(s1), 1);
    CHK_INT(sqlite3_bind_text(s1, sqlite3_bind_parameter_index(s1, ":x"), "ok", -1, SQLITE_STATIC), SQLITE_OK);
    {
        char *exp = sqlite3_expanded_sql(s1);
        CHK(exp != NULL);
        CHK(strstr(exp, "'ok'") != NULL);
        sqlite3_free(exp);
    }
    CHK_INT(sqlite3_step(s1), SQLITE_ROW);
    CHK(strcmp((const char *)sqlite3_column_text(s1, 0), "ok-ok") == 0);
    CHK_INT(sqlite3_finalize(s1), SQLITE_OK);
    s1 = NULL;

    /* Inspect NULL, "", X'', decltype, readonly, busy */
    CHK_INT(sqlite3_prepare_v2(db, "SELECT id, name, raw, score, id + 1 FROM items ORDER BY id", -1, &s1, NULL), SQLITE_OK);
    CHK_INT(sqlite3_stmt_readonly(s1), 1);
    CHK_INT(sqlite3_stmt_busy(s1), 0);
    CHK(sqlite3_column_decltype(s1, 0) != NULL && strcmp(sqlite3_column_decltype(s1, 0), "INTEGER") == 0);
    CHK(sqlite3_column_decltype(s1, 1) != NULL && strcmp(sqlite3_column_decltype(s1, 1), "TEXT") == 0);
    CHK(sqlite3_column_decltype(s1, 2) != NULL && strcmp(sqlite3_column_decltype(s1, 2), "BLOB") == 0);
    CHK(sqlite3_column_decltype(s1, 3) != NULL && strcmp(sqlite3_column_decltype(s1, 3), "REAL") == 0);
    CHK(sqlite3_column_decltype(s1, 4) == NULL);

    CHK_INT(sqlite3_step(s1), SQLITE_ROW);
    CHK_INT(sqlite3_stmt_busy(s1), 1);
    CHK_INT(sqlite3_column_type(s1, 1), SQLITE_TEXT);
    CHK_INT(sqlite3_column_bytes(s1, 1), 0);
    CHK(sqlite3_column_text(s1, 1) != NULL);
    CHK_INT(sqlite3_column_text(s1, 1)[0], '\0');
    CHK_INT(sqlite3_column_type(s1, 2), SQLITE_BLOB);
    CHK_INT(sqlite3_column_bytes(s1, 2), 0);
    CHK_INT(sqlite3_column_type(s1, 3), SQLITE_NULL);
    CHK_INT(sqlite3_step(s1), SQLITE_ROW);
    CHK_INT(sqlite3_column_type(s1, 1), SQLITE_NULL);
    CHK_INT(sqlite3_column_type(s1, 2), SQLITE_BLOB);
    CHK_INT(sqlite3_column_bytes(s1, 2), 3);
    CHK(memcmp(sqlite3_column_blob(s1, 2), "\x00\x01\xff", 3) == 0);
    CHK(sqlite3_column_double(s1, 3) == 2.5);
    CHK_INT(sqlite3_step(s1), SQLITE_DONE);
    CHK_INT(sqlite3_stmt_busy(s1), 0);
    CHK_INT(sqlite3_finalize(s1), SQLITE_OK);
    s1 = NULL;

    /* 3. Extended SQLITE_CONSTRAINT_UNIQUE (2067) */
    CHK_INT(sqlite3_prepare_v2(db, "INSERT INTO items(name) VALUES('')", -1, &s1, NULL), SQLITE_OK);
    CHK_INT(sqlite3_step(s1), SQLITE_CONSTRAINT_UNIQUE);
    CHK_INT(sqlite3_extended_errcode(db), 2067);
    CHK_INT(sqlite3_errcode(db), SQLITE_CONSTRAINT_UNIQUE);
    /* SQLite returns the last failed evaluation's error code from finalize(). */
    CHK_INT(sqlite3_finalize(s1), SQLITE_CONSTRAINT_UNIQUE);
    s1 = NULL;

    /* 4. Concurrent active statements: nested SELECT + interleaved INSERT on one sqlite3* */
    CHK_INT(sqlite3_exec(db,
        "CREATE TABLE src(k INTEGER PRIMARY KEY, v TEXT);"
        "CREATE TABLE dst(k INTEGER PRIMARY KEY, v TEXT);"
        "INSERT INTO src VALUES(1, 'one'), (2, 'two'), (3, 'three');",
        NULL, NULL, &errmsg), SQLITE_OK);
    CHK_INT(sqlite3_prepare_v2(db, "SELECT k, v FROM src ORDER BY k", -1, &s1, NULL), SQLITE_OK);
    CHK_INT(sqlite3_prepare_v2(db, "SELECT v FROM src WHERE k = ?1", -1, &s2, NULL), SQLITE_OK);
    CHK_INT(sqlite3_prepare_v2(db, "INSERT INTO dst(k, v) VALUES(?1, ?2)", -1, &ins, NULL), SQLITE_OK);
    {
        int seen = 0;
        int rc;
        while ((rc = sqlite3_step(s1)) == SQLITE_ROW) {
            int k = sqlite3_column_int(s1, 0);
            const char *v = (const char *)sqlite3_column_text(s1, 1);
            CHK(v != NULL);
            CHK_INT(sqlite3_bind_int(s2, 1, k), SQLITE_OK);
            CHK_INT(sqlite3_step(s2), SQLITE_ROW);
            CHK(strcmp((const char *)sqlite3_column_text(s2, 0), v) == 0);
            CHK_INT(sqlite3_step(s2), SQLITE_DONE);
            CHK_INT(sqlite3_reset(s2), SQLITE_OK);

            CHK_INT(sqlite3_bind_int(ins, 1, k), SQLITE_OK);
            CHK_INT(sqlite3_bind_text(ins, 2, v, -1, SQLITE_TRANSIENT), SQLITE_OK);
            CHK_INT(sqlite3_step(ins), SQLITE_DONE);
            CHK_INT(sqlite3_reset(ins), SQLITE_OK);
            seen++;
        }
        CHK_INT(rc, SQLITE_DONE);
        CHK_INT(seen, 3);
    }
    CHK_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHK_INT(sqlite3_finalize(s2), SQLITE_OK);
    CHK_INT(sqlite3_finalize(s1), SQLITE_OK);
    ins = s2 = s1 = NULL;

    /* 5. Transaction state and autocommit */
    CHK_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    CHK_INT(sqlite3_get_autocommit(db), 0);
    CHK_INT(sqlite3_prepare_v2(db, "SELECT count(*) FROM dst", -1, &s1, NULL), SQLITE_OK);
    CHK_INT(sqlite3_step(s1), SQLITE_ROW);
    CHK_INT(sqlite3_column_int(s1, 0), 3);
    CHK_INT(sqlite3_finalize(s1), SQLITE_OK);
    s1 = NULL;
    CHK_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_READ);
    CHK_INT(sqlite3_exec(db, "UPDATE dst SET v = 'ONE' WHERE k = 1", NULL, NULL, NULL), SQLITE_OK);
    CHK_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_WRITE);
    CHK_INT(sqlite3_exec(db, "DELETE FROM dst WHERE k = 3", NULL, NULL, NULL), SQLITE_OK);
    CHK_INT(sqlite3_changes(db), 1);
    CHK_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
    CHK_INT(sqlite3_get_autocommit(db), 1);
    CHK_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    /* 6. serialize / deserialize round-trip */
    {
        sqlite3_int64 sz = 0;
        unsigned char *buf = sqlite3_serialize(db, "main", &sz, 0);
        CHK(buf != NULL);
        CHK(sz > 0);
        CHK_INT(sqlite3_open(":memory:", &db2), SQLITE_OK);
        CHK_INT(sqlite3_deserialize(db2, "main", buf, sz, sz, SQLITE_DESERIALIZE_FREEONCLOSE), SQLITE_OK);
        CHK_INT(sqlite3_prepare_v2(db2, "SELECT v FROM dst WHERE k = 1", -1, &s1, NULL), SQLITE_OK);
        CHK_INT(sqlite3_step(s1), SQLITE_ROW);
        CHK(strcmp((const char *)sqlite3_column_text(s1, 0), "ONE") == 0);
        CHK_INT(sqlite3_finalize(s1), SQLITE_OK);
        s1 = NULL;
        CHK_INT(sqlite3_close(db2), SQLITE_OK);
        db2 = NULL;
    }

    /* 7. Honest SQLITE_ERROR for unsupported UDF and load_extension */
    CHK_INT(sqlite3_create_function_v2(db, "f", 1, SQLITE_UTF8, NULL, dummy_udf, NULL, NULL, NULL), SQLITE_ERROR);
    CHK_INT(sqlite3_enable_load_extension(db, 1), SQLITE_ERROR);

    /* 8. WAL checkpoint on file-backed DB + sqlite3_close_v2 zombie defer-free */
    CHK_INT(sqlite3_open_v2(wal_path, &db2, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, NULL), SQLITE_OK);
    CHK_INT(sqlite3_exec(db2,
        "PRAGMA journal_mode=WAL;"
        "CREATE TABLE w(x INTEGER);"
        "INSERT INTO w VALUES(10),(20),(30);",
        NULL, NULL, &errmsg), SQLITE_OK);
    {
        int nlog = -1, nckpt = -1;
        CHK_INT(sqlite3_wal_checkpoint_v2(db2, "main", SQLITE_CHECKPOINT_TRUNCATE, &nlog, &nckpt), SQLITE_OK);
    }
    CHK_INT(sqlite3_prepare_v2(db2, "SELECT sum(x) FROM w", -1, &s1, NULL), SQLITE_OK);
    CHK_INT(sqlite3_step(s1), SQLITE_ROW);
    CHK_INT(sqlite3_column_int(s1, 0), 60);
    /* Close while s1 is still active -> zombie defer-free */
    CHK_INT(sqlite3_close_v2(db2), SQLITE_OK);
    db2 = NULL;
    CHK_INT(sqlite3_finalize(s1), SQLITE_OK);
    s1 = NULL;

    CHK_INT(sqlite3_close(db), SQLITE_OK);
    db = NULL;

    printf("checks_passed=%d\n", g_checks);
    return 0;
}
CSRC

    printf '%s\n' "$pc_flags" | split_pc_flags >"$WORK/c_flags.list"
    set -- "$CC_BIN" -std=c99 -O2 -Wall -Wextra -Werror "$WORK/c_driver.c"
    while IFS= read -r fl; do
        [ -n "$fl" ] && set -- "$@" "$fl"
    done <"$WORK/c_flags.list"
    set -- "$@" "-Wl,-rpath,$LIB_DIR" -o "$WORK/c_driver"

    if ! "$@" >>"$logp" 2>&1; then
        record_result "c" "fail" "C99 compile/link with pkg-config failed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi

    audit_symbols dyn "$WORK/c_driver" "$WORK/c_sym"
    needed=$(wc -l <"$WORK/c_sym.needed" | tr -d ' ')
    missing=$(wc -l <"$WORK/c_sym.missing" | tr -d ' ')

    if ! run_with_timeout 60 "$WORK/c_driver" "$WORK/c_wal.db" "$SQLITE_VERSION" "$SQLITE_SOURCE_ID" "$SQLITE_VERSION_NUMBER" >>"$logp" 2>&1; then
        record_result "c" "fail" "C99 runtime check failed" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/c_sym.missing" "{}"
        return 0
    fi
    checks=$(awk -F= '/^checks_passed=/{ print $2; exit }' "$logp")
    checks=${checks:-0}

    if [ "$missing" -ne 0 ]; then
        record_result "c" "fail" "$missing missing sqlite3 symbols" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/c_sym.missing" "{\"checks_passed\": $checks}"
    else
        record_result "c" "pass" "C99 + pkg-config ($checks checks)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/c_sym.missing" "{\"checks_passed\": $checks}"
    fi
}

# Print "<sqlite_version>|<sqlite3_sourceid>" for python3 under the preloaded library.
probe_python_sqlite_id() {
    env "$PRELOAD_VAR=$LIB_PATH" python3 - <<'PY' || true
import ctypes
import sqlite3
import sys

def loaded_sourceid():
    proc = ctypes.CDLL(None)
    try:
        fn = proc.sqlite3_sourceid
        fn.restype = ctypes.c_char_p
        val = fn()
        if val:
            return val.decode("utf-8", "replace")
    except AttributeError:
        pass
    try:
        proc.dlopen.restype = ctypes.c_void_p
        proc.dlopen.argtypes = [ctypes.c_char_p, ctypes.c_int]
        proc.dlsym.restype = ctypes.c_void_p
        proc.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        rtld_noload = 0x10 if sys.platform == "darwin" else 0x4
        for name in (b"libsqlite3.so.0", b"libsqlite3.0.dylib", b"libsqlite3.dylib"):
            h = proc.dlopen(name, 1 | rtld_noload)
            if h:
                sym = proc.dlsym(h, b"sqlite3_sourceid")
                if sym:
                    val = ctypes.cast(sym, ctypes.CFUNCTYPE(ctypes.c_char_p))()
                    if val:
                        return val.decode("utf-8", "replace")
    except Exception:
        pass
    return "unknown"

print(f"{sqlite3.sqlite_version}|{loaded_sourceid()}")
PY
}

# ---------------------------------------------------------------------------
# Driver 2: python (LD_PRELOAD / DYLD_INSERT_LIBRARIES core harness)
# ---------------------------------------------------------------------------
run_python() {
    t0=$(date +%s)
    log="python.log"
    logp="$OUT_DIR/$log"
    : >"$logp"

    if ! command -v python3 >/dev/null 2>&1; then
        record_result "python" "skipped" "python3 not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    py_so=$(python3 -c 'import _sqlite3; print(_sqlite3.__file__)' 2>>"$logp" || true)
    if [ -z "$py_so" ] || [ ! -f "$py_so" ]; then
        record_result "python" "skipped" "python3 _sqlite3 module not available" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi

    audit_symbols dyn "$py_so" "$WORK/py_sym"
    needed=$(wc -l <"$WORK/py_sym.needed" | tr -d ' ')
    missing=$(wc -l <"$WORK/py_sym.missing" | tr -d ' ')

    py_id_probe=$(probe_python_sqlite_id 2>>"$logp")
    py_want_id="$SQLITE_VERSION|$SQLITE_SOURCE_ID"
    if [ "$py_id_probe" != "$py_want_id" ]; then
        if [ "$OS" = "Darwin" ]; then
            record_result "python" "skipped" "preload did not load bsqlite (got $py_id_probe; likely SIP)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/py_sym.missing" "{}"
        elif [ "$needed" -eq 0 ]; then
            record_result "python" "skipped" "_sqlite3 is statically linked (got $py_id_probe)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/py_sym.missing" "{}"
        else
            record_result "python" "fail" "LD_PRELOAD loaded $py_id_probe, expected $py_want_id" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/py_sym.missing" "{}"
        fi
        return 0
    fi

    if ! run_with_timeout 60 env "$PRELOAD_VAR=$LIB_PATH" python3 - "$WORK/py_wal.db" "$SQLITE_VERSION" "$SQLITE_SOURCE_ID" >>"$logp" 2>&1 <<'PY'
import ctypes
import sqlite3
import sys

wal_path = sys.argv[1]
want_ver = sys.argv[2]
want_sid = sys.argv[3]
checks = 0

def chk(cond, msg=""):
    global checks
    checks += 1
    if not cond:
        raise AssertionError(msg or f"check #{checks} failed")

chk(sqlite3.sqlite_version == want_ver, f"version {sqlite3.sqlite_version} != {want_ver}")
_sid_fn = ctypes.CDLL(None).sqlite3_sourceid
_sid_fn.restype = ctypes.c_char_p
_got_sid = _sid_fn().decode("utf-8", "replace")
chk(_got_sid == want_sid, f"sourceid {_got_sid!r} != {want_sid!r}")

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT UNIQUE, b BLOB, x REAL)")
conn.execute("INSERT INTO t VALUES (1, '', X'', NULL)")
conn.execute("INSERT INTO t VALUES (2, NULL, ?, ?)", (b"\x00\x01\xff", 3.5))
conn.execute("INSERT INTO t(name, b, x) VALUES (:a, :b, :c)", {"a": "alice", "b": b"hi", "c": 1.25})
conn.commit()

row1 = conn.execute("SELECT name, b, x FROM t WHERE id = 1").fetchone()
chk(row1 == ("", b"", None), f"row1={row1!r}")
row2 = conn.execute("SELECT name, b, x FROM t WHERE id = 2").fetchone()
chk(row2 == (None, b"\x00\x01\xff", 3.5), f"row2={row2!r}")

# Duplicate named param reuse
dup = conn.execute("SELECT :k || ':' || :k", {"k": "v"}).fetchone()
chk(dup == ("v:v",), f"dup={dup!r}")

# executemany
conn.executemany("INSERT INTO t(name) VALUES (?)", [("b1",), ("b2",), ("b3",)])
chk(conn.execute("SELECT count(*) FROM t").fetchone()[0] == 6)

# executescript
conn.executescript("""
    CREATE TABLE s (id INTEGER PRIMARY KEY, val TEXT);
    INSERT INTO s VALUES (1, 'a'), (2, 'b');
""")
chk(conn.execute("SELECT count(*) FROM s").fetchone()[0] == 2)

# Transactions & ROLLBACK
conn.execute("INSERT INTO s VALUES (3, 'tmp')")
chk(conn.in_transaction is True)
conn.rollback()
chk(conn.execute("SELECT count(*) FROM s").fetchone()[0] == 2)

# Savepoints (use manual transaction via isolation_level=None)
sp_conn = sqlite3.connect(":memory:", isolation_level=None)
sp_conn.execute("CREATE TABLE sp (v INTEGER)")
sp_conn.execute("BEGIN")
sp_conn.execute("INSERT INTO sp VALUES (1)")
sp_conn.execute("SAVEPOINT s1")
sp_conn.execute("INSERT INTO sp VALUES (2)")
sp_conn.execute("ROLLBACK TO s1")
sp_conn.execute("RELEASE s1")
sp_conn.execute("COMMIT")
chk(sp_conn.execute("SELECT v FROM sp").fetchall() == [(1,)], "savepoint rollback mismatch")
sp_conn.close()

# Concurrent interleaved cursors (nested SELECT + interleaved INSERT)
conn.execute("CREATE TABLE out_t (id INTEGER PRIMARY KEY, val TEXT)")
cur1 = conn.cursor()
cur2 = conn.cursor()
cur3 = conn.cursor()
seen = []
for r in cur1.execute("SELECT id, val FROM s ORDER BY id"):
    got = cur2.execute("SELECT val FROM s WHERE id = ?", (r[0],)).fetchone()
    chk(got == (r[1],), f"inner={got!r} want={(r[1],)!r}")
    cur3.execute("INSERT INTO out_t VALUES (?, ?)", (r[0], r[1].upper()))
    seen.append(r)
conn.commit()
chk(seen == [(1, "a"), (2, "b")], f"seen={seen!r}")
chk(conn.execute("SELECT id, val FROM out_t ORDER BY id").fetchall() == [(1, "A"), (2, "B")])

# Row factory
conn.row_factory = sqlite3.Row
rf = conn.execute("SELECT id, val FROM out_t WHERE id = 1").fetchone()
chk(rf["id"] == 1 and rf["val"] == "A")
conn.row_factory = None

# IntegrityError & sqlite_errorcode
raised_integrity = False
try:
    conn.execute("INSERT INTO t(name) VALUES ('alice')")
except sqlite3.IntegrityError as exc:
    raised_integrity = True
    if hasattr(exc, "sqlite_errorcode"):
        chk(exc.sqlite_errorcode == 2067, f"sqlite_errorcode={exc.sqlite_errorcode}")
chk(raised_integrity, "expected IntegrityError on UNIQUE violation")

# Honest errors on unsupported features
def expect_err(label, fn):
    try:
        fn()
    except (sqlite3.OperationalError, sqlite3.DatabaseError, sqlite3.NotSupportedError):
        chk(True, label)
        return
    raise AssertionError(f"{label} succeeded unexpectedly")

expect_err("create_function", lambda: conn.create_function("f", 1, lambda x: x))
expect_err("backup", lambda: conn.backup(sqlite3.connect(":memory:")))
if hasattr(conn, "blobopen"):
    expect_err("blobopen", lambda: conn.blobopen("t", "b", 2))
if hasattr(conn, "enable_load_extension"):
    expect_err("enable_load_extension", lambda: conn.enable_load_extension(True))

# serialize / deserialize
if hasattr(conn, "serialize") and hasattr(conn, "deserialize"):
    blob = conn.serialize()
    chk(isinstance(blob, (bytes, bytearray)) and len(blob) > 0, "serialize returned empty")
    c2 = sqlite3.connect(":memory:")
    c2.deserialize(blob)
    chk(c2.execute("SELECT val FROM out_t WHERE id = 2").fetchone() == ("B",))
    c2.close()

conn.close()

# WAL mode on file-backed DB
wconn = sqlite3.connect(wal_path)
mode = wconn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
chk(str(mode).lower() == "wal", f"journal_mode={mode!r}")
wconn.execute("CREATE TABLE w (k INTEGER PRIMARY KEY, v TEXT)")
wconn.execute("INSERT INTO w VALUES (1, 'persisted')")
wconn.commit()
wconn.close()

wconn2 = sqlite3.connect(wal_path)
chk(wconn2.execute("SELECT v FROM w WHERE k = 1").fetchone() == ("persisted",))
wconn2.close()

print(f"checks_passed={checks}")
PY
    then
        record_result "python" "fail" "Python core harness failed" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/py_sym.missing" "{}"
        return 0
    fi

    checks=$(awk -F= '/^checks_passed=/{ print $2; exit }' "$logp")
    checks=${checks:-0}
    if [ "$missing" -ne 0 ]; then
        record_result "python" "fail" "$missing missing sqlite3 symbols in _sqlite3" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/py_sym.missing" "{\"checks_passed\": $checks}"
    else
        record_result "python" "pass" "Python _sqlite3 harness ($checks checks)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/py_sym.missing" "{\"checks_passed\": $checks}"
    fi
}

# ---------------------------------------------------------------------------
# Driver 3: python-stdlib (unittest test.test_sqlite3, advisory)
# ---------------------------------------------------------------------------
run_python_stdlib() {
    t0=$(date +%s)
    log="python-stdlib.log"
    logp="$OUT_DIR/$log"
    : >"$logp"

    if ! command -v python3 >/dev/null 2>&1; then
        record_result "python-stdlib" "skipped" "python3 not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    if ! python3 -c 'import test.test_sqlite3' >>"$logp" 2>&1; then
        record_result "python-stdlib" "skipped" "test.test_sqlite3 not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    py_id_probe=$(probe_python_sqlite_id 2>>"$logp")
    py_want_id="$SQLITE_VERSION|$SQLITE_SOURCE_ID"
    if [ "$py_id_probe" != "$py_want_id" ]; then
        record_result "python-stdlib" "skipped" "preload did not load bsqlite (got $py_id_probe)" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi

    rc=0
    run_with_timeout 180 env "$PRELOAD_VAR=$LIB_PATH" python3 -m unittest test.test_sqlite3 -v >>"$logp" 2>&1 || rc=$?

    ran=$(awk '/^Ran [0-9]+ tests?/{ n = $2 } END { print n + 0 }' "$logp")
    failed=$(awk '/^(FAILED|OK) \(/{ if (match($0, /failures=[0-9]+/)) print substr($0, RSTART + 9, RLENGTH - 9) }' "$logp" | tail -n 1)
    errors=$(awk '/^(FAILED|OK) \(/{ if (match($0, /errors=[0-9]+/)) print substr($0, RSTART + 7, RLENGTH - 7) }' "$logp" | tail -n 1)
    skipped=$(awk '/^(FAILED|OK) \(/{ if (match($0, /skipped=[0-9]+/)) print substr($0, RSTART + 8, RLENGTH - 8) }' "$logp" | tail -n 1)
    xfail=$(awk '/^(FAILED|OK) \(/{ if (match($0, /expected failures=[0-9]+/)) print substr($0, RSTART + 18, RLENGTH - 18) }' "$logp" | tail -n 1)
    upass=$(awk '/^(FAILED|OK) \(/{ if (match($0, /unexpected successes=[0-9]+/)) print substr($0, RSTART + 21, RLENGTH - 21) }' "$logp" | tail -n 1)
    failed=${failed:-0}
    errors=${errors:-0}
    skipped=${skipped:-0}
    xfail=${xfail:-0}
    upass=${upass:-0}
    passed=$((ran - failed - errors - skipped - xfail - upass))
    if [ "$passed" -lt 0 ]; then
        passed=0
    fi
    metrics="{\"ran\": $ran, \"passed\": $passed, \"failed\": $failed, \"errors\": $errors, \"skipped\": $skipped, \"expected_failures\": $xfail, \"unexpected_successes\": $upass}"

    if [ "$rc" -eq 0 ] && [ "$ran" -gt 0 ] && [ "$failed" -eq 0 ] && [ "$errors" -eq 0 ] && [ "$upass" -eq 0 ]; then
        record_result "python-stdlib" "pass" "ran=$ran passed=$passed skipped=$skipped" "$(($(date +%s) - t0))" "$log" 0 "" "$metrics"
    else
        record_result "python-stdlib" "advisory-fail" "ran=$ran passed=$passed failed=$failed errors=$errors skipped=$skipped (rc=$rc)" "$(($(date +%s) - t0))" "$log" 0 "" "$metrics"
    fi
}

# ---------------------------------------------------------------------------
# Driver 4: rusqlite (Cargo + pkg-config)
# ---------------------------------------------------------------------------
run_rusqlite() {
    t0=$(date +%s)
    log="rusqlite.log"
    logp="$OUT_DIR/$log"
    : >"$logp"

    if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
        record_result "rusqlite" "skipped" "cargo/rustc not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    if ! command -v pkg-config >/dev/null 2>&1; then
        record_result "rusqlite" "skipped" "pkg-config not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi

    # Prefer highest cached rusqlite version in CARGO_HOME so offline builds work.
    cargo_home="${CARGO_HOME:-${HOME:-}/.cargo}"
    rusqlite_ver=""
    if [ -d "$cargo_home/registry/cache" ]; then
        rusqlite_ver=$({
            for f in "$cargo_home"/registry/cache/*/rusqlite-*.crate; do
                [ -f "$f" ] || continue
                b=$(basename -- "$f" .crate)
                printf '%s\n' "${b#rusqlite-}"
            done
        } | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1)
    fi
    if [ -z "$rusqlite_ver" ]; then
        rusqlite_ver="0.32"
    fi
    printf 'selected rusqlite version: %s\n' "$rusqlite_ver" >>"$logp"

    rdir="$WORK/rusqlite-proj"
    mkdir -p -- "$rdir/src"
    cat >"$rdir/Cargo.toml" <<TOML
[package]
name = "bsqlite_rusqlite_probe"
version = "0.1.0"
edition = "2021"

[dependencies]
rusqlite = "=$rusqlite_ver"
TOML
    if [ "$rusqlite_ver" = "0.32" ]; then
        cat >"$rdir/Cargo.toml" <<'TOML'
[package]
name = "bsqlite_rusqlite_probe"
version = "0.1.0"
edition = "2021"

[dependencies]
rusqlite = "0.32"
TOML
    fi

    # Pass rpath via CARGO_ENCODED_RUSTFLAGS so it beats user-level
    # [target.<triple>].rustflags in ~/.cargo/config.toml and handles spaces.
    rs_flags="-Clink-arg=-Wl,-rpath,$LIB_DIR"

    cat >"$rdir/src/main.rs" <<'RSRC'
use rusqlite::{params, Connection, ErrorCode};
use std::env;
use std::ffi::CStr;

fn main() {
    let args: Vec<String> = env::args().collect();
    let wal_path = args.get(1).map(|s| s.as_str()).unwrap_or(":memory:");
    let want_ver = args.get(2).map(|s| s.as_str()).unwrap_or("3.55.0");
    let want_sid = args.get(3).map(|s| s.as_str()).unwrap_or("bsqlite-compat 3.55.0");

    let ver = rusqlite::version();
    assert_eq!(ver, want_ver, "linked sqlite version mismatch: {ver} != {want_ver}");
    let sid = unsafe { CStr::from_ptr(rusqlite::ffi::sqlite3_sourceid()) }
        .to_str()
        .expect("utf-8 sourceid");
    assert_eq!(sid, want_sid, "linked sqlite sourceid mismatch: {sid} != {want_sid}");

    let mut conn = Connection::open_in_memory().expect("open memory");
    conn.execute_batch(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT UNIQUE, v INTEGER);
         CREATE TABLE dst (id INTEGER PRIMARY KEY, name TEXT);",
    )
    .expect("schema");
    conn.execute("INSERT INTO t (name, v) VALUES (:a, :b)", &[(":a", "alpha"), (":b", "10")])
        .expect("named insert");
    conn.execute("INSERT INTO t (name, v) VALUES (?1, ?2)", params!["beta", 20i64])
        .expect("pos insert");

    // Concurrent active statements + interleaved INSERT on one Connection.
    {
        let mut outer = conn.prepare("SELECT id, name FROM t ORDER BY id").expect("outer");
        let mut inner = conn.prepare("SELECT v FROM t WHERE id = ?1").expect("inner");
        let mut rows = outer.query([]).expect("query");
        let mut count = 0;
        while let Some(r) = rows.next().expect("next") {
            let id: i64 = r.get(0).expect("id");
            let name: String = r.get(1).expect("name");
            let v: i64 = inner.query_row([id], |ir| ir.get(0)).expect("inner row");
            assert!(v > 0);
            conn.execute("INSERT INTO dst (id, name) VALUES (?1, ?2)", params![id, name])
                .expect("interleaved insert");
            count += 1;
        }
        assert_eq!(count, 2);
    }

    // Transaction rollback & commit.
    {
        let tx = conn.transaction().expect("tx");
        tx.execute("INSERT INTO dst VALUES (99, 'tmp')", []).expect("tx ins");
        tx.rollback().expect("rollback");
    }
    let dst_cnt: i64 = conn.query_row("SELECT count(*) FROM dst", [], |r| r.get(0)).expect("cnt");
    assert_eq!(dst_cnt, 2);

    // UNIQUE constraint extended error code.
    let err = conn.execute("INSERT INTO t (name, v) VALUES ('alpha', 1)", []).unwrap_err();
    match err {
        rusqlite::Error::SqliteFailure(e, _) => {
            assert_eq!(e.code, ErrorCode::ConstraintViolation);
            assert_eq!(e.extended_code, 2067);
        }
        other => panic!("unexpected error: {other:?}"),
    }

    // WAL mode on file-backed DB.
    {
        let w = Connection::open(wal_path).expect("open wal");
        let mode: String = w.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0)).expect("wal");
        assert_eq!(mode.to_ascii_lowercase(), "wal");
        w.execute("CREATE TABLE w (x INTEGER)", []).expect("w tbl");
        w.execute("INSERT INTO w VALUES (42)", []).expect("w ins");
    }
    {
        let w2 = Connection::open(wal_path).expect("reopen wal");
        let x: i64 = w2.query_row("SELECT x FROM w", [], |r| r.get(0)).expect("w sel");
        assert_eq!(x, 42);
    }
    println!("rusqlite_ok version={ver}");
}
RSRC

    rs_ver_esc=$(printf '%s' "$rusqlite_ver" | sanitize_text | json_escape)
    rs_off_log="$WORK/rs_offline.log"
    rs_on_log="$WORK/rs_online.log"
    : >"$rs_off_log"
    : >"$rs_on_log"
    built=0
    if (cd -- "$rdir" && run_with_timeout 180 env \
        LIBSQLITE3_SYS_USE_PKG_CONFIG=1 \
        PKG_CONFIG_PATH="$PC_DIR" \
        CARGO_ENCODED_RUSTFLAGS="$rs_flags" \
        CARGO_TARGET_DIR="$WORK/rusqlite-target" \
        cargo build --offline) >"$rs_off_log" 2>&1; then
        cat "$rs_off_log" >>"$logp"
        built=1
    else
        cat "$rs_off_log" >>"$logp"
        printf 'offline cargo build failed; trying online...\n' >>"$logp"
        if (cd -- "$rdir" && run_with_timeout 240 env \
            LIBSQLITE3_SYS_USE_PKG_CONFIG=1 \
            PKG_CONFIG_PATH="$PC_DIR" \
            CARGO_ENCODED_RUSTFLAGS="$rs_flags" \
            CARGO_TARGET_DIR="$WORK/rusqlite-target" \
            cargo build) >"$rs_on_log" 2>&1; then
            cat "$rs_on_log" >>"$logp"
            built=1
        else
            cat "$rs_on_log" >>"$logp"
        fi
    fi

    if [ "$built" -ne 1 ]; then
        # Classify as skipped only when the final online attempt itself failed to
        # reach/fetch crates or index metadata (never from the earlier --offline log).
        if grep -Eqi 'failed to get `rusqlite`|failed to download from|failed to query replaced source|failed to update .*(index|registry)|could not resolve host|could not connect to server|failed to connect to|403 Forbidden|HTTP status (403|502|503|504)|connection timed out|temporary failure in name resolution|name or service not known|no route to host|network is unreachable|spurious network error' "$rs_on_log"; then
            record_result "rusqlite" "skipped" "rusqlite crates unavailable (fetch/index error)" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        else
            grep -oE 'sqlite3_[A-Za-z0-9_]+' "$rs_on_log" | sort -u >"$WORK/rs_ref.syms" || :
            comm -23 "$WORK/rs_ref.syms" "$WORK/exported.syms" >"$WORK/rs_sym.missing" || :
            record_result "rusqlite" "fail" "cargo build failed" "$(($(date +%s) - t0))" "$log" 0 "$WORK/rs_sym.missing" "{\"version\": \"$rs_ver_esc\"}"
        fi
        return 0
    fi

    bin="$WORK/rusqlite-target/debug/bsqlite_rusqlite_probe"
    audit_symbols dyn "$bin" "$WORK/rs_sym"
    needed=$(wc -l <"$WORK/rs_sym.needed" | tr -d ' ')
    missing=$(wc -l <"$WORK/rs_sym.missing" | tr -d ' ')

    if ! run_with_timeout 60 "$bin" "$WORK/rs_wal.db" "$SQLITE_VERSION" "$SQLITE_SOURCE_ID" >>"$logp" 2>&1; then
        record_result "rusqlite" "fail" "rusqlite smoke test failed" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/rs_sym.missing" "{\"version\": \"$rs_ver_esc\"}"
        return 0
    fi
    if [ "$missing" -ne 0 ]; then
        record_result "rusqlite" "fail" "$missing missing sqlite3 symbols" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/rs_sym.missing" "{\"version\": \"$rs_ver_esc\"}"
    else
        record_result "rusqlite" "pass" "rusqlite $rusqlite_ver smoke test passed" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/rs_sym.missing" "{\"version\": \"$rs_ver_esc\"}"
    fi
}

# ---------------------------------------------------------------------------
# Driver 5: go-sqlite3 (cgo -tags libsqlite3 + pkg-config)
# ---------------------------------------------------------------------------
run_go_sqlite3() {
    t0=$(date +%s)
    log="go-sqlite3.log"
    logp="$OUT_DIR/$log"
    : >"$logp"

    if ! command -v go >/dev/null 2>&1 || [ -z "$CC_BIN" ]; then
        record_result "go-sqlite3" "skipped" "go or C compiler not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    if ! command -v pkg-config >/dev/null 2>&1; then
        record_result "go-sqlite3" "skipped" "pkg-config not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi

    gdir="$WORK/go-sqlite3-proj"
    mkdir -p -- "$gdir" "$WORK/gocache"
    cat >"$gdir/go.mod" <<'GOMOD'
module bsqlite_go_probe

go 1.21
GOMOD
    cat >"$gdir/main.go" <<'GSRC'
package main

/*
#include <sqlite3.h>
*/
import "C"

import (
	"database/sql"
	"fmt"
	"os"
	"strings"

	_ "github.com/mattn/go-sqlite3"
)

func must(err error, msg string) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "FAIL %s: %v\n", msg, err)
		os.Exit(1)
	}
}

func main() {
	walPath := ":memory:"
	wantVer := "3.55.0"
	wantSid := "bsqlite-compat 3.55.0"
	if len(os.Args) > 1 {
		walPath = os.Args[1]
	}
	if len(os.Args) > 2 {
		wantVer = os.Args[2]
	}
	if len(os.Args) > 3 {
		wantSid = os.Args[3]
	}

	sid := C.GoString(C.sqlite3_sourceid())
	if sid != wantSid {
		fmt.Fprintf(os.Stderr, "FAIL sourceid %q != %q\n", sid, wantSid)
		os.Exit(1)
	}

	db, err := sql.Open("sqlite3", ":memory:")
	must(err, "open")
	defer db.Close()
	db.SetMaxOpenConns(1)

	var ver string
	must(db.QueryRow("SELECT sqlite_version()").Scan(&ver), "version")
	if ver != wantVer {
		fmt.Fprintf(os.Stderr, "FAIL version %s != %s\n", ver, wantVer)
		os.Exit(1)
	}

	_, err = db.Exec(`
		CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT UNIQUE);
		CREATE TABLE dst (id INTEGER PRIMARY KEY, name TEXT);
		INSERT INTO t VALUES (1, 'one'), (2, 'two');
	`)
	must(err, "schema")

	// Use a single *sql.Tx so nested QueryRow/Exec share the pinned connection
	// instead of deadlocking on database/sql's SetMaxOpenConns(1) pool.
	itx, err := db.Begin()
	must(err, "begin interleaved")
	rows, err := itx.Query("SELECT id, name FROM t ORDER BY id")
	must(err, "query")
	for rows.Next() {
		var id int
		var name string
		must(rows.Scan(&id, &name), "scan")
		var check string
		must(itx.QueryRow("SELECT name FROM t WHERE id = ?", id).Scan(&check), "inner")
		if check != name {
			fmt.Fprintf(os.Stderr, "FAIL inner %s != %s\n", check, name)
			os.Exit(1)
		}
		_, err = itx.Exec("INSERT INTO dst VALUES (?, ?)", id, name)
		must(err, "interleaved insert")
	}
	must(rows.Err(), "rows.Err")
	must(rows.Close(), "rows.Close")
	must(itx.Commit(), "commit interleaved")

	tx, err := db.Begin()
	must(err, "begin")
	_, err = tx.Exec("INSERT INTO dst VALUES (99, 'tmp')")
	must(err, "tx ins")
	must(tx.Rollback(), "rollback")

	var cnt int
	must(db.QueryRow("SELECT count(*) FROM dst").Scan(&cnt), "cnt")
	if cnt != 2 {
		fmt.Fprintf(os.Stderr, "FAIL cnt=%d want 2\n", cnt)
		os.Exit(1)
	}

	wdb, err := sql.Open("sqlite3", walPath)
	must(err, "open wal")
	defer wdb.Close()
	var mode string
	must(wdb.QueryRow("PRAGMA journal_mode=WAL").Scan(&mode), "wal")
	if strings.ToLower(mode) != "wal" {
		fmt.Fprintf(os.Stderr, "FAIL mode=%s\n", mode)
		os.Exit(1)
	}
	fmt.Printf("go_sqlite3_ok version=%s\n", ver)
}
GSRC

    # Resolve module (prefer cached/offline first, then online proxy).
    go_on_log="$WORK/go_get_online.log"
    : >"$go_on_log"
    fetched=0
    if (cd -- "$gdir" && run_with_timeout 60 env GOCACHE="$WORK/gocache" GOPROXY=off go get github.com/mattn/go-sqlite3) >>"$logp" 2>&1; then
        fetched=1
    else
        printf 'offline go get failed; trying online...\n' >>"$logp"
        if (cd -- "$gdir" && run_with_timeout 120 env GOCACHE="$WORK/gocache" go get github.com/mattn/go-sqlite3) >"$go_on_log" 2>&1; then
            cat "$go_on_log" >>"$logp"
            fetched=1
        else
            cat "$go_on_log" >>"$logp"
        fi
    fi
    if [ "$fetched" -ne 1 ]; then
        # Classify as skipped only when the final online attempt itself failed to
        # reach/fetch the module (never from the earlier GOPROXY=off attempt).
        if grep -Eqi 'no such host|dial tcp|i/o timeout|connection refused|connection reset by peer|connection timed out|tls handshake timeout|temporary failure in name resolution|name or service not known|no route to host|network is unreachable|server misbehaving|operation timed out|403 Forbidden|502 Bad Gateway|503 Service Unavailable|504 Gateway Timeout|HTTP status (403|502|503|504)|module lookup disabled by GOPROXY=off|proxyconnect tcp|context deadline exceeded' "$go_on_log"; then
            record_result "go-sqlite3" "skipped" "go-sqlite3 module unavailable (offline/network error)" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        else
            record_result "go-sqlite3" "fail" "go get github.com/mattn/go-sqlite3 failed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        fi
        return 0
    fi

    go_mod_ver=$(awk '
        {
            for (i = 1; i < NF; i++) {
                if ($i == "github.com/mattn/go-sqlite3") {
                    print $(i + 1)
                    exit
                }
            }
        }
    ' "$gdir/go.mod")
    go_mod_ver=${go_mod_ver:-unknown}
    go_ver_esc=$(printf '%s' "$go_mod_ver" | sanitize_text | json_escape)

    # cgo splits CGO_CFLAGS/CGO_LDFLAGS on whitespace; symlink prefix inside $WORK
    # (no whitespace) when PREFIX contains spaces/tabs so flags pass intact.
    go_inc="$INC_DIR"
    go_lib="$LIB_DIR"
    go_pc="$PC_DIR"
    case "$PREFIX" in
        *[[:space:]]*)
            rm -f -- "$WORK/go-prefix" && ln -sf -- "$PREFIX" "$WORK/go-prefix"
            go_inc="$WORK/go-prefix/include"
            go_lib="$WORK/go-prefix/lib"
            mkdir -p -- "$WORK/go-pc"
            render_pc "$WORK/go-prefix" "$WORK/go-pc/sqlite3.pc"
            go_pc="$WORK/go-pc"
            ;;
    esac

    # Build with -tags libsqlite3 against our prefix's pkg-config.
    build_rc=0
    (
        cd -- "$gdir"
        run_with_timeout 180 env \
            CGO_ENABLED=1 \
            CC="$CC_BIN" \
            GOCACHE="$WORK/gocache" \
            PKG_CONFIG_PATH="$go_pc" \
            CGO_CFLAGS="-I$go_inc" \
            CGO_LDFLAGS="-L$go_lib -Wl,-rpath,$go_lib" \
            go build -tags libsqlite3 -o "$WORK/go_driver" .
    ) >>"$logp" 2>&1 || build_rc=$?

    if [ "$build_rc" -ne 0 ]; then
        needed=0
        : >"$WORK/go_sym.missing"
        # Probe a temporary system-libsqlite3 build if available so nm -Du lists the
        # complete required symbol set instead of stopping at cgo's first error.
        if (
            cd -- "$gdir"
            run_with_timeout 180 env \
                CGO_ENABLED=1 \
                CC="$CC_BIN" \
                GOCACHE="$WORK/gocache" \
                go build -tags libsqlite3 -o "$WORK/go_sys_probe" .
        ) >/dev/null 2>&1 && [ -f "$WORK/go_sys_probe" ]; then
            audit_symbols dyn "$WORK/go_sys_probe" "$WORK/go_sym"
            needed=$(wc -l <"$WORK/go_sym.needed" | tr -d ' ')
            printf 'system-header probe needed_symbols=%s missing_symbols:\n' "$needed" >>"$logp"
            cat "$WORK/go_sym.missing" >>"$logp"
        else
            grep -E 'undefined reference|implicit declaration|undeclared|use of undeclared|could not determine what C\.sqlite3_' "$logp" \
                | grep -oE 'sqlite3_[A-Za-z0-9_]+' | sort -u >"$WORK/go_ref.syms" || :
            comm -23 "$WORK/go_ref.syms" "$WORK/exported.syms" >"$WORK/go_sym.missing" || :
        fi
        miss_n=$(wc -l <"$WORK/go_sym.missing" | tr -d ' ')
        if [ "$miss_n" -gt 0 ]; then
            if [ "$needed" -gt 0 ]; then
                present=$((needed - miss_n))
                record_result "go-sqlite3" "advisory-fail" "go-sqlite3 $go_mod_ver build failed ($present/$needed symbols exported; $miss_n missing)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/go_sym.missing" "{\"version\": \"$go_ver_esc\"}"
            else
                record_result "go-sqlite3" "advisory-fail" "go-sqlite3 $go_mod_ver build failed ($miss_n unexported sqlite3 symbols)" "$(($(date +%s) - t0))" "$log" 0 "$WORK/go_sym.missing" "{\"version\": \"$go_ver_esc\"}"
            fi
        else
            record_result "go-sqlite3" "fail" "go-sqlite3 $go_mod_ver build failed with 0 missing sqlite3 symbols (see log)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/go_sym.missing" "{\"version\": \"$go_ver_esc\"}"
        fi
        return 0
    fi

    audit_symbols dyn "$WORK/go_driver" "$WORK/go_sym"
    needed=$(wc -l <"$WORK/go_sym.needed" | tr -d ' ')
    missing=$(wc -l <"$WORK/go_sym.missing" | tr -d ' ')

    if ! run_with_timeout 60 "$WORK/go_driver" "$WORK/go_wal.db" "$SQLITE_VERSION" "$SQLITE_SOURCE_ID" >>"$logp" 2>&1; then
        record_result "go-sqlite3" "fail" "go-sqlite3 $go_mod_ver smoke test failed" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/go_sym.missing" "{\"version\": \"$go_ver_esc\"}"
        return 0
    fi
    if [ "$missing" -ne 0 ]; then
        record_result "go-sqlite3" "fail" "$missing missing sqlite3 symbols" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/go_sym.missing" "{\"version\": \"$go_ver_esc\"}"
    else
        record_result "go-sqlite3" "pass" "go-sqlite3 $go_mod_ver smoke test passed" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/go_sym.missing" "{\"version\": \"$go_ver_esc\"}"
    fi
}

# ---------------------------------------------------------------------------
# Driver 6: bun (bun:sqlite)
# ---------------------------------------------------------------------------
run_bun() {
    t0=$(date +%s)
    log="bun.log"
    logp="$OUT_DIR/$log"
    : >"$logp"

    if ! command -v bun >/dev/null 2>&1; then
        record_result "bun" "skipped" "bun not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    bun_bin=$(command -v bun)
    audit_symbols dyn "$bun_bin" "$WORK/bun_sym"
    needed=$(wc -l <"$WORK/bun_sym.needed" | tr -d ' ')
    missing=$(wc -l <"$WORK/bun_sym.missing" | tr -d ' ')

    cat >"$WORK/bun_probe.mjs" <<'JSRC'
import { Database } from "bun:sqlite";
import { dlopen, FFIType } from "bun:ffi";

const [lib, wantVer, wantSid] = process.argv.slice(2);
if (typeof Database.setCustomSQLite === "function" && process.platform === "darwin") {
    Database.setCustomSQLite(lib);
}
const db = new Database(":memory:");
const ver = db.query("SELECT sqlite_version() AS v").get().v;
if (ver !== wantVer) {
    console.log("IDENTITY_MISMATCH=version:" + ver);
    process.exit(3);
}
// Distinguish bsqlite from stock SQLite of the same version (e.g. macOS 3.54.0).
let sqlSid = null;
try {
    sqlSid = db.query("SELECT sqlite_source_id() AS s").get().s;
} catch {
    sqlSid = null;
}
if (sqlSid !== null) {
    if (sqlSid !== wantSid) {
        console.log("IDENTITY_MISMATCH=source_id:" + sqlSid);
        process.exit(3);
    }
} else {
    // pkg/bsqlite has no SQL sqlite_source_id(); confirm the target library is
    // actually loaded in-process and exports the expected sqlite3_sourceid().
    const libc = dlopen(process.platform === "darwin" ? "libSystem.B.dylib" : "libc.so.6", {
        dlopen: { args: [FFIType.cstring, FFIType.i32], returns: FFIType.ptr },
    });
    const rtldNoload = process.platform === "darwin" ? 0x10 : 0x4;
    const h = libc.symbols.dlopen(Buffer.from(lib + "\0"), 1 | rtldNoload);
    if (!h) {
        console.log("IDENTITY_MISMATCH=lib_not_loaded");
        process.exit(3);
    }
    const mod = dlopen(lib, { sqlite3_sourceid: { args: [], returns: FFIType.cstring } });
    const cSid = String(mod.symbols.sqlite3_sourceid());
    if (cSid !== wantSid) {
        console.log("IDENTITY_MISMATCH=c_sourceid:" + cSid);
        process.exit(3);
    }
}
db.run("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT); INSERT INTO t VALUES (1, 'a'), (2, 'b');");
const s1 = db.query("SELECT id, v FROM t ORDER BY id");
const s2 = db.query("SELECT v FROM t WHERE id = ?");
for (const r of s1.iterate()) {
    const inner = s2.get(r.id);
    if (!inner || inner.v !== r.v) throw new Error("mismatch");
}
db.close();
console.log("bun_ok version=" + ver);
JSRC

    bun_rc=0
    if [ "$OS" = "Darwin" ]; then
        run_with_timeout 60 bun "$WORK/bun_probe.mjs" "$LIB_PATH" "$SQLITE_VERSION" "$SQLITE_SOURCE_ID" >>"$logp" 2>&1 || bun_rc=$?
    else
        run_with_timeout 60 env "$PRELOAD_VAR=$LIB_PATH" bun "$WORK/bun_probe.mjs" "$LIB_PATH" "$SQLITE_VERSION" "$SQLITE_SOURCE_ID" >>"$logp" 2>&1 || bun_rc=$?
    fi
    if [ "$bun_rc" -ne 0 ]; then
        if grep -q '^IDENTITY_MISMATCH=' "$logp"; then
            mm=$(awk -F= '/^IDENTITY_MISMATCH=/{ sub(/^IDENTITY_MISMATCH=/, ""); print; exit }' "$logp")
            if [ "$OS" = "Darwin" ]; then
                record_result "bun" "skipped" "Database.setCustomSQLite did not load bsqlite on Darwin ($mm)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bun_sym.missing" "{}"
            else
                record_result "bun" "skipped" "bun did not load preloaded bsqlite on $OS ($mm; likely static sqlite3)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bun_sym.missing" "{}"
            fi
        else
            record_result "bun" "advisory-fail" "bun probe failed (see log)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bun_sym.missing" "{}"
        fi
        return 0
    fi
    if [ "$missing" -ne 0 ]; then
        record_result "bun" "fail" "$missing missing sqlite3 symbols" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bun_sym.missing" "{}"
    else
        record_result "bun" "pass" "bun:sqlite smoke test passed" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bun_sym.missing" "{}"
    fi
}

# ---------------------------------------------------------------------------
# Driver 7: better-sqlite3 (Node.js native addon)
# ---------------------------------------------------------------------------
run_better_sqlite3() {
    t0=$(date +%s)
    log="better-sqlite3.log"
    logp="$OUT_DIR/$log"
    : >"$logp"

    if ! command -v node >/dev/null 2>&1; then
        record_result "better-sqlite3" "skipped" "node not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        return 0
    fi
    addon="${BETTER_SQLITE3_NODE:-}"
    if [ -z "$addon" ]; then
        addon=$(node -e 'try { console.log(require.resolve("better-sqlite3/build/Release/better_sqlite3.node")); } catch {}' 2>/dev/null || true)
    fi
    if [ -z "$addon" ] || [ ! -f "$addon" ]; then
        if ! command -v npm >/dev/null 2>&1; then
            record_result "better-sqlite3" "skipped" "npm and cached better_sqlite3.node not installed" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        else
            record_result "better-sqlite3" "skipped" "better-sqlite3 not installed (set BETTER_SQLITE3_NODE to a dynamically linked addon)" "$(($(date +%s) - t0))" "$log" 0 "" "{}"
        fi
        return 0
    fi
    audit_symbols dyn "$addon" "$WORK/bs3_sym"
    needed=$(wc -l <"$WORK/bs3_sym.needed" | tr -d ' ')
    missing=$(wc -l <"$WORK/bs3_sym.missing" | tr -d ' ')
    if [ "$needed" -eq 0 ]; then
        record_result "better-sqlite3" "skipped" "better_sqlite3.node is statically linked (0 undefined sqlite3 symbols)" "$(($(date +%s) - t0))" "$log" 0 "$WORK/bs3_sym.missing" "{}"
        return 0
    fi
    bs3_entry=$(node -e 'try { console.log(require.resolve("better-sqlite3")); } catch {}' 2>/dev/null || true)
    cat >"$WORK/bs3_probe.cjs" <<'CSRC'
const fs = require("fs");

const [addon, libPath, wantVer, wantSid, bs3Entry] = process.argv.slice(2);
const Database = require(bs3Entry || "better-sqlite3");
const db = new Database(":memory:", { nativeBinding: addon });
const ver = db.prepare("SELECT sqlite_version() AS v").get().v;
if (ver !== wantVer) {
    console.log("IDENTITY_MISMATCH=version:" + ver);
    process.exit(3);
}
// Distinguish bsqlite from stock SQLite of the same version (e.g. 3.54.0).
let sqlSid = null;
try {
    sqlSid = db.prepare("SELECT sqlite_source_id() AS s").get().s;
} catch {
    sqlSid = null;
}
if (sqlSid !== null) {
    if (sqlSid !== wantSid) {
        console.log("IDENTITY_MISMATCH=source_id:" + sqlSid);
        process.exit(3);
    }
} else {
    let udfSupported = false;
    try {
        db.function("__bsqlite_id_probe", () => 1);
        udfSupported = true;
    } catch {
        udfSupported = false;
    }
    if (udfSupported) {
        console.log("IDENTITY_MISMATCH=stock_udf_supported");
        process.exit(3);
    }
    if (process.platform === "linux" && !fs.readFileSync("/proc/self/maps", "utf8").includes(libPath)) {
        console.log("IDENTITY_MISMATCH=lib_not_mapped");
        process.exit(3);
    }
}
db.exec("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT); INSERT INTO t VALUES (1, 'a');");
if (db.prepare("SELECT v FROM t WHERE id = 1").get().v !== "a") throw new Error("mismatch");
db.close();
console.log("better_sqlite3_ok version=" + ver);
CSRC

    bs3_rc=0
    run_with_timeout 60 env "$PRELOAD_VAR=$LIB_PATH" node "$WORK/bs3_probe.cjs" "$addon" "$LIB_PATH" "$SQLITE_VERSION" "$SQLITE_SOURCE_ID" "$bs3_entry" >>"$logp" 2>&1 || bs3_rc=$?
    if [ "$bs3_rc" -ne 0 ]; then
        if grep -q '^IDENTITY_MISMATCH=' "$logp"; then
            mm=$(awk -F= '/^IDENTITY_MISMATCH=/{ sub(/^IDENTITY_MISMATCH=/, ""); print; exit }' "$logp")
            record_result "better-sqlite3" "skipped" "better-sqlite3 did not load preloaded bsqlite ($mm)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bs3_sym.missing" "{}"
        else
            record_result "better-sqlite3" "advisory-fail" "better-sqlite3 probe failed (see log)" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bs3_sym.missing" "{}"
        fi
        return 0
    fi
    if [ "$missing" -ne 0 ]; then
        record_result "better-sqlite3" "fail" "$missing missing sqlite3 symbols" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bs3_sym.missing" "{}"
    else
        record_result "better-sqlite3" "pass" "better-sqlite3 smoke test passed" "$(($(date +%s) - t0))" "$log" "$needed" "$WORK/bs3_sym.missing" "{}"
    fi
}

printf 'bsqlite-drivers (%s/%s, sqlite=%s, exported=%s)\n' "$OS" "$ARCH" "$SQLITE_VERSION" "$EXPORTED_COUNT"
for drv in $SELECTED_DRIVERS; do
    case "$drv" in
        c)              run_c ;;
        python)         run_python ;;
        python-stdlib)  run_python_stdlib ;;
        rusqlite)       run_rusqlite ;;
        go-sqlite3)     run_go_sqlite3 ;;
        bun)            run_bun ;;
        better-sqlite3) run_better_sqlite3 ;;
    esac
done

# Emit canonical sanitized summary.json.
TS_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
VER_ESC=$(printf '%s' "$SQLITE_VERSION" | json_escape)
SID_ESC=$(printf '%s' "$SQLITE_SOURCE_ID" | json_escape)
{
    printf '{\n'
    printf '  "schema_version": 1,\n'
    printf '  "suite": "bsqlite-drivers",\n'
    printf '  "timestamp_utc": "%s",\n' "$TS_UTC"
    printf '  "os": "%s",\n' "$OS"
    printf '  "arch": "%s",\n' "$ARCH"
    printf '  "sqlite_version": "%s",\n' "$VER_ESC"
    printf '  "sqlite_version_number": %s,\n' "$SQLITE_VERSION_NUMBER"
    printf '  "sqlite_source_id": "%s",\n' "$SID_ESC"
    printf '  "exported_symbols": %s,\n' "$EXPORTED_COUNT"
    printf '  "drivers": [\n'
    first=1
    for drv in $SELECTED_DRIVERS; do
        if [ -f "$RESULTS_DIR/$drv.json" ]; then
            if [ "$first" -eq 0 ]; then
                printf ',\n'
            fi
            first=0
            cat "$RESULTS_DIR/$drv.json"
        fi
    done
    printf '\n  ]\n'
    printf '}\n'
} >"$OUT_DIR/summary.json"

exit "$REQUIRED_FAIL"
