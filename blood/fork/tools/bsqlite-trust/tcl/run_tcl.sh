#!/bin/sh
# Build sql_bridge and run pure-SQL SQLite .test files via tester_compat.tcl.
# Usage:
#   tools/bsqlite-trust/tcl/run_tcl.sh --lib PATH [options]
#
# Options:
#   --repo DIR        Repository root (default: inferred from script location)
#   --lib PATH        Target libsqlite3 shared library (required unless --dry-run)
#   --ref-lib PATH    Optional reference libsqlite3 shared library (runs stock mode into OUT/ref-summary.json)
#   --bridge PATH     Path to sql_bridge binary (default: REPO/target/bsqlite-tcl/sql_bridge)
#   --tests-dir DIR   Directory containing .test files (default: script directory)
#   --files LIST      Comma-separated filenames, "selftest", or "all" (default: selftest)
#   --mode MODE       Capability profile: stock or bsqlite (default: bsqlite)
#   --out DIR         Output directory for logs and summary.json (default: REPO/target/bsqlite-tcl)
#   --skip-build      Skip compiling sql_bridge (requires existing --bridge)
#   --relax-errmsg    Count error-vs-error message differences in err_msg_diff (catchsql only)
#   --advisory        Exit 0 even when total_fail > 0
#   --dry-run         Print resolved plan and exit 0 without building or running
#   -h, --help        Show this help text
set -eu
unset CDPATH

CALL_DIR=$(pwd)
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
REPO=$(cd -- "$SCRIPT_DIR/../../.." && pwd)

usage() {
    awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"
}

die_usage() {
    printf 'run_tcl.sh: %s\n' "$1" >&2
    exit 2
}

die() {
    printf 'run_tcl.sh: %s\n' "$1" >&2
    exit 1
}

abs_path() {
    case "$1" in
        "") printf '' ;;
        /*) printf '%s' "$1" ;;
        *)  printf '%s/%s' "${CALL_DIR%/}" "${1#./}" ;;
    esac
}

need_arg() {
    if [ "$1" -lt 2 ]; then
        die_usage "option $2 requires an argument"
    fi
}

json_escape() {
    awk '
        BEGIN {
            for (i = 1; i < 32; i++) ctrl[sprintf("%c", i)] = sprintf("\\u%04x", i)
            ctrl["\b"] = "\\b"
            ctrl["\f"] = "\\f"
            ctrl["\n"] = "\\n"
            ctrl["\r"] = "\\r"
            ctrl["\t"] = "\\t"
            ORS = ""
        }
        {
            if (NR > 1) printf "\\n"
            n = length($0)
            for (i = 1; i <= n; i++) {
                ch = substr($0, i, 1)
                if (ch == "\\") printf "\\\\"
                else if (ch == "\"") printf "\\\""
                else if (ch in ctrl) printf "%s", ctrl[ch]
                else printf "%s", ch
            }
        }
    '
}

LIB=""
REF_LIB=""
BRIDGE=""
TESTS_DIR=""
FILES="selftest"
MODE="bsqlite"
OUT=""
SKIP_BUILD=0
RELAX_ERRMSG=0
ADVISORY=0
DRY_RUN=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --repo)         need_arg "$#" "$1"; REPO=$2; shift 2 ;;
        --lib)          need_arg "$#" "$1"; LIB=$2; shift 2 ;;
        --ref-lib)      need_arg "$#" "$1"; REF_LIB=$2; shift 2 ;;
        --bridge)       need_arg "$#" "$1"; BRIDGE=$2; shift 2 ;;
        --tests-dir)    need_arg "$#" "$1"; TESTS_DIR=$2; shift 2 ;;
        --files)        need_arg "$#" "$1"; FILES=$2; shift 2 ;;
        --mode)         need_arg "$#" "$1"; MODE=$2; shift 2 ;;
        --out)          need_arg "$#" "$1"; OUT=$2; shift 2 ;;
        --skip-build)   SKIP_BUILD=1; shift ;;
        --relax-errmsg) RELAX_ERRMSG=1; shift ;;
        --advisory)     ADVISORY=1; shift ;;
        --dry-run)      DRY_RUN=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        -*)             die_usage "unknown option: $1" ;;
        *)              die_usage "unexpected argument: $1" ;;
    esac
done

case "$MODE" in
    stock|bsqlite) ;;
    *) die_usage "invalid --mode: $MODE (expected stock or bsqlite)" ;;
esac

REPO=$(abs_path "$REPO")
[ -n "$LIB" ] && LIB=$(abs_path "$LIB")
[ -n "$REF_LIB" ] && REF_LIB=$(abs_path "$REF_LIB")
[ -n "$OUT" ] || OUT="$REPO/target/bsqlite-tcl"
OUT=$(abs_path "$OUT")
[ -n "$BRIDGE" ] || BRIDGE="$REPO/target/bsqlite-tcl/sql_bridge"
BRIDGE=$(abs_path "$BRIDGE")
if [ -n "$TESTS_DIR" ]; then
    TESTS_DIR=$(abs_path "$TESTS_DIR")
else
    TESTS_DIR="$SCRIPT_DIR"
fi

if [ "$DRY_RUN" -eq 0 ] && [ -z "$LIB" ]; then
    die_usage "--lib PATH is required"
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-tcl.XXXXXX")
cleanup() {
    chmod -R u+w "$TMP" 2>/dev/null || true
    rm -rf "$TMP"
}
trap cleanup EXIT
trap 'trap - EXIT; cleanup; exit 129' HUP
trap 'trap - EXIT; cleanup; exit 130' INT
trap 'trap - EXIT; cleanup; exit 143' TERM

FILE_LIST="$TMP/files.list"
: >"$FILE_LIST"
if [ "$FILES" = "selftest" ]; then
    printf '%s\n' "$SCRIPT_DIR/selftest.test" >>"$FILE_LIST"
elif [ "$FILES" = "all" ]; then
    if [ ! -d "$TESTS_DIR" ]; then
        die "tests directory not found: $TESTS_DIR"
    fi
    for f in "$TESTS_DIR"/*.test; do
        [ -f "$f" ] || continue
        printf '%s\n' "$f"
    done | LC_ALL=C sort >>"$FILE_LIST"
else
    old_ifs=$IFS
    IFS=','
    set -f
    for item in $FILES; do
        [ -n "$item" ] || continue
        case "$item" in
            */*) printf '%s\n' "$(abs_path "$item")" >>"$FILE_LIST" ;;
            *)   printf '%s\n' "$TESTS_DIR/$item" >>"$FILE_LIST" ;;
        esac
    done
    set +f
    IFS=$old_ifs
fi

FILE_COUNT=$(wc -l <"$FILE_LIST" | tr -d ' ')
if [ "$FILE_COUNT" -eq 0 ]; then
    die "no .test files matched --files=$FILES"
fi

SEEN_NAMES="$TMP/seen.list"
: >"$SEEN_NAMES"
while IFS= read -r f; do
    b=$(basename -- "$f")
    if grep -Fxq -- "$b" "$SEEN_NAMES"; then
        die_usage "duplicate test filename: $b"
    fi
    printf '%s\n' "$b" >>"$SEEN_NAMES"
done <"$FILE_LIST"

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'suite: bsqlite-tcl\n'
    printf 'mode: %s\n' "$MODE"
    printf 'skip_build: %s\n' "$SKIP_BUILD"
    printf 'relax_errmsg: %s\n' "$RELAX_ERRMSG"
    printf 'advisory: %s\n' "$ADVISORY"
    printf 'ref_lib: %s\n' "$([ -n "$REF_LIB" ] && printf 'yes' || printf 'no')"
    printf 'files (%s):\n' "$FILE_COUNT"
    while IFS= read -r f; do
        printf '  %s\n' "$(basename -- "$f")"
    done <"$FILE_LIST"
    exit 0
fi

OS_UNAME=$(uname -s)
lib_exists_or_dyld() {
    if [ -f "$1" ]; then
        return 0
    fi
    if [ "$OS_UNAME" = "Darwin" ]; then
        case "$1" in
            /usr/lib/libsqlite3*.dylib) return 0 ;;
        esac
    fi
    return 1
}

lib_exists_or_dyld "$LIB" || die "library not found: $LIB"
if [ -n "$REF_LIB" ] && ! lib_exists_or_dyld "$REF_LIB"; then
    die "reference library not found: $REF_LIB"
fi
if ! command -v tclsh >/dev/null 2>&1; then
    die "tclsh is required"
fi

if [ "$SKIP_BUILD" -eq 0 ]; then
    COMPILER="${CC:-${CLANG:-}}"
    if [ -z "$COMPILER" ]; then
        for cand in clang-23 clang cc gcc; do
            if command -v "$cand" >/dev/null 2>&1; then
                COMPILER=$cand
                break
            fi
        done
    fi
    if [ -z "$COMPILER" ] || ! command -v "$COMPILER" >/dev/null 2>&1; then
        die "clang-23, clang, cc, or gcc is required to build sql_bridge"
    fi
    mkdir -p -- "$(dirname -- "$BRIDGE")"
    if [ "$(uname -s)" = "Darwin" ]; then
        "$COMPILER" -std=c11 -O2 -Wall -Wextra -Werror \
            "$SCRIPT_DIR/sql_bridge.c" -o "$BRIDGE"
    else
        "$COMPILER" -std=c11 -O2 -Wall -Wextra -Werror \
            "$SCRIPT_DIR/sql_bridge.c" -o "$BRIDGE" -ldl
    fi
else
    [ -x "$BRIDGE" ] || die "--skip-build set but bridge is missing or not executable: $BRIDGE"
fi

probe_lib() {
    plib=$1
    pout=$2
    printf 'VERSION\nQUIT\n' | "$BRIDGE" "$plib" >"$pout" || return 1
    return 0
}

extract_probe_field() {
    pout=$1
    want=$2
    LC_ALL=C awk -v want="$want" '
        BEGIN { state = 0; idx = 0 }
        state == 0 { if ($0 != "OK") exit 1; state = 1; next }
        state == 1 {
            len = $0 + 0
            idx++
            val = ""
            started = 0
            state = (len == 0) ? 3 : 2
            next
        }
        state == 2 {
            if (started) val = val "\n"
            started = 1
            val = val $0
            if (length(val) >= len) {
                if (idx == want) { printf "%s", substr(val, 1, len); exit 0 }
                state = 1
            }
            next
        }
        state == 3 {
            if (idx == want) exit 0
            state = 1
        }
    ' "$pout"
}

parse_kv() {
    line=$1
    key=$2
    printf '%s\n' "$line" | awk -v key="$key" '
        {
            n = split($0, a, /[[:space:]]+/)
            pref = key "="
            for (i = 1; i <= n; i++) {
                if (index(a[i], pref) == 1) {
                    print substr(a[i], length(pref) + 1)
                    exit 0
                }
            }
            print ""
        }
    '
}

is_uint() {
    case "$1" in
        0) return 0 ;;
        ""|0*|*[!0123456789]*) return 1 ;;
        *) return 0 ;;
    esac
}

OS_NAME=$(uname -s | json_escape)
ARCH_NAME=$(uname -m | json_escape)
TIMEOUT_BIN=""
if command -v timeout >/dev/null 2>&1; then
    TIMEOUT_BIN="timeout"
elif command -v gtimeout >/dev/null 2>&1; then
    TIMEOUT_BIN="gtimeout"
fi

LAST_TOTAL_FAIL=0

PASS_SEQ=0
run_pass() {
    r_lib=$1
    r_mode=$2
    r_logdir=$3
    r_summary=$4
    PASS_SEQ=$((PASS_SEQ + 1))
    r_probe="$TMP/probe-$PASS_SEQ.txt"

    mkdir -p -- "$r_logdir"
    if ! probe_lib "$r_lib" "$r_probe"; then
        die "failed to load library via sql_bridge"
    fi
    r_ver=$(extract_probe_field "$r_probe" 1)
    r_sid=$(extract_probe_field "$r_probe" 2)
    r_ver_esc=$(printf '%s' "$r_ver" | json_escape)
    r_sid_esc=$(printf '%s' "$r_sid" | json_escape)

    t_pass=0
    t_fail=0
    t_sapi=0
    t_ssql=0
    t_scap=0
    t_seqp=0
    t_sset=0
    t_ediff=0
    t_total=0
    t_elap=0
    entries="$TMP/entries-$PASS_SEQ.json"
    : >"$entries"
    first=1

    while IFS= read -r tpath; do
        tbase=$(basename -- "$tpath")
        if [ ! -f "$tpath" ]; then
            die "test file not found: $tbase"
        fi
        wd=$(mktemp -d "$TMP/wd.XXXXXX")
        logf="$r_logdir/${tbase}.log"
        t0=$(date +%s)
        rc=0
        set -- tclsh "$SCRIPT_DIR/tester_compat.tcl" \
            --bridge "$BRIDGE" --lib "$r_lib" --workdir "$wd" --mode "$r_mode"
        if [ "$RELAX_ERRMSG" -eq 1 ]; then
            set -- "$@" --relax-errmsg
        fi
        set -- "$@" -- "$tpath"
        if [ -n "$TIMEOUT_BIN" ]; then
            "$TIMEOUT_BIN" -k 5 120 "$@" >"$logf" 2>&1 || rc=$?
        else
            "$@" >"$logf" 2>&1 || rc=$?
        fi
        t1=$(date +%s)
        elap=$((t1 - t0))
        chmod -R u+w "$wd" 2>/dev/null || true
        rm -rf "$wd"

        rline=$(awk '/^RESULT /{ line = $0 } END { print line }' "$logf")
        rvalid=0
        if [ -n "$rline" ]; then
            f_pass=$(parse_kv "$rline" pass)
            f_fail=$(parse_kv "$rline" fail)
            f_sapi=$(parse_kv "$rline" skip_api)
            f_ssql=$(parse_kv "$rline" skip_sql)
            f_scap=$(parse_kv "$rline" skip_cap)
            f_seqp=$(parse_kv "$rline" skip_eqp)
            f_sset=$(parse_kv "$rline" skip_setup)
            f_ediff=$(parse_kv "$rline" err_msg_diff)
            f_total=$(parse_kv "$rline" total)
            if is_uint "$f_pass" && is_uint "$f_fail" && is_uint "$f_sapi" && \
               is_uint "$f_ssql" && is_uint "$f_scap" && is_uint "$f_seqp" && \
               is_uint "$f_sset" && is_uint "$f_ediff" && is_uint "$f_total"; then
                f_sum=$((f_pass + f_fail + f_sapi + f_ssql + f_scap + f_seqp + f_sset + f_ediff))
                if [ "$f_sum" -eq "$f_total" ]; then
                    rvalid=1
                fi
            fi
        fi
        if [ "$rvalid" -eq 1 ]; then
            if [ "$rc" -ne 0 ] && [ "$f_fail" -eq 0 ]; then
                f_fail=1
                f_total=$((f_total + 1))
                if [ "$rc" -eq 124 ]; then
                    f_status="timeout"
                else
                    f_status="error"
                fi
            elif [ "$f_fail" -eq 0 ] && [ "$rc" -eq 0 ]; then
                if [ "$f_pass" -eq 0 ]; then
                    f_status="skipped"
                else
                    f_status="pass"
                fi
            elif [ "$rc" -eq 124 ]; then
                f_status="timeout"
            else
                f_status="fail"
            fi
        else
            f_pass=0
            f_fail=1
            f_sapi=0
            f_ssql=0
            f_scap=0
            f_seqp=0
            f_sset=0
            f_ediff=0
            f_total=1
            if [ "$rc" -eq 124 ]; then
                f_status="timeout"
            else
                f_status="error"
            fi
        fi

        t_pass=$((t_pass + f_pass))
        t_fail=$((t_fail + f_fail))
        t_sapi=$((t_sapi + f_sapi))
        t_ssql=$((t_ssql + f_ssql))
        t_scap=$((t_scap + f_scap))
        t_seqp=$((t_seqp + f_seqp))
        t_sset=$((t_sset + f_sset))
        t_ediff=$((t_ediff + f_ediff))
        t_total=$((t_total + f_total))
        t_elap=$((t_elap + elap))

        tbase_esc=$(printf '%s' "$tbase" | json_escape)
        if [ "$first" -eq 0 ]; then
            printf ',\n' >>"$entries"
        fi
        first=0
        printf '    {"file": "%s", "status": "%s", "pass": %s, "fail": %s, "skip_api": %s, "skip_sql": %s, "skip_cap": %s, "skip_eqp": %s, "skip_setup": %s, "err_msg_diff": %s, "total": %s, "elapsed_s": %s}' \
            "$tbase_esc" "$f_status" "$f_pass" "$f_fail" "$f_sapi" "$f_ssql" \
            "$f_scap" "$f_seqp" "$f_sset" "$f_ediff" "$f_total" "$elap" >>"$entries"

        printf '[%s] %-16s status=%-7s pass=%s fail=%s skip_api=%s skip_sql=%s skip_cap=%s skip_eqp=%s skip_setup=%s err_msg_diff=%s total=%s (%ss)\n' \
            "$r_mode" "$tbase" "$f_status" "$f_pass" "$f_fail" "$f_sapi" "$f_ssql" \
            "$f_scap" "$f_seqp" "$f_sset" "$f_ediff" "$f_total" "$elap"
    done <"$FILE_LIST"

    ts_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    b_relax=$([ "$RELAX_ERRMSG" -eq 1 ] && printf 'true' || printf 'false')
    b_adv=$([ "$ADVISORY" -eq 1 ] && printf 'true' || printf 'false')
    {
        printf '{\n'
        printf '  "schema_version": 1,\n'
        printf '  "suite": "bsqlite-tcl",\n'
        printf '  "mode": "%s",\n' "$r_mode"
        printf '  "relax_errmsg": %s,\n' "$b_relax"
        printf '  "advisory": %s,\n' "$b_adv"
        printf '  "timestamp_utc": "%s",\n' "$ts_utc"
        printf '  "os": "%s",\n' "$OS_NAME"
        printf '  "arch": "%s",\n' "$ARCH_NAME"
        printf '  "sqlite_version": "%s",\n' "$r_ver_esc"
        printf '  "sqlite_source_id": "%s",\n' "$r_sid_esc"
        printf '  "totals": {"files": %s, "pass": %s, "fail": %s, "skip_api": %s, "skip_sql": %s, "skip_cap": %s, "skip_eqp": %s, "skip_setup": %s, "err_msg_diff": %s, "total": %s, "elapsed_s": %s},\n' \
            "$FILE_COUNT" "$t_pass" "$t_fail" "$t_sapi" "$t_ssql" "$t_scap" \
            "$t_seqp" "$t_sset" "$t_ediff" "$t_total" "$t_elap"
        printf '  "files": [\n'
        cat "$entries"
        printf '\n  ]\n'
        printf '}\n'
    } >"$r_summary"

    LAST_TOTAL_FAIL=$t_fail
}

mkdir -p -- "$OUT"
run_pass "$LIB" "$MODE" "$OUT/logs" "$OUT/summary.json"
MAIN_FAIL=$LAST_TOTAL_FAIL

if [ -n "$REF_LIB" ]; then
    run_pass "$REF_LIB" "stock" "$OUT/ref-logs" "$OUT/ref-summary.json"
fi

if [ "$MAIN_FAIL" -gt 0 ] && [ "$ADVISORY" -eq 0 ]; then
    exit 1
fi
exit 0
