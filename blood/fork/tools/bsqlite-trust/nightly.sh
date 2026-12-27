#!/bin/sh
# Run the bsqlite trust suite (syntax, diff fuzzing, DST-2/DST-3, ABI, libFuzzer,
# and optional sqllogictest) and write a sanitized JSON summary report.
#
# Usage: tools/bsqlite-trust/nightly.sh [options]
#
# Options:
#   --repo DIR                Repository root (default: parent of tools/bsqlite-trust)
#   --out DIR                 Output report directory (default: ./bsqlite-trust-report)
#   --blood BIN               Blood compiler binary (default: $BLOOD or blood on PATH)
#   --lib PATH                Prebuilt bsqlite libsqlite3 shared library
#   --ref-lib PATH            Stock libsqlite3 shared library for diff_fuzz --mode ref
#   --slt-dir DIR             Pre-fetched sqllogictest corpus directory
#   --with-slt                Fetch pinned sqllogictest corpus when --slt-dir is omitted
#   --profile NAME            Profile: pr | nightly | release (default: nightly)
#   --fuzz-seconds N          Per-target libFuzzer seconds override (0 skips fuzzers)
#   --jobs N                  Parallel build/runner jobs (default: online CPUs)
#   --strict-ref              Fail overall when diff_fuzz --mode ref fails
#   --strict-dst              Fail overall when DST-2 or DST-3 fails (default in release)
#   --strict-slt              Fail overall when sqllogictest misses thresholds (default in release)
#   --include-known-findings  In pr profile, also run advisory ref/DST-2/DST-3 gates
#   --bin-dir DIR             Store built binaries in DIR (and read them from DIR with --skip-build)
#   --skip-build              Reuse existing binaries instead of rebuilding
#   --dry-run                 Print planned gates and exit 0 without building or running
#   -h, --help                Show this help text and exit 0
#
# Exit codes:
#   0  All required (non-advisory) gates passed (or --dry-run / --help)
#   1  One or more required gates failed
#   2  Invalid CLI arguments or missing required tool / input
set -eu
unset CDPATH

CALL_DIR=$(pwd)
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
DEFAULT_REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
OS=$(uname -s)

usage() {
    awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"
}

die_usage() {
    printf 'nightly.sh: %s\n' "$1" >&2
    exit 2
}

abs_path() {
    _ap=$1
    case "$_ap" in
        "") printf '' ;;
        /*) printf '%s' "$_ap" ;;
        *)  printf '%s/%s' "${CALL_DIR%/}" "${_ap#./}" ;;
    esac
}

is_uint() {
    case "$1" in
        ""|*[!0-9]*) return 1 ;;
        *) return 0 ;;
    esac
}

is_pos_int() {
    is_uint "$1" || return 1
    [ "$1" -gt 0 ]
}

need_arg() {
    if [ "$1" -lt 2 ]; then
        die_usage "option $2 requires an argument"
    fi
}

REPO=$DEFAULT_REPO
OUT="./bsqlite-trust-report"
BLOOD_ARG=${BLOOD:-}
LIB_ARG=""
REF_LIB_ARG=""
SLT_DIR_ARG=""
WITH_SLT=0
PROFILE="nightly"
FUZZ_SECONDS=""
FUZZ_SECONDS_SET=0
JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || printf '4')
STRICT_REF=0
STRICT_DST=0
STRICT_SLT=0
INCLUDE_KNOWN=0
BIN_DIR_ARG=""
BIN_DIR_SET=0
SKIP_BUILD=0
DRY_RUN=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --repo)
            need_arg "$#" "$1"
            REPO=$2
            shift 2
            ;;
        --repo=*)
            REPO=${1#--repo=}
            shift
            ;;
        --out)
            need_arg "$#" "$1"
            OUT=$2
            shift 2
            ;;
        --out=*)
            OUT=${1#--out=}
            shift
            ;;
        --blood)
            need_arg "$#" "$1"
            BLOOD_ARG=$2
            shift 2
            ;;
        --blood=*)
            BLOOD_ARG=${1#--blood=}
            shift
            ;;
        --lib)
            need_arg "$#" "$1"
            LIB_ARG=$2
            shift 2
            ;;
        --lib=*)
            LIB_ARG=${1#--lib=}
            shift
            ;;
        --ref-lib)
            need_arg "$#" "$1"
            REF_LIB_ARG=$2
            shift 2
            ;;
        --ref-lib=*)
            REF_LIB_ARG=${1#--ref-lib=}
            shift
            ;;
        --slt-dir)
            need_arg "$#" "$1"
            SLT_DIR_ARG=$2
            shift 2
            ;;
        --slt-dir=*)
            SLT_DIR_ARG=${1#--slt-dir=}
            shift
            ;;
        --with-slt)
            WITH_SLT=1
            shift
            ;;
        --profile)
            need_arg "$#" "$1"
            PROFILE=$2
            shift 2
            ;;
        --profile=*)
            PROFILE=${1#--profile=}
            shift
            ;;
        --fuzz-seconds)
            need_arg "$#" "$1"
            FUZZ_SECONDS=$2
            FUZZ_SECONDS_SET=1
            shift 2
            ;;
        --fuzz-seconds=*)
            FUZZ_SECONDS=${1#--fuzz-seconds=}
            FUZZ_SECONDS_SET=1
            shift
            ;;
        --jobs)
            need_arg "$#" "$1"
            JOBS=$2
            shift 2
            ;;
        --jobs=*)
            JOBS=${1#--jobs=}
            shift
            ;;
        --strict-ref)
            STRICT_REF=1
            shift
            ;;
        --strict-dst)
            STRICT_DST=1
            shift
            ;;
        --strict-slt)
            STRICT_SLT=1
            shift
            ;;
        --include-known-findings)
            INCLUDE_KNOWN=1
            shift
            ;;
        --bin-dir)
            need_arg "$#" "$1"
            BIN_DIR_ARG=$2
            BIN_DIR_SET=1
            shift 2
            ;;
        --bin-dir=*)
            BIN_DIR_ARG=${1#--bin-dir=}
            BIN_DIR_SET=1
            shift
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --)
            shift
            if [ "$#" -gt 0 ]; then
                die_usage "unexpected positional argument: $1"
            fi
            break
            ;;
        -*)
            die_usage "unknown option: $1"
            ;;
        *)
            die_usage "unexpected positional argument: $1"
            ;;
    esac
done

[ -n "$REPO" ] || die_usage "--repo must not be empty"
[ -n "$OUT" ] || die_usage "--out must not be empty"

if ! is_pos_int "$JOBS"; then
    die_usage "--jobs must be a positive integer (got '$JOBS')"
fi

case "$PROFILE" in
    pr)
        DIFF_FAST_SEEDS=50
        DIFF_FAST_STEPS=60
        DIFF_TLP_SEEDS=50
        DIFF_TLP_STEPS=60
        DIFF_REF_SEEDS=50
        DIFF_REF_STEPS=60
        DST2_EPOCHS=100
        DST2_DUMP_EVERY=0
        DST3_EPOCHS=50
        DST3_DUMP_EVERY=0
        DEFAULT_FUZZ_SECONDS=0
        RUN_REF=$INCLUDE_KNOWN
        RUN_DST_FULL=$INCLUDE_KNOWN
        RUN_SLT=0
        ;;
    nightly)
        DIFF_FAST_SEEDS=500
        DIFF_FAST_STEPS=80
        DIFF_TLP_SEEDS=500
        DIFF_TLP_STEPS=80
        DIFF_REF_SEEDS=200
        DIFF_REF_STEPS=60
        DST2_EPOCHS=2000
        DST2_DUMP_EVERY=200
        DST3_EPOCHS=1000
        DST3_DUMP_EVERY=200
        DEFAULT_FUZZ_SECONDS=60
        RUN_REF=1
        RUN_DST_FULL=1
        RUN_SLT=1
        ;;
    release)
        DIFF_FAST_SEEDS=2000
        DIFF_FAST_STEPS=80
        DIFF_TLP_SEEDS=2000
        DIFF_TLP_STEPS=80
        DIFF_REF_SEEDS=2000
        DIFF_REF_STEPS=60
        DST2_EPOCHS=10000
        DST2_DUMP_EVERY=500
        DST3_EPOCHS=5000
        DST3_DUMP_EVERY=500
        DEFAULT_FUZZ_SECONDS=21600
        RUN_REF=1
        RUN_DST_FULL=1
        RUN_SLT=1
        STRICT_DST=1
        STRICT_SLT=1
        ;;
    *)
        die_usage "invalid --profile '$PROFILE' (expected pr|nightly|release)"
        ;;
esac

if [ "$FUZZ_SECONDS_SET" -eq 0 ]; then
    FUZZ_SECONDS=$DEFAULT_FUZZ_SECONDS
fi
if ! is_uint "$FUZZ_SECONDS"; then
    die_usage "--fuzz-seconds must be a non-negative integer (got '$FUZZ_SECONDS')"
fi

REPO=$(abs_path "$REPO")
if [ ! -d "$REPO" ]; then
    die_usage "--repo directory does not exist: $REPO"
fi
REPO=$(cd -- "$REPO" && pwd)

OUT=$(abs_path "$OUT")
if [ -e "$OUT" ] && [ ! -d "$OUT" ]; then
    die_usage "--out exists and is not a directory: $OUT"
fi

if [ -n "$LIB_ARG" ]; then
    LIB_ARG=$(abs_path "$LIB_ARG")
    if [ "$DRY_RUN" -eq 0 ] && [ ! -f "$LIB_ARG" ]; then
        die_usage "--lib file does not exist: $LIB_ARG"
    fi
fi

if [ -n "$REF_LIB_ARG" ]; then
    REF_LIB_ARG=$(abs_path "$REF_LIB_ARG")
    if [ "$DRY_RUN" -eq 0 ] && [ ! -f "$REF_LIB_ARG" ]; then
        die_usage "--ref-lib file does not exist: $REF_LIB_ARG"
    fi
fi

if [ "$BIN_DIR_SET" -eq 1 ]; then
    [ -n "$BIN_DIR_ARG" ] || die_usage "--bin-dir must not be empty"
    BIN_DIR_ARG=$(abs_path "$BIN_DIR_ARG")
    if [ -e "$BIN_DIR_ARG" ] && [ ! -d "$BIN_DIR_ARG" ]; then
        die_usage "--bin-dir exists and is not a directory: $BIN_DIR_ARG"
    fi
fi

if [ -n "$SLT_DIR_ARG" ]; then
    SLT_DIR_ARG=$(abs_path "$SLT_DIR_ARG")
    if [ "$DRY_RUN" -eq 0 ] && [ ! -d "$SLT_DIR_ARG" ]; then
        die_usage "--slt-dir directory does not exist: $SLT_DIR_ARG"
    fi
fi

TRUST_DIR="$REPO/tools/bsqlite-trust"
COMPAT_DIR="$REPO/pkg/bsqlite/compat"
if [ ! -d "$TRUST_DIR" ] || [ ! -d "$COMPAT_DIR" ]; then
    die_usage "--repo does not contain tools/bsqlite-trust and pkg/bsqlite/compat"
fi

detect_ref_lib() {
    if [ -n "$REF_LIB_ARG" ]; then
        printf '%s' "$REF_LIB_ARG"
        return 0
    fi
    for _cand in \
        /usr/lib/x86_64-linux-gnu/libsqlite3.so.0 \
        /usr/lib/aarch64-linux-gnu/libsqlite3.so.0 \
        /usr/lib64/libsqlite3.so.0 \
        /usr/lib/libsqlite3.so.0 \
        /lib/x86_64-linux-gnu/libsqlite3.so.0 \
        /usr/lib/libsqlite3.dylib; do
        if [ -r "$_cand" ]; then
            printf '%s' "$_cand"
            return 0
        fi
    done
    printf ''
}

detect_cc() {
    if [ "${CC+set}" = "set" ] && [ -n "$CC" ]; then
        if command -v -- "$CC" >/dev/null 2>&1; then
            printf '%s' "$CC"
            return 0
        fi
    fi
    for _cand in clang-23 clang cc; do
        if command -v -- "$_cand" >/dev/null 2>&1; then
            printf '%s' "$_cand"
            return 0
        fi
    done
    printf ''
}

bool_word() {
    if [ "$1" -ne 0 ]; then printf 'true'; else printf 'false'; fi
}

adv_label() {
    if [ "$1" -ne 0 ]; then printf 'advisory'; else printf 'required'; fi
}

SHOW_FUZZ_GATES=0
if [ "$FUZZ_SECONDS" -gt 0 ] || [ "$PROFILE" = "nightly" ] || [ "$PROFILE" = "release" ]; then
    SHOW_FUZZ_GATES=1
fi

REF_ADVISORY=1
[ "$STRICT_REF" -eq 0 ] || REF_ADVISORY=0
DST_ADVISORY=1
[ "$STRICT_DST" -eq 0 ] || DST_ADVISORY=0
SLT_ADVISORY=1
[ "$STRICT_SLT" -eq 0 ] || SLT_ADVISORY=0

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'bsqlite-trust dry-run\n'
    printf '  profile: %s\n' "$PROFILE"
    printf '  jobs: %s\n' "$JOBS"
    printf '  fuzz_seconds: %s\n' "$FUZZ_SECONDS"
    printf '  skip_build: %s\n' "$(bool_word "$SKIP_BUILD")"
    printf '  strict_ref: %s\n' "$(bool_word "$STRICT_REF")"
    printf '  strict_dst: %s\n' "$(bool_word "$STRICT_DST")"
    printf '  strict_slt: %s\n' "$(bool_word "$STRICT_SLT")"
    printf '  with_slt: %s\n' "$(bool_word "$WITH_SLT")"
    printf '  planned_gates:\n'
    printf '    - sh_syntax [required]: sh -n on tools/bsqlite-trust/**/*.sh and pkg/bsqlite/compat/build.sh\n'
    if [ -n "$LIB_ARG" ] || [ "$SKIP_BUILD" -eq 1 ]; then
        printf '    - build_lib [required]: skip (prebuilt)\n'
    else
        printf '    - build_lib [required]: pkg/bsqlite/compat/build.sh\n'
    fi
    if [ "$SKIP_BUILD" -eq 1 ]; then
        printf '    - build_diff [required]: skip (prebuilt)\n'
    else
        printf '    - build_diff [required]: tools/bsqlite-trust/build_diff.sh\n'
    fi
    printf '    - diff_selftest_mutate [required]: diff_fuzz --selftest-mutate\n'
    printf '    - diff_fast [required]: diff_fuzz --mode fast --seeds %s --steps %s\n' "$DIFF_FAST_SEEDS" "$DIFF_FAST_STEPS"
    printf '    - diff_tlp [required]: diff_fuzz --mode tlp --seeds %s --steps %s\n' "$DIFF_TLP_SEEDS" "$DIFF_TLP_STEPS"
    if [ "$RUN_REF" -eq 1 ]; then
        printf '    - diff_ref [%s]: diff_fuzz --mode ref --seeds %s --steps %s --max-failures 50\n' \
            "$(adv_label "$REF_ADVISORY")" "$DIFF_REF_SEEDS" "$DIFF_REF_STEPS"
    fi
    if [ "$SKIP_BUILD" -eq 1 ]; then
        printf '    - dst_selftest_drop_sync [required]: bsqlite_dst --selftest-drop-sync --seed 1\n'
    else
        printf '    - dst_selftest_drop_sync [required]: run_dst.sh --selftest-drop-sync --seed 1\n'
    fi
    if [ "$RUN_DST_FULL" -eq 1 ]; then
        printf '    - dst2 [%s]: bsqlite_dst --suite dst2 --epochs %s --steps 80 --seed 1 --dump-every %s\n' \
            "$(adv_label "$DST_ADVISORY")" "$DST2_EPOCHS" "$DST2_DUMP_EVERY"
        printf '    - dst3 [%s]: bsqlite_dst --suite dst3 --epochs %s --steps 64 --seed 1 --dump-every %s\n' \
            "$(adv_label "$DST_ADVISORY")" "$DST3_EPOCHS" "$DST3_DUMP_EVERY"
    fi
    if [ "$SKIP_BUILD" -eq 1 ]; then
        printf '    - test_abi [required]: run prebuilt test_abi if present, else skip\n'
    else
        printf '    - test_abi [required]: build and run pkg/bsqlite/compat/test_abi.c (skips if sqlite3.h absent)\n'
    fi
    if [ "$SHOW_FUZZ_GATES" -eq 1 ]; then
        if [ "$FUZZ_SECONDS" -eq 0 ]; then
            printf '    - build_fuzz [required]: skip (fuzz_seconds=0)\n'
            for _ft in record sql image wal_shm; do
                printf '    - fuzz_%s [required]: skip (fuzz_seconds=0)\n' "$_ft"
            done
        else
            if [ "$SKIP_BUILD" -eq 1 ]; then
                printf '    - build_fuzz [required]: skip (prebuilt)\n'
            else
                printf '    - build_fuzz [required]: build_fuzz.sh --target all\n'
            fi
            for _ft in record sql image wal_shm; do
                printf '    - fuzz_%s [required]: fuzz_%s -max_total_time=%s\n' "$_ft" "$_ft" "$FUZZ_SECONDS"
            done
        fi
    fi
    if [ "$RUN_SLT" -eq 1 ]; then
        if [ -n "$SLT_DIR_ARG" ]; then
            printf '    - sqllogictest [%s]: slt_runner --allow-unsupported (prebuilt --slt-dir)\n' "$(adv_label "$SLT_ADVISORY")"
        elif [ "$WITH_SLT" -eq 1 ]; then
            printf '    - sqllogictest [%s]: fetch_slt.sh + slt_runner --allow-unsupported\n' "$(adv_label "$SLT_ADVISORY")"
        else
            printf '    - sqllogictest [%s]: skip (no --slt-dir and no --with-slt)\n' "$(adv_label "$SLT_ADVISORY")"
        fi
    fi
    exit 0
fi

# Verify core host tools needed for execution and summary generation.
if ! command -v jq >/dev/null 2>&1; then
    die_usage "required tool not found: jq"
fi
if ! command -v awk >/dev/null 2>&1; then
    die_usage "required tool not found: awk"
fi

NEED_BLOOD=0
if [ "$SKIP_BUILD" -eq 0 ]; then
    NEED_BLOOD=1
fi
BLOOD_BIN=""
if [ "$NEED_BLOOD" -eq 1 ]; then
    if [ -z "$BLOOD_ARG" ]; then
        BLOOD_BIN="blood"
    else
        case "$BLOOD_ARG" in
            /*)  BLOOD_BIN=$BLOOD_ARG ;;
            */*) BLOOD_BIN=$(abs_path "$BLOOD_ARG") ;;
            *)   BLOOD_BIN=$BLOOD_ARG ;;
        esac
    fi
    if ! command -v -- "$BLOOD_BIN" >/dev/null 2>&1; then
        die_usage "required blood compiler not found: $BLOOD_BIN"
    fi
fi

CC_BIN=$(detect_cc)
REF_LIB=$(detect_ref_lib)

SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-trust.XXXXXX")
SCRATCH=$(cd -- "$SCRATCH" && pwd)
cleanup() {
    if [ -n "${SCRATCH:-}" ] && [ -d "$SCRATCH" ]; then
        chmod -R u+w -- "$SCRATCH" 2>/dev/null || true
        rm -rf -- "$SCRATCH"
    fi
}
trap cleanup EXIT
trap 'trap - EXIT; cleanup; exit 129' HUP
trap 'trap - EXIT; cleanup; exit 130' INT
trap 'trap - EXIT; cleanup; exit 143' TERM

mkdir -p -- "$OUT/logs" "$SCRATCH/bin" "$SCRATCH/lib" "$SCRATCH/fuzz"
GATES_JSONL="$SCRATCH/gates.jsonl"
: > "$GATES_JSONL"
OVERALL_STATUS="pass"

if [ "$OS" = "Darwin" ]; then
    DEFAULT_LIB_NAME="libsqlite3.0.dylib"
else
    DEFAULT_LIB_NAME="libsqlite3.so.0"
fi

if [ "$BIN_DIR_SET" -eq 1 ]; then
    if [ "$SKIP_BUILD" -eq 0 ]; then
        mkdir -p -- "$BIN_DIR_ARG" "$BIN_DIR_ARG/lib" "$BIN_DIR_ARG/fuzz"
    fi
    DIFF_BIN="$BIN_DIR_ARG/diff_fuzz"
    DST_BIN="$BIN_DIR_ARG/bsqlite_dst"
    SLT_BIN="$BIN_DIR_ARG/slt_runner"
    FUZZ_DIR="$BIN_DIR_ARG/fuzz"
    ABI_BIN="$BIN_DIR_ARG/test_abi"
    DEFAULT_LIB_PATH="$BIN_DIR_ARG/lib/$DEFAULT_LIB_NAME"
elif [ "$SKIP_BUILD" -eq 1 ]; then
    DIFF_BIN="$REPO/target/bsqlite-trust/diff_fuzz"
    DST_BIN="$TRUST_DIR/bsqlite_dst"
    SLT_BIN="$TRUST_DIR/slt_runner"
    FUZZ_DIR="$TRUST_DIR"
    ABI_BIN="$REPO/target/compat-bsqlite/test_abi"
    DEFAULT_LIB_PATH="$REPO/target/compat-bsqlite/$DEFAULT_LIB_NAME"
else
    DIFF_BIN="$SCRATCH/bin/diff_fuzz"
    DST_BIN="$SCRATCH/bin/bsqlite_dst"
    SLT_BIN="$SCRATCH/bin/slt_runner"
    FUZZ_DIR="$SCRATCH/fuzz"
    ABI_BIN="$SCRATCH/bin/test_abi"
    DEFAULT_LIB_PATH="$SCRATCH/lib/$DEFAULT_LIB_NAME"
fi

if [ -n "$LIB_ARG" ]; then
    LIB_PATH=$LIB_ARG
else
    LIB_PATH=$DEFAULT_LIB_PATH
    if [ "$SKIP_BUILD" -eq 1 ] && [ ! -f "$LIB_PATH" ]; then
        die_usage "--skip-build requires --lib PATH or existing $LIB_PATH (or pass --bin-dir DIR from a prior run)"
    fi
fi

if [ "$SKIP_BUILD" -eq 0 ] && [ -z "$CC_BIN" ]; then
    die_usage "required C compiler not found (tried CC, clang-23, clang, cc)"
fi

if [ "$SKIP_BUILD" -eq 1 ]; then
    [ -x "$DIFF_BIN" ] || die_usage "--skip-build requires executable $DIFF_BIN (pass --bin-dir DIR from a prior run, or run build_diff.sh)"
    [ -x "$DST_BIN" ] || die_usage "--skip-build requires executable $DST_BIN (pass --bin-dir DIR from a prior run, or run OUT=$DST_BIN tools/bsqlite-trust/run_dst.sh --selftest-drop-sync)"
fi

LIB_READY=1
DIFF_READY=1
DST_READY=0
FUZZ_READY=0

now_s() {
    date +%s
}

elapsed_since() {
    _es_now=$(now_s)
    _es_diff=$((_es_now - $1))
    if [ "$_es_diff" -lt 0 ]; then
        _es_diff=0
    fi
    printf '%s' "$_es_diff"
}

record_gate() {
    _rg_name=$1
    _rg_status=$2
    _rg_rc=$3
    _rg_elapsed=$4
    _rg_adv=$5
    _rg_metrics=$6
    _rg_log="logs/${_rg_name}.log"
    if [ ! -f "$OUT/$_rg_log" ]; then
        : > "$OUT/$_rg_log"
    fi
    if [ "$_rg_adv" -ne 0 ]; then
        _rg_adv_json="true"
    else
        _rg_adv_json="false"
    fi
    if [ -z "$_rg_metrics" ]; then
        _rg_metrics="{}"
    fi
    if ! printf '%s' "$_rg_metrics" | jq -e 'type == "object"' >/dev/null 2>&1; then
        _rg_metrics="{}"
    fi
    jq -cn \
        --arg name "$_rg_name" \
        --arg status "$_rg_status" \
        --argjson exit_code "$_rg_rc" \
        --argjson elapsed_s "$_rg_elapsed" \
        --argjson advisory "$_rg_adv_json" \
        --arg log_file "$_rg_log" \
        --argjson metrics "$_rg_metrics" \
        '{name: $name, status: $status, exit_code: $exit_code, elapsed_s: $elapsed_s, advisory: $advisory, log_file: $log_file, metrics: $metrics}' \
        >> "$GATES_JSONL"
    if [ "$_rg_status" = "fail" ]; then
        OVERALL_STATUS="fail"
    fi
    printf '[%-13s] %s (rc=%s, %ss)\n' "$_rg_status" "$_rg_name" "$_rg_rc" "$_rg_elapsed"
}

record_skip() {
    _rs_name=$1
    _rs_adv=$2
    _rs_reason=$3
    printf 'skipped: %s\n' "$_rs_reason" > "$OUT/logs/${_rs_name}.log"
    _rs_metrics=$(jq -cn --arg reason "$_rs_reason" '{reason: $reason}')
    record_gate "$_rs_name" "skipped" 0 0 "$_rs_adv" "$_rs_metrics"
}

status_for_rc() {
    _sf_rc=$1
    _sf_adv=$2
    if [ "$_sf_rc" -eq 0 ]; then
        printf 'pass'
    elif [ "$_sf_adv" -ne 0 ]; then
        printf 'advisory_fail'
    else
        printf 'fail'
    fi
}

# Extract a key=VALUE token from a single summary line using strictly safe regexes.
extract_kv_int() {
    _ek_line=$1
    _ek_key=$2
    _ek_val=$(printf '%s\n' "$_ek_line" | awk -v k="$_ek_key" '
        {
            for (i = 1; i <= NF; i++) {
                if (index($i, k "=") == 1) {
                    v = substr($i, length(k) + 2)
                    sub(/[),;:]+$/, "", v)
                    if (v ~ /^[0-9]+$/) { print v; exit }
                }
            }
        }
    ')
    printf '%s' "$_ek_val"
}

extract_kv_num() {
    _en_line=$1
    _en_key=$2
    _en_val=$(printf '%s\n' "$_en_line" | awk -v k="$_en_key" '
        {
            for (i = 1; i <= NF; i++) {
                if (index($i, k "=") == 1) {
                    v = substr($i, length(k) + 2)
                    sub(/[),;:]+$/, "", v)
                    if (v ~ /^[0-9]+(\.[0-9]+)?$/) { print v; exit }
                }
            }
        }
    ')
    printf '%s' "$_en_val"
}

extract_kv_tok() {
    _et_line=$1
    _et_key=$2
    _et_val=$(printf '%s\n' "$_et_line" | awk -v k="$_et_key" '
        {
            for (i = 1; i <= NF; i++) {
                if (index($i, k "=") == 1) {
                    v = substr($i, length(k) + 2)
                    sub(/[),;:]+$/, "", v)
                    if (v ~ /^[A-Za-z0-9_\/-]+$/) { print v; exit }
                }
            }
        }
    ')
    printf '%s' "$_et_val"
}

# Verify sampled crashed disk dumps with stock sqlite3, matching run_dst.sh.
verify_dst_dumps() {
    _vd_dir=$1
    _vd_log=$2
    VDD_CHECKED=0
    VDD_FAILED=0
    [ -d "$_vd_dir" ] || return 0
    if ! command -v sqlite3 >/dev/null 2>&1; then
        printf 'nightly.sh: sqlite3 not found; skipping dump integrity verification\n' >> "$_vd_log"
        return 0
    fi
    for _vd_case in "$_vd_dir"/*; do
        [ -d "$_vd_case" ] || continue
        _vd_name=$(basename -- "$_vd_case")
        case "$_vd_name" in
            e*_c*|dst3_e*_c*|fail|fail_e*) ;;
            *) continue ;;
        esac
        if [ ! -f "$_vd_case/db" ]; then
            if [ -f "$_vd_case/db-wal" ] || [ -f "$_vd_case/db-journal" ] || [ -f "$_vd_case/db-shm" ]; then
                printf 'nightly.sh: sqlite3 FAILED on %s: missing db with orphaned sidecar(s)\n' "$_vd_name" >> "$_vd_log"
                VDD_FAILED=$((VDD_FAILED + 1))
            fi
            continue
        fi
        _vd_chk="$SCRATCH/dump-chk-$VDD_CHECKED"
        mkdir -p -- "$_vd_chk"
        for _vd_f in db db-wal db-journal db-shm; do
            if [ -f "$_vd_case/$_vd_f" ]; then
                cp -- "$_vd_case/$_vd_f" "$_vd_chk/$_vd_f"
                chmod u+w -- "$_vd_chk/$_vd_f" 2>/dev/null || true
            fi
        done
        _vd_rc=0
        _vd_out=$(sqlite3 -init /dev/null -batch -noheader -list "$_vd_chk/db" "PRAGMA integrity_check;" 2>&1) || _vd_rc=$?
        VDD_CHECKED=$((VDD_CHECKED + 1))
        if [ "$_vd_rc" -ne 0 ] || [ "$_vd_out" != "ok" ]; then
            printf 'nightly.sh: sqlite3 integrity_check FAILED on %s (rc=%s): %s\n' "$_vd_name" "$_vd_rc" "$_vd_out" >> "$_vd_log"
            VDD_FAILED=$((VDD_FAILED + 1))
        fi
        rm -rf -- "$_vd_chk"
    done
    printf 'nightly.sh: sqlite3 checked=%s failed=%s\n' "$VDD_CHECKED" "$VDD_FAILED" >> "$_vd_log"
    [ "$VDD_FAILED" -eq 0 ]
}

parse_diff_metrics() {
    _pd_log=$1
    _pd_line=$(grep '^diff_fuzz: seeds=' "$_pd_log" 2>/dev/null | tail -n 1 || true)
    if [ -z "$_pd_line" ]; then
        printf '{}'
        return 0
    fi
    _pd_obj="{}"
    for _pd_k in seeds stmts fast_checks ref_checks tlp_checks integrity_checks skips failures stmts_per_sec; do
        _pd_v=$(extract_kv_int "$_pd_line" "$_pd_k")
        if [ -n "$_pd_v" ]; then
            _pd_obj=$(printf '%s' "$_pd_obj" | jq -c --arg k "$_pd_k" --argjson v "$_pd_v" '. + {($k): $v}')
        fi
    done
    _pd_ms=$(extract_kv_num "$_pd_line" "elapsed_ms")
    if [ -n "$_pd_ms" ]; then
        _pd_obj=$(printf '%s' "$_pd_obj" | jq -c --argjson v "$_pd_ms" '. + {elapsed_ms: $v}')
    fi
    printf '%s' "$_pd_obj"
}

run_diff_gate() {
    _rd_name=$1
    _rd_mode=$2
    _rd_seeds=$3
    _rd_steps=$4
    _rd_adv=$5
    _rd_extra_max=$6
    _rd_log="$OUT/logs/${_rd_name}.log"
    if [ "$LIB_READY" -eq 0 ] || [ "$DIFF_READY" -eq 0 ]; then
        record_skip "$_rd_name" "$_rd_adv" "prerequisite_failed"
        return 0
    fi
    if [ "$_rd_mode" = "ref" ] && [ -z "$REF_LIB" ]; then
        if [ "$_rd_adv" -eq 0 ]; then
            printf 'error: stock libsqlite3 not found (pass --ref-lib PATH)\n' > "$_rd_log"
            record_gate "$_rd_name" "fail" 2 0 0 '{"reason":"ref_lib_not_found"}'
        else
            record_skip "$_rd_name" 1 "ref_lib_not_found"
        fi
        return 0
    fi
    _rd_repro="$OUT/repros/$_rd_name"
    _rd_t0=$(now_s)
    _rd_rc=0
    if [ "$_rd_mode" = "ref" ]; then
        "$DIFF_BIN" --bsqlite "$LIB_PATH" --ref "$REF_LIB" \
            --mode ref --seeds "$_rd_seeds" --steps "$_rd_steps" \
            --max-failures "$_rd_extra_max" --repro-dir "$_rd_repro" \
            > "$_rd_log" 2>&1 || _rd_rc=$?
    else
        "$DIFF_BIN" --bsqlite "$LIB_PATH" \
            --mode "$_rd_mode" --seeds "$_rd_seeds" --steps "$_rd_steps" \
            --repro-dir "$_rd_repro" \
            > "$_rd_log" 2>&1 || _rd_rc=$?
    fi
    _rd_el=$(elapsed_since "$_rd_t0")
    _rd_m=$(parse_diff_metrics "$_rd_log")
    record_gate "$_rd_name" "$(status_for_rc "$_rd_rc" "$_rd_adv")" "$_rd_rc" "$_rd_el" "$_rd_adv" "$_rd_m"
}

run_dst_gate() {
    _rt_name=$1
    _rt_suite=$2
    _rt_epochs=$3
    _rt_steps=$4
    _rt_dump_every=$5
    _rt_max_fail=$6
    _rt_adv=$7
    _rt_log="$OUT/logs/${_rt_name}.log"
    if [ "$DST_READY" -eq 0 ] || [ ! -x "$DST_BIN" ]; then
        record_skip "$_rt_name" "$_rt_adv" "prerequisite_failed"
        return 0
    fi
    _rt_dumps="$SCRATCH/${_rt_name}-dumps"
    _rt_t0=$(now_s)
    _rt_rc=0
    if [ "$_rt_dump_every" -gt 0 ]; then
        mkdir -p -- "$_rt_dumps"
        "$DST_BIN" --suite "$_rt_suite" --epochs "$_rt_epochs" --steps "$_rt_steps" \
            --seed 1 --max-failures "$_rt_max_fail" \
            --dump-dir "$_rt_dumps" --dump-every "$_rt_dump_every" \
            > "$_rt_log" 2>&1 || _rt_rc=$?
    else
        "$DST_BIN" --suite "$_rt_suite" --epochs "$_rt_epochs" --steps "$_rt_steps" \
            --seed 1 --max-failures "$_rt_max_fail" \
            > "$_rt_log" 2>&1 || _rt_rc=$?
    fi
    VDD_CHECKED=0
    VDD_FAILED=0
    if [ "$_rt_dump_every" -gt 0 ]; then
        if ! verify_dst_dumps "$_rt_dumps" "$_rt_log"; then
            if [ "$_rt_rc" -eq 0 ]; then
                _rt_rc=1
            fi
        fi
    fi
    _rt_el=$(elapsed_since "$_rt_t0")
    _rt_line=$(grep -E "^${_rt_suite}: (ok|FAIL) " "$_rt_log" 2>/dev/null | tail -n 1 || true)
    _rt_obj="{}"
    if [ -n "$_rt_line" ]; then
        for _rt_k in epochs steps calls crashes faults unknowns dumps count elapsed_ms; do
            _rt_v=$(extract_kv_int "$_rt_line" "$_rt_k")
            if [ -n "$_rt_v" ]; then
                _rt_obj=$(printf '%s' "$_rt_obj" | jq -c --arg k "$_rt_k" --argjson v "$_rt_v" '. + {($k): $v}')
            fi
        done
        _rt_rh=$(extract_kv_tok "$_rt_line" "reach_hits")
        if [ -n "$_rt_rh" ]; then
            _rt_obj=$(printf '%s' "$_rt_obj" | jq -c --arg v "$_rt_rh" '. + {reach_hits: $v}')
        fi
        _rt_dg=$(extract_kv_tok "$_rt_line" "digest")
        if [ -n "$_rt_dg" ]; then
            _rt_obj=$(printf '%s' "$_rt_obj" | jq -c --arg v "$_rt_dg" '. + {digest: $v}')
        fi
    fi
    if [ "$_rt_dump_every" -gt 0 ]; then
        _rt_obj=$(printf '%s' "$_rt_obj" | jq -c \
            --argjson checked "$VDD_CHECKED" --argjson failed "$VDD_FAILED" \
            '. + {sqlite3_dumps_checked: $checked, sqlite3_dumps_failed: $failed}')
    fi
    record_gate "$_rt_name" "$(status_for_rc "$_rt_rc" "$_rt_adv")" "$_rt_rc" "$_rt_el" "$_rt_adv" "$_rt_obj"
}

run_fuzz_gate() {
    _rf_target=$1
    _rf_rss=$2
    _rf_dict=$3
    _rf_name="fuzz_${_rf_target}"
    _rf_log="$OUT/logs/${_rf_name}.log"
    if [ "$FUZZ_SECONDS" -eq 0 ]; then
        record_skip "$_rf_name" 0 "fuzz_seconds_zero"
        return 0
    fi
    _rf_bin="$FUZZ_DIR/$_rf_name"
    if [ "$FUZZ_READY" -eq 0 ]; then
        record_skip "$_rf_name" 0 "prerequisite_failed"
        return 0
    fi
    if [ ! -x "$_rf_bin" ]; then
        printf 'nightly.sh: missing fuzz binary after build_fuzz succeeded: %s\n' "$_rf_bin" > "$_rf_log"
        record_gate "$_rf_name" "fail" 2 0 0 '{"reason":"missing_fuzz_binary"}'
        return 0
    fi
    _rf_corpus="$SCRATCH/corpus-${_rf_target}"
    mkdir -p -- "$_rf_corpus" "$OUT/repros"
    _rf_t0=$(now_s)
    _rf_rc=0
    if [ -n "$_rf_dict" ] && [ -f "$_rf_dict" ]; then
        "$_rf_bin" -dict="$_rf_dict" -max_total_time="$FUZZ_SECONDS" \
            -rss_limit_mb="$_rf_rss" -timeout=2 \
            -artifact_prefix="$OUT/repros/${_rf_name}-" "$_rf_corpus" \
            > "$_rf_log" 2>&1 || _rf_rc=$?
    else
        "$_rf_bin" -max_total_time="$FUZZ_SECONDS" \
            -rss_limit_mb="$_rf_rss" -timeout=2 \
            -artifact_prefix="$OUT/repros/${_rf_name}-" "$_rf_corpus" \
            > "$_rf_log" 2>&1 || _rf_rc=$?
    fi
    _rf_el=$(elapsed_since "$_rf_t0")
    _rf_obj=$(jq -cn --argjson budget "$FUZZ_SECONDS" '{budget_seconds: $budget}')
    _rf_units=$(awk '/^stat::number_of_executed_units: [0-9]+$/ { v=$2 } END { if (v != "") print v }' "$_rf_log" 2>/dev/null || true)
    _rf_eps=$(awk '/^stat::average_exec_per_sec: [0-9]+$/ { v=$2 } END { if (v != "") print v }' "$_rf_log" 2>/dev/null || true)
    _rf_peak=$(awk '/^stat::peak_rss_mb: [0-9]+$/ { v=$2 } END { if (v != "") print v }' "$_rf_log" 2>/dev/null || true)
    _rf_cov=$(awk '{ for (i=1; i<NF; i++) if ($i=="cov:" && $(i+1) ~ /^[0-9]+$/) v=$(i+1) } END { if (v != "") print v }' "$_rf_log" 2>/dev/null || true)
    _rf_ft=$(awk '{ for (i=1; i<NF; i++) if ($i=="ft:" && $(i+1) ~ /^[0-9]+$/) v=$(i+1) } END { if (v != "") print v }' "$_rf_log" 2>/dev/null || true)
    if [ -n "$_rf_units" ]; then
        _rf_obj=$(printf '%s' "$_rf_obj" | jq -c --argjson v "$_rf_units" '. + {executed_units: $v}')
    fi
    if [ -n "$_rf_eps" ]; then
        _rf_obj=$(printf '%s' "$_rf_obj" | jq -c --argjson v "$_rf_eps" '. + {average_exec_per_sec: $v}')
    fi
    if [ -n "$_rf_peak" ]; then
        _rf_obj=$(printf '%s' "$_rf_obj" | jq -c --argjson v "$_rf_peak" '. + {peak_rss_mb: $v}')
    fi
    if [ -n "$_rf_cov" ]; then
        _rf_obj=$(printf '%s' "$_rf_obj" | jq -c --argjson v "$_rf_cov" '. + {cov: $v}')
    fi
    if [ -n "$_rf_ft" ]; then
        _rf_obj=$(printf '%s' "$_rf_obj" | jq -c --argjson v "$_rf_ft" '. + {ft: $v}')
    fi
    record_gate "$_rf_name" "$(status_for_rc "$_rf_rc" 0)" "$_rf_rc" "$_rf_el" 0 "$_rf_obj"
}

# 1. sh_syntax
t0=$(now_s)
sh_rc=0
sh_count=0
sh_log="$OUT/logs/sh_syntax.log"
: > "$sh_log"
sh_list="$SCRATCH/sh_scripts.list"
find "$TRUST_DIR" -type f -name '*.sh' | LC_ALL=C sort > "$sh_list"
if [ -f "$COMPAT_DIR/build.sh" ]; then
    printf '%s\n' "$COMPAT_DIR/build.sh" >> "$sh_list"
fi
while IFS= read -r f; do
    [ -n "$f" ] || continue
    sh_count=$((sh_count + 1))
    rel=${f#"$REPO"/}
    if sh -n -- "$f" >> "$sh_log" 2>&1; then
        printf 'ok %s\n' "$rel" >> "$sh_log"
    else
        sh_rc=1
        printf 'FAIL %s\n' "$rel" >> "$sh_log"
    fi
done < "$sh_list"
record_gate "sh_syntax" "$(status_for_rc "$sh_rc" 0)" "$sh_rc" "$(elapsed_since "$t0")" 0 \
    "$(jq -cn --argjson n "$sh_count" '{scripts_checked: $n}')"

# 2. build_lib
if [ -n "$LIB_ARG" ] || [ "$SKIP_BUILD" -eq 1 ]; then
    record_skip "build_lib" 0 "prebuilt"
else
    t0=$(now_s)
    rc=0
    BLOOD="$BLOOD_BIN" JOBS="$JOBS" sh "$COMPAT_DIR/build.sh" -o "$LIB_PATH" \
        > "$OUT/logs/build_lib.log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ] || [ ! -f "$LIB_PATH" ]; then
        LIB_READY=0
        [ "$rc" -ne 0 ] || rc=1
    fi
    record_gate "build_lib" "$(status_for_rc "$rc" 0)" "$rc" "$(elapsed_since "$t0")" 0 "{}"
fi

# 3. build_diff
if [ "$SKIP_BUILD" -eq 1 ]; then
    record_skip "build_diff" 0 "prebuilt"
else
    t0=$(now_s)
    rc=0
    sh "$TRUST_DIR/build_diff.sh" -o "$DIFF_BIN" \
        > "$OUT/logs/build_diff.log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ] || [ ! -x "$DIFF_BIN" ]; then
        DIFF_READY=0
        [ "$rc" -ne 0 ] || rc=1
    fi
    record_gate "build_diff" "$(status_for_rc "$rc" 0)" "$rc" "$(elapsed_since "$t0")" 0 "{}"
fi

# 4. diff_selftest_mutate
if [ "$LIB_READY" -eq 0 ] || [ "$DIFF_READY" -eq 0 ]; then
    record_skip "diff_selftest_mutate" 0 "prerequisite_failed"
else
    t0=$(now_s)
    rc=0
    log="$OUT/logs/diff_selftest_mutate.log"
    "$DIFF_BIN" --bsqlite "$LIB_PATH" --selftest-mutate > "$log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
        for _zflag in --seeds --steps --max-failures; do
            _zrc=0
            _zout=$("$DIFF_BIN" --bsqlite "$LIB_PATH" "$_zflag" 0 2>&1) || _zrc=$?
            if [ "$_zrc" -ne 2 ] || ! printf '%s\n' "$_zout" | grep -qF "diff_fuzz: $_zflag must be at least 1"; then
                printf 'diff_selftest_mutate: zero-count guard failed for %s 0 (rc=%s): %s\n' "$_zflag" "$_zrc" "$_zout" >> "$log"
                rc=1
                break
            fi
        done
    fi
    line=$(grep '^selftest-mutate:' "$log" 2>/dev/null | tail -n 1 || true)
    # Strip surrounding parentheses so key=value parsing handles "(orig=48 ... sig=...)".
    clean_line=$(printf '%s' "$line" | tr '()' '  ')
    metrics="{}"
    for k in orig shrunk probes; do
        v=$(extract_kv_int "$clean_line" "$k")
        if [ -n "$v" ]; then
            metrics=$(printf '%s' "$metrics" | jq -c --arg k "$k" --argjson v "$v" '. + {($k): $v}')
        fi
    done
    record_gate "diff_selftest_mutate" "$(status_for_rc "$rc" 0)" "$rc" "$(elapsed_since "$t0")" 0 "$metrics"
fi

# 5. diff_fast, 6. diff_tlp, 7. diff_ref
run_diff_gate "diff_fast" "fast" "$DIFF_FAST_SEEDS" "$DIFF_FAST_STEPS" 0 20
run_diff_gate "diff_tlp" "tlp" "$DIFF_TLP_SEEDS" "$DIFF_TLP_STEPS" 0 20
if [ "$RUN_REF" -eq 1 ]; then
    run_diff_gate "diff_ref" "ref" "$DIFF_REF_SEEDS" "$DIFF_REF_STEPS" "$REF_ADVISORY" 50
fi

# 8. dst_selftest_drop_sync (also builds bsqlite_dst once when not --skip-build)
t0=$(now_s)
rc=0
log="$OUT/logs/dst_selftest_drop_sync.log"
if [ "$SKIP_BUILD" -eq 1 ]; then
    "$DST_BIN" --selftest-drop-sync --seed 1 > "$log" 2>&1 || rc=$?
    DST_READY=1
else
    BLOOD="$BLOOD_BIN" OUT="$DST_BIN" sh "$TRUST_DIR/run_dst.sh" \
        --selftest-drop-sync --seed 1 > "$log" 2>&1 || rc=$?
    if [ -x "$DST_BIN" ]; then
        DST_READY=1
    fi
fi
line=$(grep '^selftest-drop-sync:' "$log" 2>/dev/null | tail -n 1 || true)
metrics="{}"
if [ -n "$line" ]; then
    for k in epoch min_steps elapsed_ms; do
        v=$(extract_kv_int "$line" "$k")
        if [ -n "$v" ]; then
            metrics=$(printf '%s' "$metrics" | jq -c --arg k "$k" --argjson v "$v" '. + {($k): $v}')
        fi
    done
    caught=$(extract_kv_tok "$line" "caught")
    if [ -n "$caught" ]; then
        metrics=$(printf '%s' "$metrics" | jq -c --arg v "$caught" '. + {caught: $v}')
    fi
    digest=$(extract_kv_tok "$line" "digest")
    if [ -n "$digest" ]; then
        metrics=$(printf '%s' "$metrics" | jq -c --arg v "$digest" '. + {digest: $v}')
    fi
fi
record_gate "dst_selftest_drop_sync" "$(status_for_rc "$rc" 0)" "$rc" "$(elapsed_since "$t0")" 0 "$metrics"

# 9. dst2, 10. dst3
if [ "$RUN_DST_FULL" -eq 1 ]; then
    if [ "$PROFILE" = "pr" ]; then
        dst_max_fail=10
    else
        dst_max_fail=20
    fi
    run_dst_gate "dst2" "dst2" "$DST2_EPOCHS" 80 "$DST2_DUMP_EVERY" "$dst_max_fail" "$DST_ADVISORY"
    run_dst_gate "dst3" "dst3" "$DST3_EPOCHS" 64 "$DST3_DUMP_EVERY" "$dst_max_fail" "$DST_ADVISORY"
fi

# 11. test_abi
if [ "$LIB_READY" -eq 0 ]; then
    record_skip "test_abi" 0 "prerequisite_failed"
elif [ "$SKIP_BUILD" -eq 1 ]; then
    if [ -x "$ABI_BIN" ]; then
        t0=$(now_s)
        rc=0
        log="$OUT/logs/test_abi.log"
        "$ABI_BIN" > "$log" 2>&1 || rc=$?
        checks=$(awk '/^PASS abi \([0-9]+ checks\)$/ { gsub(/[^0-9]/, "", $3); print $3; exit }' "$log" 2>/dev/null || true)
        metrics="{}"
        if [ -n "$checks" ]; then
            metrics=$(jq -cn --argjson c "$checks" '{checks: $c}')
        fi
        record_gate "test_abi" "$(status_for_rc "$rc" 0)" "$rc" "$(elapsed_since "$t0")" 0 "$metrics"
    else
        record_skip "test_abi" 0 "skip_build_not_built"
    fi
elif [ ! -f "$COMPAT_DIR/test_abi.c" ]; then
    printf 'nightly.sh: missing %s\n' "$COMPAT_DIR/test_abi.c" > "$OUT/logs/test_abi.log"
    record_gate "test_abi" "fail" 2 0 0 '{"reason":"test_abi_c_missing"}'
elif ! printf '#include <sqlite3.h>\n' | "$CC_BIN" -E -x c - >/dev/null 2>&1; then
    record_skip "test_abi" 0 "sqlite3_h_not_found"
else
    t0=$(now_s)
    rc=0
    log="$OUT/logs/test_abi.log"
    if [ "$BIN_DIR_SET" -eq 1 ]; then
        abi_lib_dir="$BIN_DIR_ARG/lib"
    else
        abi_lib_dir="$SCRATCH/abi-lib"
    fi
    mkdir -p -- "$abi_lib_dir"
    if [ "$LIB_PATH" != "$abi_lib_dir/$DEFAULT_LIB_NAME" ]; then
        ln -sf -- "$LIB_PATH" "$abi_lib_dir/$DEFAULT_LIB_NAME"
    fi
    if [ "$OS" = "Darwin" ]; then
        "$CC_BIN" -std=c11 -O2 -Wall -Wextra -Werror "$COMPAT_DIR/test_abi.c" \
            -L"$abi_lib_dir" -Wl,-rpath,"$abi_lib_dir" \
            "$abi_lib_dir/$DEFAULT_LIB_NAME" -lpthread -o "$ABI_BIN" \
            > "$log" 2>&1 || rc=$?
    else
        "$CC_BIN" -std=c11 -O2 -Wall -Wextra -Werror "$COMPAT_DIR/test_abi.c" \
            -L"$abi_lib_dir" -Wl,-rpath,"$abi_lib_dir" \
            -l:"$DEFAULT_LIB_NAME" -lpthread -o "$ABI_BIN" \
            > "$log" 2>&1 || rc=$?
    fi
    if [ "$rc" -eq 0 ]; then
        "$ABI_BIN" >> "$log" 2>&1 || rc=$?
    fi
    checks=$(awk '/^PASS abi \([0-9]+ checks\)$/ { gsub(/[^0-9]/, "", $3); print $3; exit }' "$log" 2>/dev/null || true)
    metrics="{}"
    if [ -n "$checks" ]; then
        metrics=$(jq -cn --argjson c "$checks" '{checks: $c}')
    fi
    record_gate "test_abi" "$(status_for_rc "$rc" 0)" "$rc" "$(elapsed_since "$t0")" 0 "$metrics"
fi

# 12. build_fuzz & 13. fuzz targets
if [ "$SHOW_FUZZ_GATES" -eq 1 ]; then
    if [ "$FUZZ_SECONDS" -eq 0 ]; then
        record_skip "build_fuzz" 0 "fuzz_seconds_zero"
    elif [ "$SKIP_BUILD" -eq 1 ]; then
        _fb_missing=""
        for _fb_t in record sql image wal_shm; do
            if [ ! -x "$FUZZ_DIR/fuzz_${_fb_t}" ]; then
                _fb_missing="$_fb_missing fuzz_${_fb_t}"
            fi
        done
        if [ -n "$_fb_missing" ]; then
            printf 'nightly.sh: --skip-build missing fuzz binary:%s\n' "$_fb_missing" > "$OUT/logs/build_fuzz.log"
            record_gate "build_fuzz" "fail" 2 0 0 '{"reason":"missing_prebuilt_fuzz_binary"}'
        else
            FUZZ_READY=1
            record_skip "build_fuzz" 0 "prebuilt"
        fi
    else
        t0=$(now_s)
        rc=0
        BLOOD="$BLOOD_BIN" JOBS="$JOBS" sh "$TRUST_DIR/build_fuzz.sh" \
            --target all --out-dir "$FUZZ_DIR" \
            > "$OUT/logs/build_fuzz.log" 2>&1 || rc=$?
        if [ "$rc" -eq 0 ]; then
            _fb_missing=""
            for _fb_t in record sql image wal_shm; do
                if [ ! -x "$FUZZ_DIR/fuzz_${_fb_t}" ]; then
                    _fb_missing="$_fb_missing fuzz_${_fb_t}"
                fi
            done
            if [ -n "$_fb_missing" ]; then
                printf 'nightly.sh: build_fuzz exited 0 but missing:%s\n' "$_fb_missing" >> "$OUT/logs/build_fuzz.log"
                rc=2
            else
                FUZZ_READY=1
            fi
        fi
        record_gate "build_fuzz" "$(status_for_rc "$rc" 0)" "$rc" "$(elapsed_since "$t0")" 0 "{}"
    fi
    run_fuzz_gate "record" 512 ""
    run_fuzz_gate "sql" 1024 "$TRUST_DIR/sql.dict"
    run_fuzz_gate "image" 1024 ""
    run_fuzz_gate "wal_shm" 1024 ""
fi

# 14. sqllogictest
if [ "$RUN_SLT" -eq 1 ]; then
    if [ "$LIB_READY" -eq 0 ]; then
        record_skip "sqllogictest" "$SLT_ADVISORY" "prerequisite_failed"
    elif [ -z "$SLT_DIR_ARG" ] && [ "$WITH_SLT" -eq 0 ]; then
        record_skip "sqllogictest" "$SLT_ADVISORY" "slt_dir_not_provided"
    else
        t0=$(now_s)
        rc=0
        log="$OUT/logs/sqllogictest.log"
        : > "$log"
        if [ -n "$SLT_DIR_ARG" ]; then
            slt_root=$SLT_DIR_ARG
        else
            slt_root="$SCRATCH/slt"
            sh "$TRUST_DIR/fetch_slt.sh" "$slt_root" >> "$log" 2>&1 || rc=$?
        fi
        if [ "$rc" -eq 0 ]; then
            if [ "$SKIP_BUILD" -eq 1 ]; then
                if [ ! -x "$SLT_BIN" ]; then
                    printf 'nightly.sh: --skip-build missing executable %s\n' "$SLT_BIN" >> "$log"
                    rc=2
                fi
            else
                sh "$TRUST_DIR/build_slt.sh" "$SLT_BIN" >> "$log" 2>&1 || rc=$?
            fi
        fi
        slt_json="$SCRATCH/slt-report.json"
        if [ "$rc" -eq 0 ]; then
            if [ -d "$slt_root/test" ]; then
                slt_target="$slt_root/test"
            else
                slt_target=$slt_root
            fi
            "$SLT_BIN" --lib "$LIB_PATH" --allow-unsupported --jobs "$JOBS" \
                --max-failures 50 --json "$slt_json" "$slt_target" \
                >> "$log" 2>&1 || rc=$?
        fi
        el=$(elapsed_since "$t0")
        metrics="{}"
        gate_rc=$rc
        if [ -f "$slt_json" ] && jq -e 'type == "object" and (.total // 0) > 0' "$slt_json" >/dev/null 2>&1; then
            metrics=$(jq -c '{
                files,
                total,
                pass,
                unsupported_feature,
                cascade_skip,
                wrong_result,
                wrong_error,
                trap_or_crash,
                timeout,
                raw_pass_pct,
                supported_pass_pct,
                known_bug_count,
                elapsed_ms
            }' "$slt_json")
            if [ "$STRICT_SLT" -eq 1 ]; then
                if [ "$rc" -le 1 ] && jq -e '
                    (.supported_pass_pct >= 99.99)
                    and (.raw_pass_pct >= 92.0)
                    and (.wrong_result == 0)
                    and (.trap_or_crash == 0)
                    and (.timeout == 0)
                ' "$slt_json" >/dev/null 2>&1; then
                    gate_rc=0
                else
                    [ "$gate_rc" -ne 0 ] || gate_rc=1
                fi
            fi
        else
            [ "$gate_rc" -ne 0 ] || gate_rc=1
        fi
        record_gate "sqllogictest" "$(status_for_rc "$gate_rc" "$SLT_ADVISORY")" "$gate_rc" "$el" "$SLT_ADVISORY" "$metrics"
    fi
fi

# Remove empty repros directory if no gate wrote a reproducer.
rmdir "$OUT/repros" 2>/dev/null || true

COMMIT="unknown"
if command -v git >/dev/null 2>&1; then
    _git_sha=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || true)
    case "$_git_sha" in
        [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*)
            COMMIT=$_git_sha
            ;;
    esac
fi
DATE_UTC=$(date -u '+%Y-%m-%dT%H:%M:%SZ')

jq -n -S \
    --argjson schema_version 1 \
    --arg suite "bsqlite-trust" \
    --arg profile "$PROFILE" \
    --arg commit "$COMMIT" \
    --arg date_utc "$DATE_UTC" \
    --arg overall_status "$OVERALL_STATUS" \
    --slurpfile gates "$GATES_JSONL" \
    '{
        schema_version: $schema_version,
        suite: $suite,
        profile: $profile,
        commit: $commit,
        date_utc: $date_utc,
        overall_status: $overall_status,
        gates: $gates
    }' > "$OUT/summary.json.tmp"
mv -f -- "$OUT/summary.json.tmp" "$OUT/summary.json"

printf 'bsqlite-trust: overall_status=%s profile=%s summary=%s\n' \
    "$OVERALL_STATUS" "$PROFILE" "$OUT/summary.json"

if [ "$OVERALL_STATUS" = "pass" ]; then
    exit 0
fi
exit 1
