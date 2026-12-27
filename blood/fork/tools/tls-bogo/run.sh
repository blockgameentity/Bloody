#!/bin/sh
# tools/tls-bogo/run.sh — build the Blood TLS 1.3 BoGo shim and run BoringSSL's BoGo suite.
#
# Usage:
#   tools/tls-bogo/run.sh [--test PATTERN] [--skip PATTERN] [--strict-xfail] [--fail-on-xpass]
#
# Environment overrides (explicitly setting an empty value fails with exit 2):
#   BLOOD_BIN              Path or command name for `blood` (default: blood)
#   BOGO_SHIM_BIN          Prebuilt shim executable file path (skips `blood build` when set)
#   BOGO_CACHE_DIR         User-private cache dir for the pinned BoringSSL clone (mode 0700;
#                          default: ${XDG_CACHE_HOME:-${HOME}/.cache}/blood-tls-bogo when HOME is
#                          set, or a private temporary directory inside WORKDIR when HOME is unset)
#   BOGO_IDLE_TIMEOUT      Positive Go duration forwarded to BoGo `-idle-timeout` (default: 5s)
#   BOGO_NUM_WORKERS       Positive integer worker count forwarded to BoGo `-num-workers`
#   BOGO_PATCH_RFC5280_SAN Mark generated empty-subject leaf SAN critical in the exported scratch
#                          copy of certs.go; must be 0 or 1 (default: 1)
#   BOGO_STRICT_XFAIL      Exit 1 when any XFailTests entry fails; must be 0 or 1 (default: 0)
#   BOGO_FAIL_ON_XPASS     Exit 1 when any XFailTests entry passes unexpectedly; 0 or 1 (default: 0)
#   BOGO_KEEP_WORKDIR      Keep temporary staging workspace and logs on exit; 0 or 1 (default: 0)
set -eu

BORINGSSL_REPO="https://boringssl.googlesource.com/boringssl"
BORINGSSL_SHA="f825229291043d674fffa6bad2086ebdc2a0b936"
# Total test cases registered by BoGo at BORINGSSL_SHA (BoGo omits DisabledTests from json output).
BORINGSSL_TOTAL_TESTS=8119

usage() {
    awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"
}

die() {
    printf 'tls-bogo: %s\n' "$*" >&2
    exit 1
}

die_config() {
    printf 'tls-bogo: %s\n' "$*" >&2
    exit 2
}

validate_bool() {
    case "$2" in
        0 | 1) return 0 ;;
        *) die_config "$1 must be 0 or 1 (got '$2')" ;;
    esac
}

validate_pos_int() {
    case "$2" in
        '' | 0* | *[!0-9]*) die_config "$1 must be a positive integer (got '$2')" ;;
        *) return 0 ;;
    esac
}

validate_nonneg_int() {
    case "$2" in
        '' | *[!0-9]*) die "invalid non-negative integer for $1: '$2'" ;;
        *) return 0 ;;
    esac
}

validate_duration() {
    val=$2
    case "$val" in
        *ns) num=${val%ns} ;;
        *us) num=${val%us} ;;
        *µs) num=${val%µs} ;;
        *ms) num=${val%ms} ;;
        *s) num=${val%s} ;;
        *m) num=${val%m} ;;
        *h) num=${val%h} ;;
        *) die_config "$1 must be a positive Go duration like 5s or 500ms (got '$val')" ;;
    esac
    case "$num" in
        '' | 0* | *[!0-9]*) die_config "$1 must be a positive Go duration like 5s or 500ms (got '$val')" ;;
    esac
}

resolve_path() {
    p=$1
    rdir=$(dirname -- "$p")
    rbase=$(basename -- "$p")
    cdir=$(CDPATH='' cd -P -- "$rdir" && pwd -P) || return 1
    if [ "$cdir" = "/" ]; then
        printf '/%s\n' "$rbase"
    else
        printf '%s/%s\n' "$cdir" "$rbase"
    fi
}

strip_trailing_slashes() {
    _p=$1
    while :; do
        case "$_p" in
            / | .) break ;;
            */) _p=${_p%/} ;;
            */.) _p=${_p%/.} ;;
            *) break ;;
        esac
        [ -n "$_p" ] || _p="/"
    done
    printf '%s\n' "$_p"
}

check_private_dir() {
    d=$(strip_trailing_slashes "$1")
    case "$d" in
        . | .. | */..) die_config "cache directory must not end in . or ..: $d" ;;
    esac
    if [ -L "$d" ]; then
        die_config "cache directory must not be a symlink: $d"
    fi
    if [ ! -d "$d" ]; then
        die "cache directory does not exist: $d"
    fi
    want_uid=$(id -u)
    got_uid=$(stat -c '%u' -- "$d" 2>/dev/null || stat -f '%u' -- "$d" 2>/dev/null || printf '')
    if [ "$got_uid" != "$want_uid" ]; then
        die_config "cache directory must be owned by uid $want_uid: $d (got '$got_uid')"
    fi
    got_mode=$(stat -c '%a' -- "$d" 2>/dev/null || stat -f '%Lp' -- "$d" 2>/dev/null || printf '')
    case "$got_mode" in
        700 | 0700) ;;
        *) die_config "cache directory must have mode 0700: $d (got '$got_mode')" ;;
    esac
}

# Read environment overrides without `:` so explicit empty strings fail with exit 2.
if [ "${BLOOD_BIN+set}" = "set" ]; then
    [ -n "$BLOOD_BIN" ] || die_config "BLOOD_BIN must not be empty"
else
    BLOOD_BIN="blood"
fi

HAS_SHIM_BIN=0
if [ "${BOGO_SHIM_BIN+set}" = "set" ]; then
    [ -n "$BOGO_SHIM_BIN" ] || die_config "BOGO_SHIM_BIN must not be empty"
    HAS_SHIM_BIN=1
else
    BOGO_SHIM_BIN=""
fi

CACHE_PERSISTENT=1
if [ "${BOGO_CACHE_DIR+set}" = "set" ]; then
    [ -n "$BOGO_CACHE_DIR" ] || die_config "BOGO_CACHE_DIR must not be empty"
elif [ -n "${HOME:-}" ]; then
    BOGO_CACHE_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}/blood-tls-bogo"
else
    BOGO_CACHE_DIR=""
    CACHE_PERSISTENT=0
fi

BOGO_IDLE_TIMEOUT=${BOGO_IDLE_TIMEOUT-5s}
validate_duration BOGO_IDLE_TIMEOUT "$BOGO_IDLE_TIMEOUT"

HAS_NUM_WORKERS=0
if [ "${BOGO_NUM_WORKERS+set}" = "set" ]; then
    validate_pos_int BOGO_NUM_WORKERS "$BOGO_NUM_WORKERS"
    HAS_NUM_WORKERS=1
else
    BOGO_NUM_WORKERS=""
fi

BOGO_PATCH_RFC5280_SAN=${BOGO_PATCH_RFC5280_SAN-1}
BOGO_STRICT_XFAIL=${BOGO_STRICT_XFAIL-0}
BOGO_FAIL_ON_XPASS=${BOGO_FAIL_ON_XPASS-0}
BOGO_KEEP_WORKDIR=${BOGO_KEEP_WORKDIR-0}
validate_bool BOGO_PATCH_RFC5280_SAN "$BOGO_PATCH_RFC5280_SAN"
validate_bool BOGO_STRICT_XFAIL "$BOGO_STRICT_XFAIL"
validate_bool BOGO_FAIL_ON_XPASS "$BOGO_FAIL_ON_XPASS"
validate_bool BOGO_KEEP_WORKDIR "$BOGO_KEEP_WORKDIR"

TEST_FILTER=""
if [ "${BOGO_TEST+set}" = "set" ]; then
    [ -n "$BOGO_TEST" ] || die_config "BOGO_TEST must not be empty"
    TEST_FILTER=$BOGO_TEST
fi

SKIP_FILTER=""
if [ "${BOGO_SKIP+set}" = "set" ]; then
    [ -n "$BOGO_SKIP" ] || die_config "BOGO_SKIP must not be empty"
    SKIP_FILTER=$BOGO_SKIP
fi

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h | --help)
            usage
            exit 0
            ;;
        --test | -test)
            [ "$#" -ge 2 ] || die_config "missing value for $1"
            [ -n "$2" ] || die_config "$1 must not be empty"
            TEST_FILTER=$2
            shift 2
            ;;
        --skip | -skip)
            [ "$#" -ge 2 ] || die_config "missing value for $1"
            [ -n "$2" ] || die_config "$1 must not be empty"
            SKIP_FILTER=$2
            shift 2
            ;;
        --strict-xfail)
            BOGO_STRICT_XFAIL=1
            shift
            ;;
        --fail-on-xpass)
            BOGO_FAIL_ON_XPASS=1
            shift
            ;;
        *)
            die_config "unknown option: $1"
            ;;
    esac
done

SCRIPT_DIR=$(CDPATH='' cd -P -- "$(dirname -- "$0")" && pwd -P) || die "failed to resolve script directory"
REPO_ROOT=$(CDPATH='' cd -P -- "$SCRIPT_DIR/../.." && pwd -P) || die "failed to resolve repository root"
CONFIG_PATH="$SCRIPT_DIR/config.json"

[ -f "$CONFIG_PATH" ] || die "missing $CONFIG_PATH"
[ -d "$REPO_ROOT/std" ] || die "missing $REPO_ROOT/std"
[ -d "$REPO_ROOT/pkg/verify" ] || die "missing $REPO_ROOT/pkg/verify"
[ -d "$REPO_ROOT/pkg/tls" ] || die "missing $REPO_ROOT/pkg/tls"
command -v awk >/dev/null 2>&1 || die "awk is required"
command -v git >/dev/null 2>&1 || die "git is required"
command -v go >/dev/null 2>&1 || die "go is required"
command -v jq >/dev/null 2>&1 || die "jq is required"
command -v tar >/dev/null 2>&1 || die "tar is required"

SHIM_BIN=""
if [ "$HAS_SHIM_BIN" -eq 1 ]; then
    SHIM_BIN=$(resolve_path "$BOGO_SHIM_BIN") || die_config "invalid BOGO_SHIM_BIN: $BOGO_SHIM_BIN"
    [ -f "$SHIM_BIN" ] && [ -x "$SHIM_BIN" ] || die_config "BOGO_SHIM_BIN must be an executable file: $SHIM_BIN"
else
    case "$BLOOD_BIN" in
        */*)
            BLOOD_BIN=$(resolve_path "$BLOOD_BIN") || die_config "invalid BLOOD_BIN: $BLOOD_BIN"
            [ -f "$BLOOD_BIN" ] && [ -x "$BLOOD_BIN" ] || die_config "BLOOD_BIN must be an executable file: $BLOOD_BIN"
            ;;
        *)
            command -v -- "$BLOOD_BIN" >/dev/null 2>&1 || die_config "BLOOD_BIN not found in PATH: $BLOOD_BIN"
            ;;
    esac
fi

if [ "$CACHE_PERSISTENT" -eq 1 ]; then
    BOGO_CACHE_DIR=$(strip_trailing_slashes "$BOGO_CACHE_DIR")
    case "$BOGO_CACHE_DIR" in
        . | .. | */..) die_config "cache directory must not end in . or ..: $BOGO_CACHE_DIR" ;;
    esac
    if [ -L "$BOGO_CACHE_DIR" ]; then
        die_config "cache directory must not be a symlink: $BOGO_CACHE_DIR"
    fi
    (umask 077 && mkdir -p -- "$BOGO_CACHE_DIR") || die "failed to create cache directory: $BOGO_CACHE_DIR"
    check_private_dir "$BOGO_CACHE_DIR"
    BOGO_CACHE_DIR=$(CDPATH='' cd -P -- "$BOGO_CACHE_DIR" && pwd -P) || die "failed to resolve cache directory: $BOGO_CACHE_DIR"
fi

WORKDIR_RAW=""
WORKDIR=""
CLEANED=0

# shellcheck disable=SC2329
cleanup() {
    if [ "$CLEANED" -eq 1 ]; then
        return 0
    fi
    CLEANED=1
    if [ -n "$WORKDIR" ] && [ "$WORKDIR" != "/" ]; then
        if [ "$BOGO_KEEP_WORKDIR" != "1" ]; then
            if [ -d "$WORKDIR/gopath" ]; then
                chmod -R u+w -- "$WORKDIR/gopath" 2>/dev/null || true
            fi
            rm -rf -- "$WORKDIR" || true
        else
            printf 'tls-bogo: kept workdir %s\n' "$WORKDIR" >&2
        fi
    elif [ -n "$WORKDIR_RAW" ] && [ "$WORKDIR_RAW" != "/" ] && [ -d "$WORKDIR_RAW" ]; then
        rm -rf -- "$WORKDIR_RAW" || true
    fi
}

# shellcheck disable=SC2329
on_sig() {
    sig_name=$1
    sig_num=$2
    trap - EXIT HUP INT TERM
    cleanup
    kill -s "$sig_name" "$$" 2>/dev/null || true
    exit $((128 + sig_num))
}

trap cleanup EXIT
trap 'on_sig HUP 1' HUP
trap 'on_sig INT 2' INT
trap 'on_sig TERM 15' TERM

TMP_BASE=${TMPDIR:-/tmp}
WORKDIR_RAW=$(umask 077 && mktemp -d "${TMP_BASE%/}/tls-bogo-run.XXXXXX") || die "failed to create workdir"

if ! WORKDIR=$(CDPATH='' cd -P -- "$WORKDIR_RAW" && pwd -P); then
    if [ -n "$WORKDIR_RAW" ] && [ "$WORKDIR_RAW" != "/" ]; then
        rm -rf -- "$WORKDIR_RAW" || true
    fi
    die "failed to canonicalize workdir: $WORKDIR_RAW"
fi

if [ "$CACHE_PERSISTENT" -eq 0 ]; then
    BOGO_CACHE_DIR=$(umask 077 && mktemp -d "$WORKDIR/cache.XXXXXX") || die "failed to create private temp cache"
fi
if [ -z "${HOME:-}" ]; then
    if [ "${GOCACHE+set}" != "set" ]; then
        GOCACHE="$WORKDIR/gocache"
        export GOCACHE
    fi
    if [ "${GOPATH+set}" != "set" ]; then
        GOPATH="$WORKDIR/gopath"
        export GOPATH
    fi
fi

# 1. Build the Blood shim in a disposable staging workspace (mirrors tools/wycheproof).
if [ "$HAS_SHIM_BIN" -eq 0 ]; then
    STAGE="$WORKDIR/ws"
    mkdir -p -- "$STAGE/pkg" "$STAGE/tools"
    cp -RP -- "$REPO_ROOT/std" "$STAGE/std"
    cp -RP -- "$REPO_ROOT/pkg/verify" "$STAGE/pkg/verify"
    cp -RP -- "$REPO_ROOT/pkg/tls" "$STAGE/pkg/tls"
    cp -RP -- "$SCRIPT_DIR" "$STAGE/tools/tls-bogo"
    rm -rf -- "$STAGE/tools/tls-bogo/.blood"* "$STAGE/pkg/tls/.blood"* "$STAGE/pkg/verify/.blood"* "$STAGE/std/.blood"*
    printf 'Workspace { members: ["std", "pkg/verify", "pkg/tls", "tools/tls-bogo"] }\n' > "$STAGE/workspace.blood"
    SHIM_BIN="$WORKDIR/tls-bogo"
    printf 'tls-bogo: building shim with %s...\n' "$BLOOD_BIN"
    (
        CDPATH='' cd -- "$STAGE" \
            && BLOOD_STD_STORE=0 "$BLOOD_BIN" load --db "$WORKDIR/db" . \
            && BLOOD_STD_STORE=0 "$BLOOD_BIN" build --db "$WORKDIR/db" --release tls_bogo.main -o "$SHIM_BIN"
    ) || die "failed to build tls_bogo.main"
fi

# 2. Fetch the pinned BoringSSL commit into BOGO_CACHE_DIR without mutating its working tree,
#    then export the required runner subtrees into an isolated directory under WORKDIR.
BSSL_DIR="$BOGO_CACHE_DIR/boringssl"
if [ -L "$BSSL_DIR" ]; then
    die_config "cached BoringSSL path must not be a symlink: $BSSL_DIR"
fi
if [ ! -d "$BSSL_DIR/.git" ]; then
    printf 'tls-bogo: cloning BoringSSL (%s) into %s...\n' "$BORINGSSL_SHA" "$BSSL_DIR"
    (umask 077 && git clone --depth 1 --filter=blob:none --no-checkout -- "$BORINGSSL_REPO" "$BSSL_DIR") \
        || die "failed to clone BoringSSL"
fi
git -C "$BSSL_DIR" config --replace-all remote.origin.url "$BORINGSSL_REPO" \
    || die "failed to set BoringSSL remote URL"
if ! git -C "$BSSL_DIR" cat-file -e "${BORINGSSL_SHA}^{commit}" 2>/dev/null; then
    git -C "$BSSL_DIR" fetch --depth 1 -- "$BORINGSSL_REPO" "$BORINGSSL_SHA" \
        || die "failed to fetch BoringSSL commit $BORINGSSL_SHA"
fi
verified_sha=$(git -C "$BSSL_DIR" rev-parse --verify "${BORINGSSL_SHA}^{commit}") \
    || die "failed to verify BoringSSL commit $BORINGSSL_SHA"
[ "$verified_sha" = "$BORINGSSL_SHA" ] || die "BoringSSL pin mismatch: got $verified_sha want $BORINGSSL_SHA"

BSSL_ARCHIVE="$WORKDIR/bssl.tar"
BSSL_EXPORT="$WORKDIR/bssl"
mkdir -p -- "$BSSL_EXPORT"
git -C "$BSSL_DIR" archive --format=tar -o "$BSSL_ARCHIVE" \
    "$BORINGSSL_SHA" -- go.mod go.sum ssl/test/runner util \
    || die "failed to archive BoringSSL at $BORINGSSL_SHA"
(CDPATH='' cd -- "$BSSL_EXPORT" && tar -xf "$BSSL_ARCHIVE") \
    || die "failed to extract BoringSSL archive"
rm -f -- "$BSSL_ARCHIVE"

if [ "$BOGO_PATCH_RFC5280_SAN" = "1" ]; then
    # RFC 5280 §4.2.1.6: an empty certificate subject requires a critical subjectAltName.
    # BoGo's default leaf generator omits the subject and leaves SAN non-critical.
    CERTS_GO="$BSSL_EXPORT/ssl/test/runner/certs.go"
    awk '
        BEGIN { patched = 0 }
        {
            print
            if (!patched && $0 ~ /ext\.AddASN1ObjectIdentifier\(oidSubjectAltName\)/) {
                match($0, /^[ \t]*/)
                ind = substr($0, RSTART, RLENGTH)
                printf "%sif len(subject.Name.ToRDNSequence()) == 0 {\n", ind
                printf "%s\text.AddASN1Boolean(true)\n", ind
                printf "%s}\n", ind
                patched = 1
            }
        }
        END { if (!patched) exit 3 }
    ' "$CERTS_GO" > "$WORKDIR/certs.go.patched" || die "failed to apply RFC 5280 SAN patch to certs.go"
    mv -- "$WORKDIR/certs.go.patched" "$CERTS_GO"
fi

# 3. Execute BoGo with exact ErrorMap matching (no -loose-errors).
RESULTS_JSON="$WORKDIR/results.json"
RUNNER_LOG="$WORKDIR/runner.log"
set -- go test -timeout 10m . \
    -shim-path "$SHIM_BIN" \
    -shim-config "$CONFIG_PATH" \
    -allow-unimplemented \
    -pipe \
    -idle-timeout "$BOGO_IDLE_TIMEOUT" \
    -json-output "$RESULTS_JSON"
if [ "$HAS_NUM_WORKERS" -eq 1 ]; then
    set -- "$@" -num-workers "$BOGO_NUM_WORKERS"
fi
if [ -n "$TEST_FILTER" ]; then
    set -- "$@" -test "$TEST_FILTER"
fi
if [ -n "$SKIP_FILTER" ]; then
    set -- "$@" -skip "$SKIP_FILTER"
fi

printf 'tls-bogo: running BoGo (%s, rfc5280_san_patch=%s)...\n' "$BORINGSSL_SHA" "$BOGO_PATCH_RFC5280_SAN"
runner_rc=0
(CDPATH='' cd -- "$BSSL_EXPORT/ssl/test/runner" && "$@") > "$RUNNER_LOG" 2>&1 || runner_rc=$?

if [ ! -s "$RESULTS_JSON" ]; then
    cat -- "$RUNNER_LOG" >&2
    die "BoGo runner exited ($runner_rc) without writing $RESULTS_JSON"
fi

# 4. Classify results strictly against config.json XFailTests (fails closed on unexpected failures).
SUMMARY_RAW="$WORKDIR/summary.raw"
SUMMARY="$WORKDIR/summary.txt"
jq -r --slurpfile cfg "$CONFIG_PATH" '
    if type != "object" then error("results root is not an object") else . end |
    if (.tests | type) != "object" then error("results .tests is not an object") else . end |
    (if $cfg[0].XFailTests == null then {} else $cfg[0].XFailTests end) as $xf |
    (if $cfg[0].DisabledTests == null then {} else $cfg[0].DisabledTests end) as $dis |
    if ($xf | type) != "object" then error("config XFailTests is not an object") else . end |
    if ($dis | type) != "object" then error("config DisabledTests is not an object") else . end |
    ($dis | keys | length) as $disabled_rules |
    (.tests | to_entries) as $entries |
    ([ $entries[] | select(.value.actual == "PASS") | .key ]) as $pass |
    ([ $entries[] | select(.value.actual == "SKIP") | .key ]) as $skip |
    ([ $entries[] | select(.value.actual == "FAIL") | .key ]) as $fail |
    ([ $entries[] | select(.value.actual != "PASS" and .value.actual != "SKIP" and .value.actual != "FAIL") | .key ]) as $other |
    ([ $fail[] | select($xf[.] != null) ]) as $xfail |
    ([ $fail[] | select($xf[.] == null) ]) as $unexpected |
    ([ $pass[] | select($xf[.] != null) ]) as $xpass |
    "ran=\($entries | length)",
    "passed=\($pass | length)",
    "unimplemented=\($skip | length)",
    "xfail=\($xfail | length)",
    "xpass=\($xpass | length)",
    "failed=\($unexpected | length)",
    "other=\($other | length)",
    "interrupted=\(if .interrupted == true then 1 else 0 end)",
    "disabled_rules=\($disabled_rules)",
    ($unexpected[] | "UNEXPECTED_FAIL\t\(.)"),
    ($xpass[] | "XPASS\t\(.)")
' "$RESULTS_JSON" > "$SUMMARY_RAW" || die "failed to parse $RESULTS_JSON"
tr -d '\r' < "$SUMMARY_RAW" > "$SUMMARY" || die "failed to normalize summary output"

get_stat() {
    awk -F= -v k="$1" '$1 == k { print $2; exit }' "$SUMMARY"
}

ran=$(get_stat ran)
passed=$(get_stat passed)
unimplemented=$(get_stat unimplemented)
xfail=$(get_stat xfail)
xpass=$(get_stat xpass)
failed=$(get_stat failed)
other=$(get_stat other)
interrupted=$(get_stat interrupted)
disabled_rules=$(get_stat disabled_rules)

validate_nonneg_int ran "$ran"
validate_nonneg_int passed "$passed"
validate_nonneg_int unimplemented "$unimplemented"
validate_nonneg_int xfail "$xfail"
validate_nonneg_int xpass "$xpass"
validate_nonneg_int failed "$failed"
validate_nonneg_int other "$other"
validate_nonneg_int interrupted "$interrupted"
validate_nonneg_int disabled_rules "$disabled_rules"

if [ -z "$TEST_FILTER" ] && [ -z "$SKIP_FILTER" ] && [ "$BORINGSSL_TOTAL_TESTS" -ge "$ran" ]; then
    disabled=$((BORINGSSL_TOTAL_TESTS - ran))
    skipped=$((unimplemented + disabled))
else
    disabled="n/a"
    skipped="$unimplemented"
fi

printf 'tls-bogo: passed=%s unimplemented=%s disabled=%s skipped=%s xfail=%s xpass=%s failed=%s other=%s interrupted=%s disabled_rules=%s\n' \
    "$passed" "$unimplemented" "$disabled" "$skipped" "$xfail" "$xpass" "$failed" "$other" "$interrupted" "$disabled_rules"

if [ "$interrupted" -ne 0 ]; then
    cat -- "$RUNNER_LOG" >&2
    die "BoGo reported an interrupted run"
fi

if [ "$other" -ne 0 ]; then
    cat -- "$RUNNER_LOG" >&2
    die "BoGo reported $other test(s) with unrecognized status"
fi

if [ "$ran" -eq 0 ]; then
    die "zero tests ran (check filter or config)"
fi

if [ "$xpass" -gt 0 ]; then
    printf 'tls-bogo: unexpected passes (consider removing from XFailTests):\n' >&2
    awk -F'\t' '$1 == "XPASS" { printf "  - %s\n", $2 }' "$SUMMARY" >&2
fi

if [ "$failed" -gt 0 ]; then
    printf 'tls-bogo: unexpected failures:\n' >&2
    awk -F'\t' '$1 == "UNEXPECTED_FAIL" { print $2 }' "$SUMMARY" | while IFS= read -r tname; do
        printf '  FAIL %s\n' "$tname" >&2
        jq -r --arg t "$tname" '.tests[$t].error // ""' "$RESULTS_JSON" | sed 's/^/    /' | head -n 16 >&2
    done
    exit 1
fi

if [ "$passed" -eq 0 ] && [ "$xfail" -eq 0 ]; then
    die "zero tests passed or xfailed (check filter or shim build)"
fi

if [ "$BOGO_STRICT_XFAIL" = "1" ] && [ "$xfail" -gt 0 ]; then
    die "BOGO_STRICT_XFAIL=1 and $xfail xfail(s) remain"
fi

if [ "$BOGO_FAIL_ON_XPASS" = "1" ] && [ "$xpass" -gt 0 ]; then
    die "BOGO_FAIL_ON_XPASS=1 and $xpass xpass(es) occurred"
fi

if [ "$runner_rc" -ne 0 ]; then
    if [ "$xfail" -gt 0 ] && [ "$runner_rc" -eq 1 ]; then
        if grep -E -q '^(panic:|fatal error:|\*\*\* Test killed)' "$RUNNER_LOG"; then
            cat -- "$RUNNER_LOG" >&2
            die "BoGo runner panicked or was killed (rc=$runner_rc)"
        fi
    else
        cat -- "$RUNNER_LOG" >&2
        die "BoGo runner exited non-zero ($runner_rc) with xfail=$xfail failed=$failed"
    fi
fi

exit 0
