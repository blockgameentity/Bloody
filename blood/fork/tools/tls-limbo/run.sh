#!/bin/sh
# Fetch (or reuse) pinned C2SP/x509-limbo limbo.json, stage it into a private directory,
# verify SHA-256, build tools/tls-limbo if needed, and run against skips.tsv and xfail.tsv.
set -eu

LIMBO_REV="5a527272010712a5f27ba70eaacb3cc3e72f30cd"
LIMBO_SHA256="5251fb2c621b3d3e46fb2ed618ee4a93097751479eb2d234306d487d99fac540"
LIMBO_URL="https://raw.githubusercontent.com/C2SP/x509-limbo/${LIMBO_REV}/limbo.json"

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH='' cd -- "${SCRIPT_DIR}/../.." && pwd)

BLOOD_BIN="${BLOOD:-blood}"
RUNNER_BIN=""
LIMBO_FILE=""
CACHE_DIR=""
CACHE_DIR_SET=0
SKIPS_FILE="${SCRIPT_DIR}/skips.tsv"
XFAIL_FILE="${SCRIPT_DIR}/xfail.tsv"

usage() {
    cat <<'EOF'
usage: tools/tls-limbo/run.sh [options] [-- <tls-limbo args>]
  --limbo FILE      Use an existing limbo.json (staged privately; SHA-256 verified)
  --cache-dir DIR   Cache downloaded limbo.json under DIR
                    (default: ${XDG_CACHE_HOME:-${HOME}/.cache}/tls-limbo when HOME is set,
                    or a private temporary directory removed on exit when HOME is unset)
  --blood BIN       Blood compiler binary (default: $BLOOD or blood)
  --bin FILE        Use a prebuilt tls-limbo binary (skip staging/build)
  --skips FILE      Override skips.tsv path
  --xfail FILE      Override xfail.tsv path
  -h, --help        Show this message
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --limbo)
            [ "$#" -ge 2 ] || { echo "tls-limbo: missing value for --limbo" >&2; exit 2; }
            LIMBO_FILE="$2"
            shift 2
            ;;
        --cache-dir)
            [ "$#" -ge 2 ] || { echo "tls-limbo: missing value for --cache-dir" >&2; exit 2; }
            [ -n "$2" ] || { echo "tls-limbo: --cache-dir must not be empty" >&2; exit 2; }
            CACHE_DIR="$2"
            CACHE_DIR_SET=1
            shift 2
            ;;
        --blood)
            [ "$#" -ge 2 ] || { echo "tls-limbo: missing value for --blood" >&2; exit 2; }
            BLOOD_BIN="$2"
            shift 2
            ;;
        --bin)
            [ "$#" -ge 2 ] || { echo "tls-limbo: missing value for --bin" >&2; exit 2; }
            RUNNER_BIN="$2"
            shift 2
            ;;
        --skips)
            [ "$#" -ge 2 ] || { echo "tls-limbo: missing value for --skips" >&2; exit 2; }
            SKIPS_FILE="$2"
            shift 2
            ;;
        --xfail)
            [ "$#" -ge 2 ] || { echo "tls-limbo: missing value for --xfail" >&2; exit 2; }
            XFAIL_FILE="$2"
            shift 2
            ;;
        --)
            shift
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            break
            ;;
    esac
done

verify_sha256() {
    file="$1"
    want="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        sum_out=$(sha256sum -- "$file") || {
            echo "tls-limbo: sha256sum failed for $file" >&2
            return 1
        }
    elif command -v shasum >/dev/null 2>&1; then
        sum_out=$(shasum -a 256 -- "$file") || {
            echo "tls-limbo: shasum failed for $file" >&2
            return 1
        }
    else
        echo "tls-limbo: neither sha256sum nor shasum is available" >&2
        exit 1
    fi
    got="${sum_out%%[[:space:]]*}"
    [ "$got" = "$want" ] || {
        echo "tls-limbo: sha256 mismatch for $file: got $got want $want" >&2
        return 1
    }
}

# Keep pinned commit and digest in lockstep with main.blood.
grep -Fq "pub const LIMBO_REV: str = \"${LIMBO_REV}\"" "${SCRIPT_DIR}/main.blood" || {
    echo "tls-limbo: LIMBO_REV in run.sh drifted from main.blood" >&2
    exit 1
}
grep -Fq "pub const LIMBO_SHA256: str = \"${LIMBO_SHA256}\"" "${SCRIPT_DIR}/main.blood" || {
    echo "tls-limbo: LIMBO_SHA256 in run.sh drifted from main.blood" >&2
    exit 1
}

WORK=""
TMP_DL=""
cleanup() {
    if [ -n "$TMP_DL" ] && [ -e "$TMP_DL" ]; then
        rm -f -- "$TMP_DL"
    fi
    if [ -n "$WORK" ] && [ -d "$WORK" ]; then
        rm -rf -- "$WORK"
    fi
}
on_signal() {
    sig_code="$1"
    trap - EXIT HUP INT TERM
    cleanup
    exit "$sig_code"
}
trap cleanup EXIT
trap 'on_signal 129' HUP
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

WORK=$(mktemp -d "${TMPDIR:-/tmp}/tls-limbo-ws.XXXXXX")
chmod 700 -- "$WORK"
STAGED_LIMBO="${WORK}/limbo.json"

if [ -n "$LIMBO_FILE" ]; then
    [ -f "$LIMBO_FILE" ] || { echo "tls-limbo: file not found: $LIMBO_FILE" >&2; exit 1; }
    cp -- "$LIMBO_FILE" "$STAGED_LIMBO"
    verify_sha256 "$STAGED_LIMBO" "$LIMBO_SHA256"
else
    if [ "$CACHE_DIR_SET" -eq 0 ]; then
        if [ -n "${HOME:-}" ]; then
            CACHE_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}/tls-limbo"
            mkdir -p -- "$CACHE_DIR"
        else
            CACHE_DIR=$(mktemp -d "${WORK}/cache.XXXXXX")
        fi
    else
        mkdir -p -- "$CACHE_DIR"
    fi
    CACHE_FILE="${CACHE_DIR}/limbo-${LIMBO_REV}.json"
    staged_ok=0
    if [ -f "$CACHE_FILE" ]; then
        cp -- "$CACHE_FILE" "$STAGED_LIMBO"
        if verify_sha256 "$STAGED_LIMBO" "$LIMBO_SHA256" 2>/dev/null; then
            staged_ok=1
        fi
    fi
    if [ "$staged_ok" -eq 0 ]; then
        TMP_DL=$(mktemp "${CACHE_DIR}/limbo.tmp.XXXXXX")
        curl -fsSL -o "$TMP_DL" -- "$LIMBO_URL"
        verify_sha256 "$TMP_DL" "$LIMBO_SHA256"
        mv -- "$TMP_DL" "$CACHE_FILE"
        TMP_DL=""
        cp -- "$CACHE_FILE" "$STAGED_LIMBO"
        verify_sha256 "$STAGED_LIMBO" "$LIMBO_SHA256"
    fi
fi

if [ -z "$RUNNER_BIN" ]; then
    mkdir -p -- "${WORK}/pkg" "${WORK}/tools"
    cp -R -- "${REPO_ROOT}/std" "${WORK}/std"
    cp -R -- "${REPO_ROOT}/pkg/verify" "${WORK}/pkg/verify"
    cp -R -- "${REPO_ROOT}/pkg/tls" "${WORK}/pkg/tls"
    cp -R -- "${SCRIPT_DIR}" "${WORK}/tools/tls-limbo"
    printf 'Workspace { members: ["std", "pkg/verify", "pkg/tls", "tools/tls-limbo"] }\n' > "${WORK}/workspace.blood"
    (
        CDPATH='' cd -- "$WORK"
        export BLOOD_STD_STORE=0
        export BLOOD_OBJ_CACHE="${BLOOD_OBJ_CACHE:-0}"
        "$BLOOD_BIN" load --db .db .
        "$BLOOD_BIN" build --db .db tls_limbo.main -o tls-limbo
    )
    RUNNER_BIN="${WORK}/tls-limbo"
fi

"$RUNNER_BIN" --limbo "$STAGED_LIMBO" --skips "$SKIPS_FILE" --xfail "$XFAIL_FILE" "$@"
