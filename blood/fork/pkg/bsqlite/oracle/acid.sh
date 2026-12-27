#!/bin/sh
# Linux and Apple Darwin interop and crash oracle. Drives the pinned sqlite3
# executable and bsqlite CLI via the pure-Blood runner in acid/.
#
# Usage:
#   sh pkg/bsqlite/oracle/acid.sh BSQLITE SQLITE3
#
# Environment:
#   BLOOD  Compiler binary (default: blood on PATH)
#   OUT    Optional path to keep the compiled oracle binary
set -eu
unset CDPATH

BSQLITE_ARG="${1:?usage: acid.sh bsqlite sqlite3}"
SQLITE3_ARG="${2:?missing sqlite3}"

CALL_DIR=$(pwd)
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)

abspath() {
    p=$1
    case "$p" in
        /*) ;;
        *) p="${CALL_DIR%/}/$p" ;;
    esac
    awk -v p="$p" 'BEGIN {
        n = split(p, a, "/")
        k = 0
        for (i = 1; i <= n; i++) {
            if (a[i] == "" || a[i] == ".") continue
            if (a[i] == "..") { if (k > 0) k--; continue }
            s[++k] = a[i]
        }
        out = ""
        for (i = 1; i <= k; i++) out = out "/" s[i]
        print (out == "" ? "/" : out)
    }'
}

BSQLITE=$(abspath "$BSQLITE_ARG")
SQLITE3=$(abspath "$SQLITE3_ARG")

if [ -z "${BLOOD:-}" ]; then
    if command -v blood >/dev/null 2>&1; then
        BLOOD=blood
    else
        printf 'acid.sh: set BLOOD or put blood on PATH\n' >&2
        exit 1
    fi
fi
case "$BLOOD" in
    /*) ;;
    */*) BLOOD=$(abspath "$BLOOD") ;;
esac
if ! command -v "$BLOOD" >/dev/null 2>&1; then
    printf 'acid.sh: BLOOD compiler not found or not executable: %s\n' "$BLOOD" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-acid-build.XXXXXX")
cleanup() {
    chmod -R u+w "$TMP" 2>/dev/null || true
    rm -rf "$TMP"
}
trap cleanup EXIT
trap 'trap - EXIT; cleanup; exit 129' HUP
trap 'trap - EXIT; cleanup; exit 130' INT
trap 'trap - EXIT; cleanup; exit 143' TERM

if [ -n "${OUT:-}" ]; then
    BIN=$(abspath "$OUT")
    mkdir -p "$(dirname -- "$BIN")"
else
    BIN="$TMP/bsqlite-acid"
fi

DB="$TMP/db"
WS="$TMP/ws"
mkdir -p "$DB" "$WS/pkg/bsqlite/oracle"
cp -R "$ROOT/std" "$WS/std"
cp -R "$SCRIPT_DIR/acid" "$WS/pkg/bsqlite/oracle/acid"
printf 'Workspace { members: ["std", "pkg/bsqlite/oracle/acid"] }\n' >"$WS/workspace.blood"

cd -- "$WS"
"$BLOOD" --db "$DB" build --dev bsqlite.acid.main -o "$BIN"

cd -- "$CALL_DIR"
rc=0
"$BIN" "$BSQLITE" "$SQLITE3" || rc=$?
exit "$rc"