#!/bin/sh
# Fetch SQLite's canonical sqllogictest corpus (622 .test files) pinned by
# commit SHA and verified by SHA-256 of the uncompressed tar stream.
#
# Usage: tools/bsqlite-trust/fetch_slt.sh [DEST_DIR]  (default: target/slt)
#
# Upstream note: https://www.sqlite.org/sqllogictest currently sits behind
# Fossil's interactive browser-verification challenge, so non-browser fetches
# pull the canonical Fossil-export Git mirror at github.com/gregrahn/sqllogictest
# (override with SLT_URL; the uncompressed tar SHA-256 is always verified).
set -eu

COMMIT="c93ac416f05635ff5cc490009add936d9753d01d"
GZ_SHA256="0b02c1f4ab85a6c3fc69ace07bb05d24a2b256b99503f78700b2832fb1296b80"
TAR_SHA256="61e9f0d136dd63fabc7ab0114cdd40af1b27851a34c974512358141154afa4a8"
EXPECTED_TEST_COUNT="622"
PREFIX="sqllogictest-${COMMIT}"
DEFAULT_URL="https://github.com/gregrahn/sqllogictest/archive/${COMMIT}.tar.gz"
URL="${SLT_URL:-$DEFAULT_URL}"

usage() {
    cat <<'EOF'
Usage: tools/bsqlite-trust/fetch_slt.sh [DEST_DIR]

Fetches the pinned sqllogictest test/ tree into DEST_DIR (default: target/slt).
Re-runs are a no-op when the marker and test count already match.
Environment:
  SLT_URL   Override download URL (must still match the pinned tar SHA-256).
EOF
}

DEST="target/slt"
case "${1:-}" in
    "") ;;
    -h|--help) usage; exit 0 ;;
    -*)
        printf 'fetch_slt.sh: unknown option: %s\n' "$1" >&2
        usage >&2
        exit 2
        ;;
    *)
        if [ "$#" -gt 1 ]; then
            printf 'fetch_slt.sh: expected at most one DEST_DIR argument\n' >&2
            usage >&2
            exit 2
        fi
        DEST="$1"
        ;;
esac

sha256_stdin() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | awk '{print $1}'
    else
        printf 'fetch_slt.sh: sha256sum or shasum is required\n' >&2
        exit 1
    fi
}

download() {
    src="$1"
    dst="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -q --proto '=https' --tlsv1.2 --max-redirs 5 --connect-timeout 30 --max-time 600 -fLg --retry 3 --retry-delay 2 -o "$dst" -- "$src"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$dst" -- "$src"
    else
        printf 'fetch_slt.sh: curl or wget is required\n' >&2
        exit 1
    fi
}

EXPECTED_MARKER=$(printf 'commit=%s\ntar_sha256=%s\ntest_count=%s\n' \
    "$COMMIT" "$TAR_SHA256" "$EXPECTED_TEST_COUNT")
MARKER="$DEST/.slt-fetched"

if [ -f "$MARKER" ] && [ -d "$DEST/test" ]; then
    CUR_MARKER=$(cat "$MARKER")
    if [ "$CUR_MARKER" = "$EXPECTED_MARKER" ]; then
        CUR_COUNT=$(find "$DEST/test" -type f -name '*.test' | wc -l | tr -d ' ')
        if [ "$CUR_COUNT" = "$EXPECTED_TEST_COUNT" ]; then
            printf 'fetch_slt.sh: %s already up to date (%s, %s .test files)\n' \
                "$DEST" "$COMMIT" "$CUR_COUNT"
            exit 0
        fi
    fi
fi

mkdir -p "$DEST"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/slt-fetch.XXXXXX")
STAGE=""
cleanup() {
    rm -rf "$TMP"
    if [ -n "${STAGE:-}" ]; then
        rm -rf "$STAGE"
    fi
}
trap 'cleanup' EXIT
trap 'trap - EXIT; cleanup; exit 129' HUP
trap 'trap - EXIT; cleanup; exit 130' INT
trap 'trap - EXIT; cleanup; exit 143' TERM

ARCHIVE="$TMP/sqllogictest.tar.gz"
printf 'fetch_slt.sh: downloading %s\n' "$URL"
download "$URL" "$ARCHIVE"

GOT_GZ=$(sha256_stdin < "$ARCHIVE")
if [ "$GOT_GZ" != "$GZ_SHA256" ]; then
    printf 'fetch_slt.sh: note: .tar.gz sha256 differs (%s != %s); checking uncompressed tar stream\n' \
        "$GOT_GZ" "$GZ_SHA256" >&2
fi

GOT_TAR=$(gzip -dc "$ARCHIVE" | sha256_stdin)
if [ "$GOT_TAR" != "$TAR_SHA256" ]; then
    printf 'fetch_slt.sh: SHA-256 mismatch on uncompressed tar stream!\n' >&2
    printf '  expected: %s\n' "$TAR_SHA256" >&2
    printf '  got:      %s\n' "$GOT_TAR" >&2
    exit 1
fi

STAGE=$(mktemp -d "$DEST/.slt-stage.XXXXXX")
printf 'fetch_slt.sh: extracting test/ into %s\n' "$DEST"
tar -xzf "$ARCHIVE" -C "$STAGE" --strip-components=1 \
    "${PREFIX}/test" \
    "${PREFIX}/COPYRIGHT.md" \
    "${PREFIX}/about.wiki"

GOT_COUNT=$(find "$STAGE/test" -type f -name '*.test' | wc -l | tr -d ' ')
if [ "$GOT_COUNT" != "$EXPECTED_TEST_COUNT" ]; then
    printf 'fetch_slt.sh: expected %s .test files, got %s\n' \
        "$EXPECTED_TEST_COUNT" "$GOT_COUNT" >&2
    exit 1
fi

rm -rf "$DEST/test" "$DEST/COPYRIGHT.md" "$DEST/about.wiki" "$MARKER"
mv "$STAGE/test" "$DEST/test"
mv "$STAGE/COPYRIGHT.md" "$DEST/COPYRIGHT.md"
mv "$STAGE/about.wiki" "$DEST/about.wiki"
printf '%s\n' "$EXPECTED_MARKER" > "$MARKER"

printf 'fetch_slt.sh: verified %s (%s .test files, tar sha256 %s)\n' \
    "$DEST" "$GOT_COUNT" "$TAR_SHA256"
