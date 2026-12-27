#!/bin/sh
# Acquire the external oracles used by bench_acid.sh into target/oracle/.
#
#   sh pkg/bsqlite/oracle/bench_acid_fetch.sh
#
# SQLite 3.54.0 is built from the official amalgamation.  The amalgamation zip's
# SHA-256 is pinned below and sqlite3.c is checked against the SHA3-256 published
# in https://sqlite.org/releaselog/3_54_0.html.  Turso is checked against the
# release's own .sha256 file.  DuckDB is copied from PATH (its sqlite_scanner
# extension is installed by DuckDB itself).
#
# Re-running is cheap: existing verified files are kept.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
oracle=${ORACLE_DIR:-"$root/target/oracle"}
download="$oracle/download"
src="$oracle/src"
mkdir -p "$download" "$src"

say() { printf '%s\n' "$*"; }
die() { printf 'bench_acid_fetch: %s\n' "$*" >&2; exit 2; }
need() { command -v "$1" >/dev/null 2>&1 || die "need $1"; }
need curl
need sha256sum
need unzip
need tar
need gcc
need ar
need openssl

SQLITE_VERSION=3.54.0
SQLITE_ZIP=sqlite-amalgamation-3540000.zip
SQLITE_URL=https://sqlite.org/2026/$SQLITE_ZIP
SQLITE_ZIP_SHA256=68e913b0fe8ec6b4e5f391c594a28872884e80d6cd042a1e50c957be46b5aa4d
SQLITE_C_SHA3=8efd453d08a7cfc4c79de5923153036cdc4dcaa254d4f1e617be6a2a98828f9e
SQLITE_SOURCE_ID=be8d059e9a49089ab2dce5ed26dd87aaf598fdc5fbe0b107c0dd758464bcd5e3

TURSO_VERSION=0.8.4
TURSO_TAR=turso_cli-x86_64-unknown-linux-gnu.tar.xz
TURSO_URL=https://github.com/tursodatabase/turso/releases/download/v$TURSO_VERSION/$TURSO_TAR
TURSO_SHA256=8d30a4eb1b9f1d674067cbc13c9f30c33b5448488f1a90e55deafb1c5525793b

# --- SQLite ----------------------------------------------------------------
if [ ! -x "$oracle/sqlite3" ] || ! "$oracle/sqlite3" -version 2>/dev/null | grep -q "^$SQLITE_VERSION "; then
  if [ ! -f "$download/$SQLITE_ZIP" ]; then
    say "download $SQLITE_URL"
    curl -fsSL -o "$download/$SQLITE_ZIP" "$SQLITE_URL"
  fi
  echo "$SQLITE_ZIP_SHA256  $download/$SQLITE_ZIP" | sha256sum -c -
  rm -rf "$src/sqlite-amalgamation-3540000"
  unzip -q "$download/$SQLITE_ZIP" -d "$src"
  dgst=$(openssl dgst -sha3-256 < "$src/sqlite-amalgamation-3540000/sqlite3.c") \
    || die "openssl dgst -sha3-256 failed (need OpenSSL >= 1.1.1)"
  got=${dgst##*= }
  [ "$got" = "$SQLITE_C_SHA3" ] || die "sqlite3.c SHA3-256 mismatch: $got != $SQLITE_C_SHA3"
  say "sqlite3.c SHA3-256 ok: $got"
  A="$src/sqlite-amalgamation-3540000"
  gcc -O2 -fno-lto -c "$A/sqlite3.c" -o "$oracle/sqlite3.o"
  ar rcs "$oracle/libsqlite3.a" "$oracle/sqlite3.o"
  gcc -O2 -fno-lto -o "$oracle/sqlite3" "$A/shell.c" "$oracle/sqlite3.o" -lm -ldl -lpthread
else
  say "SQLite $SQLITE_VERSION already present"
fi
case $("$oracle/sqlite3" -version) in
  "$SQLITE_VERSION "*"$SQLITE_SOURCE_ID"*) ;;
  *) die "sqlite3 version/source id mismatch: $("$oracle/sqlite3" -version)" ;;
esac

# --- Turso -----------------------------------------------------------------
if [ ! -x "$oracle/turso" ] || ! "$oracle/turso" --version 2>/dev/null | grep -q "$TURSO_VERSION"; then
  if [ ! -f "$download/$TURSO_TAR" ]; then
    say "download $TURSO_URL"
    curl -fsSL -o "$download/$TURSO_TAR" "$TURSO_URL"
    curl -fsSL -o "$download/$TURSO_TAR.sha256" "$TURSO_URL.sha256"
  fi
  echo "$TURSO_SHA256  $download/$TURSO_TAR" | sha256sum -c -
  rm -rf "$src/turso"
  mkdir -p "$src/turso"
  tar -xJf "$download/$TURSO_TAR" -C "$src/turso"
  cp "$src/turso/turso_cli-x86_64-unknown-linux-gnu/tursodb" "$oracle/turso"
  chmod +x "$oracle/turso"
else
  say "Turso $TURSO_VERSION already present"
fi

# --- DuckDB ----------------------------------------------------------------
if [ ! -x "$oracle/duckdb" ]; then
  if command -v duckdb >/dev/null 2>&1; then
    cp "$(command -v duckdb)" "$oracle/duckdb"
    chmod +x "$oracle/duckdb"
  else
    say "duckdb not on PATH; skipping (read comparisons will be unavailable)"
  fi
fi
if [ -x "$oracle/duckdb" ]; then
  "$oracle/duckdb" -c "INSTALL sqlite;" >/dev/null 2>&1 || true
  # Keep a copy of the extension next to the binary for provenance.
  ext=$(find "$HOME/.duckdb/extensions" -name sqlite_scanner.duckdb_extension 2>/dev/null | head -1 || true)
  if [ -n "$ext" ]; then
    ver=$("$oracle/duckdb" --version | sed 's/^v\([^ ]*\).*/\1/')
    mkdir -p "$oracle/duckdb_extensions/v$ver/linux_amd64"
    cp "$ext" "$oracle/duckdb_extensions/v$ver/linux_amd64/"
  fi
fi

# --- provenance ------------------------------------------------------------
{
  echo "SQLite:"
  echo "  version: $SQLITE_VERSION"
  echo "  source_id: $SQLITE_SOURCE_ID"
  echo "  zip_url: $SQLITE_URL"
  echo "  zip_sha256: $SQLITE_ZIP_SHA256"
  echo "  sqlite3_c_sha3_256: $SQLITE_C_SHA3"
  echo "  cli_sha256: $(sha256sum "$oracle/sqlite3" | cut -d' ' -f1)"
  echo "  lib_sha256: $(sha256sum "$oracle/libsqlite3.a" | cut -d' ' -f1)"
  echo "Turso:"
  echo "  version: $TURSO_VERSION"
  echo "  tar_url: $TURSO_URL"
  echo "  tar_sha256: $TURSO_SHA256"
  if [ -x "$oracle/turso" ]; then
    echo "  cli_sha256: $(sha256sum "$oracle/turso" | cut -d' ' -f1)"
  fi
  echo "DuckDB:"
  if [ -x "$oracle/duckdb" ]; then
    echo "  version: $("$oracle/duckdb" --version)"
    echo "  cli_sha256: $(sha256sum "$oracle/duckdb" | cut -d' ' -f1)"
    ext=$(find "$oracle/duckdb_extensions" -name sqlite_scanner.duckdb_extension 2>/dev/null | head -1 || true)
    if [ -n "$ext" ]; then
      echo "  sqlite_scanner_sha256: $(sha256sum "$ext" | cut -d' ' -f1)"
    fi
  else
    echo "  unavailable"
  fi
} > "$oracle/VERSIONS.txt"

say "wrote $oracle/VERSIONS.txt"
cat "$oracle/VERSIONS.txt"