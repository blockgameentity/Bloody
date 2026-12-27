#!/bin/sh
# Generate the deterministic fixtures, write scripts and expected TSVs for
# bench_acid.sh.
#
#   sh pkg/bsqlite/oracle/bench_acid_gen.sh
#
# All generated paths are under target/oracle/:
#   fixtures/items.db      400k-row read snapshot (REAL score, bucket index, kinds)
#   fixtures/payload-96.db one-row 96 MiB text payload fixture
#   fixtures/bulk_base.db  empty indexed items table for the 100k bulk insert
#   fixtures/auto_base.db  empty table with no secondary indexes for autocommit
#   fixtures/index_base.db 20k seeded rows + indexes for indexed/mixed writes
#   workloads/*.sql        five write workloads at NORMAL and FULL
#   expected/*.tsv         reference TSV for all seven read metrics
#   SHA256SUMS             every generated artifact
# The in-process benchmark client is generated and compiled here as well.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
oracle=${ORACLE_DIR:-"$root/target/oracle"}
sqlite=${SQLITE:-"$oracle/sqlite3"}
fixtures=${FIXTURES:-"$oracle/fixtures"}
workloads=${WORKLOADS:-"$oracle/workloads"}
expected=${EXPECTED:-"$oracle/expected"}
queries="$root/pkg/bsqlite/oracle/bench_acid_queries.tsv"
helper_src="$oracle/bench_acid_lib.c"
helper="$oracle/bench_acid_lib"

say() { printf '%s\n' "$*"; }
die() { printf 'bench_acid_gen: %s\n' "$*" >&2; exit 2; }

[ -x "$sqlite" ] || die "missing $sqlite (run pkg/bsqlite/oracle/bench_acid_fetch.sh)"
version=$("$sqlite" -version 2>/dev/null | sed 's/ .*//')
[ "$version" = "3.54.0" ] || die "$sqlite is SQLite $version, need 3.54.0"
[ -f "$queries" ] || die "missing $queries"

mkdir -p "$fixtures" "$workloads" "$expected"
rm -f "$fixtures"/*.db "$fixtures"/*.db-wal "$fixtures"/*.db-shm
rm -f "$workloads"/*.sql "$expected"/*.tsv "$expected"/manifest.tsv

# --- read snapshot, matching the published read fixture -----------
# 400,000 rows: bucket 0..9999 (indexed equality), kind 0..6 (seven-row join),
# REAL score built from binary fractions, val, and a name that is NULL every
# 1000th row.  kinds has the seven labels used by the join.
"$sqlite" "$fixtures/items.db" <<'SQL'
PRAGMA page_size=4096;
CREATE TABLE items(id INTEGER PRIMARY KEY, bucket INT, kind INT, score REAL, val INT, name TEXT);
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<400000)
INSERT INTO items SELECT i, i%10000, i%7, ((i*37)%4000)/4.0, (i*7919)%1000003-500000,
    CASE WHEN i%1000<>0 THEN 'row'||(i%997) END FROM n;
CREATE INDEX bucket_idx ON items(bucket);
CREATE TABLE kinds(k INT PRIMARY KEY, label TEXT);
INSERT INTO kinds VALUES (0,'a'),(1,'b'),(2,'c'),(3,'d'),(4,'e'),(5,'f'),(6,'g');
SQL

# --- 96 MiB single-row text payload ---------------------------------------
"$sqlite" "$fixtures/payload-96.db" <<'SQL'
PRAGMA page_size=4096;
CREATE TABLE payload(id INTEGER PRIMARY KEY, body TEXT, marker INT);
INSERT INTO payload VALUES(1,printf('%.*c',100663296,'x'),73);
SQL

# --- write bases -----------------------------------------------------------
# No REFERENCES clauses and no foreign_keys pragma anywhere: bsqlite does not
# accept them.  parent exists only so the driver can run an explicit orphan
# check; the bulk fixture keeps both secondary indexes so the 100k insert pays
# index maintenance.
"$sqlite" "$fixtures/bulk_base.db" <<'SQL'
PRAGMA page_size=4096;
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE parent(id INTEGER PRIMARY KEY, tag TEXT NOT NULL UNIQUE);
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < 1024)
INSERT INTO parent SELECT i, 'p' || printf('%04d', i) FROM n;
CREATE TABLE items(id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL, v INTEGER NOT NULL, s TEXT NOT NULL);
CREATE INDEX idx_items_parent ON items(parent_id);
CREATE INDEX idx_items_v ON items(v);
PRAGMA wal_checkpoint(TRUNCATE);
SQL

"$sqlite" "$fixtures/auto_base.db" <<'SQL'
PRAGMA page_size=4096;
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE items(id INTEGER PRIMARY KEY, v INTEGER NOT NULL, s TEXT NOT NULL);
PRAGMA wal_checkpoint(TRUNCATE);
SQL

"$sqlite" "$fixtures/index_base.db" <<'SQL'
PRAGMA page_size=4096;
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE parent(id INTEGER PRIMARY KEY, tag TEXT NOT NULL UNIQUE);
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < 1024)
INSERT INTO parent SELECT i, 'p' || printf('%04d', i) FROM n;
CREATE TABLE items(id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL, v INTEGER NOT NULL, s TEXT NOT NULL);
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < 20000)
INSERT INTO items
  SELECT i, (i%1024)+1, (i*31)%10000 - 5000, 'seed' || printf('%06d', i) FROM n;
CREATE INDEX idx_items_parent ON items(parent_id);
CREATE INDEX idx_items_v ON items(v);
PRAGMA wal_checkpoint(TRUNCATE);
SQL

for db in bulk_base auto_base index_base; do
  rm -f "$fixtures/$db.db-wal" "$fixtures/$db.db-shm"
  mode=$("$sqlite" "$fixtures/$db.db" 'PRAGMA journal_mode;')
  [ "$mode" = "wal" ] || die "$db.db is not WAL (got $mode)"
done

# --- workload scripts ------------------------------------------------------
mkdir -p "$workloads"
LC_ALL=C OUT="$workloads" awk '
BEGIN {
  out = ENVIRON["OUT"]
  tail = "PRAGMA wal_checkpoint(TRUNCATE);\n"
  nmodes = split("normal full", modes, " ")
  for (m = 1; m <= nmodes; m++) {
    mode = modes[m]
    hdr = "PRAGMA journal_mode=WAL;\nPRAGMA synchronous=" toupper(mode) ";\nPRAGMA wal_autocheckpoint=0;\n"

    # 100,000 rows, one literal statement. Keep the list on one line so
    # interactive shells do not re-parse an unfinished command per row.
    # bulk_base.db has idx_items_parent and idx_items_v, so index maintenance
    # is part of the measurement.
    f = out "/bulk100k_" mode ".sql"
    printf "%sBEGIN IMMEDIATE;\nINSERT INTO items(id,parent_id,v,s) VALUES\n", hdr > f
    for (i = 200001; i <= 300000; i++) {
      if (i > 200001) printf "," > f
      printf "(%d,%d,%d,\047bulk%06d\047)", i, (i % 1024) + 1, i, i > f
    }
    printf ";\nCOMMIT;\n%s", tail > f
    close(f)

    # 1,000 single-row INSERT statements, each its own transaction, against
    # auto_base.db: a fresh table with no secondary indexes.
    f = out "/autocommit1k_" mode ".sql"
    printf "%s", hdr > f
    for (i = 300001; i <= 301000; i++) {
      printf "INSERT INTO items(id,v,s) VALUES (%d,%d,\047auto%06d\047);\n", i, i, i > f
    }
    printf "%s", tail > f
    close(f)

    # Indexed UPDATE only: rowid updates plus secondary-index (parent_id)
    # updates, one transaction, indexes retained.
    # Blank line after header matches the original generated bytes and SHA256SUMS.
    f = out "/indexed_update_" mode ".sql"
    printf "%s\nBEGIN IMMEDIATE;\n", hdr > f
    for (i = 1; i <= 2000; i++) {
      printf "UPDATE items SET v = v + 1 WHERE id = %d;\n", i > f
    }
    for (i = 1; i <= 1000; i++) {
      printf "UPDATE items SET v = v + 2 WHERE parent_id = %d;\n", i > f
    }
    printf "COMMIT;\n%s", tail > f
    close(f)

    # Indexed DELETE only: rowid deletes plus secondary-index (v) deletes.
    # Blank line after header matches the original generated bytes and SHA256SUMS.
    f = out "/indexed_delete_" mode ".sql"
    printf "%s\nBEGIN IMMEDIATE;\n", hdr > f
    for (i = 19001; i <= 20000; i++) {
      printf "DELETE FROM items WHERE id = %d;\n", i > f
    }
    for (i = 15001; i <= 16000; i++) {
      printf "DELETE FROM items WHERE v = %d;\n", (i * 31) % 10000 - 5000 > f
    }
    printf "COMMIT;\n%s", tail > f
    close(f)

    # Mixed script: five committed batches against index_base.db, each
    # inserting, updating and deleting by indexed key, and reading an
    # aggregate.  Indexes are retained.
    # Blank line after header matches the original generated bytes and SHA256SUMS.
    f = out "/mixed_" mode ".sql"
    printf "%s\n", hdr > f
    for (b = 0; b < 5; b++) {
      printf "BEGIN IMMEDIATE;\nINSERT INTO items(id,parent_id,v,s) VALUES\n" > f
      for (j = 0; j < 200; j++) {
        i = 400001 + b * 200 + j
        printf "(%d,%d,%d,\047mix%06d\047)%s\n", i, (i % 1024) + 1, i, i, (j < 199 ? "," : ";") > f
      }
      for (j = 0; j < 100; j++) {
        i = b * 100 + j + 1
        printf "UPDATE items SET v = v + 3, s = s || \047+\047 WHERE id = %d;\n", i > f
      }
      for (j = 0; j < 50; j++) {
        i = 12001 + b * 50 + j
        printf "DELETE FROM items WHERE v = %d;\n", (i * 31) % 10000 - 5000 > f
      }
      printf "SELECT COUNT(*), COALESCE(SUM(v),0) FROM items WHERE parent_id BETWEEN 10 AND 20;\nCOMMIT;\n" > f
    }
    printf "%s", tail > f
    close(f)
  }
}
'

# --- expected read TSVs ----------------------------------------------------
tmp=$(mktemp -d "$expected/.tmp.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

tab=$(printf '\t')
manifest_tmp="$tmp/manifest.tsv"
err_tmp="$tmp/sqlite.err"
sorted_tmp="$tmp/sorted.tsv"
: > "$manifest_tmp"

while IFS= read -r line || [ -n "$line" ]; do
  trimmed=$(printf '%s' "$line" | tr -d ' \t\r\013\014')
  [ -n "$trimmed" ] || continue
  case "$line" in
    *"$tab"*"$tab"*) ;;
    *) die "malformed query line: $line" ;;
  esac
  name=${line%%"$tab"*}
  rest=${line#*"$tab"}
  fixture=${rest%%"$tab"*}
  sql=${rest#*"$tab"}
  db="$fixtures/$fixture"
  out_path="$expected/$name.tsv"
  if ! "$sqlite" -init /dev/null -readonly -batch -noheader \
      -list -separator "$tab" "$db" "$sql" >"$out_path" 2>"$err_tmp"; then
    err=$(cat "$err_tmp")
    die "expected $name failed: $err"
  fi
  nbytes=$(wc -c < "$out_path" | tr -d ' \t')
  sha=$(sha256sum < "$out_path" | cut -d' ' -f1)
  if [ "$nbytes" -eq 0 ]; then
    sorted_sha=$sha
  else
    LC_ALL=C sort "$out_path" > "$sorted_tmp"
    sorted_bytes=$(wc -c < "$sorted_tmp" | tr -d ' \t')
    if [ "$sorted_bytes" -le 1 ]; then
      sorted_sha=$(sha256sum < /dev/null | cut -d' ' -f1)
    else
      sorted_sha=$(head -c "$((sorted_bytes - 1))" "$sorted_tmp" | sha256sum | cut -d' ' -f1)
    fi
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$fixture" "$nbytes" "$sha" "$sorted_sha" >> "$manifest_tmp"
  printf 'expected %-16s %9s bytes  %.16s\n' "$name" "$nbytes" "$sha"
done < "$queries"

mv "$manifest_tmp" "$expected/manifest.tsv"
rm -rf "$tmp"
trap - EXIT INT TERM

# --- in-process libsqlite3 runner ------------------------------------------
cat > "$helper_src" <<'BENCH_CLIENT'
/*
 * bench_acid_lib.c - in-process libSQLite half of the bsqlite ACID benchmark.
 *
 * Built against the SQLite 3.54.0 amalgamation in target/oracle and linked
 * statically with target/oracle/libsqlite3.a.  It is deliberately small: the
 * driver owns timing, cache eviction and statistics, this program only gives
 * the same SQL a libsqlite3 execution path with the same textual output as
 * the sqlite3 shell's list mode.
 *
 *   bench_acid_lib DB SQL              run one read statement, print TSV rows
 *   bench_acid_lib --exec DB FILE      run every statement in FILE
 *
 * Read mode opens the database read-only.  Exec mode opens read-write and
 * feeds the whole file (PRAGMAs, BEGIN/COMMIT and all) to sqlite3_exec.
 */
#include "sqlite3.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static long long now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) abort();
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* Measured separately from wall time: statement preparation through
 * rendering, with the connection already open and all input in memory. */
static int report_core(long long start) {
    if (fflush(stdout) != 0) return 1;
    fprintf(stderr, "sqlite_core_ns=%lld\n", now_ns() - start);
    return 0;
}

static int fail(const char *what, const char *detail) {
    fprintf(stderr, "bench_acid_lib: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    return 1;
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    long n;
    char *buf;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    n = ftell(f);
    if (n < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = 0;
    fclose(f);
    return buf;
}

static int run_read(const char *db_path, const char *sql) {
    sqlite3 *db = NULL;
    sqlite3_stmt *st = NULL;
    int rc;
    int first = 1;

    rc = sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READONLY, NULL);
    if (rc != SQLITE_OK) {
        int e = fail("open", db ? sqlite3_errmsg(db) : sqlite3_errstr(rc));
        sqlite3_close(db);
        return e;
    }
    sqlite3_busy_timeout(db, 5000);

    long long start = now_ns();
    rc = sqlite3_prepare_v2(db, sql, -1, &st, NULL);
    if (rc != SQLITE_OK) {
        int e = fail("prepare", sqlite3_errmsg(db));
        sqlite3_finalize(st);
        sqlite3_close(db);
        return e;
    }
    if (!st) return fail("prepare", "empty statement");

    while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
        int i;
        int n = sqlite3_column_count(st);
        if (!first) putchar('\n');
        first = 0;
        for (i = 0; i < n; i++) {
            const unsigned char *text;
            if (i) putchar('\t');
            text = sqlite3_column_text(st, i);
            if (text) fwrite(text, 1, (size_t)sqlite3_column_bytes(st, i), stdout);
        }
    }
    if (rc != SQLITE_DONE) {
        int e = fail("step", sqlite3_errmsg(db));
        sqlite3_finalize(st);
        sqlite3_close(db);
        return e;
    }
    if (!first) putchar('\n');
    sqlite3_finalize(st);
    int result = report_core(start);
    sqlite3_close(db);
    return result;
}

static int print_row(void *unused, int n, char **values, char **names) {
    (void)unused;
    (void)names;
    for (int i = 0; i < n; i++) {
        if (i) putchar('\t');
        if (values[i]) fputs(values[i], stdout);
    }
    return putchar('\n') == EOF;
}

static int run_exec(const char *db_path, const char *file) {
    sqlite3 *db = NULL;
    char *sql = read_file(file);
    char *err = NULL;
    int rc;

    if (!sql) return fail("read", strerror(errno));
    rc = sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READWRITE, NULL);
    if (rc != SQLITE_OK) {
        int e = fail("open", db ? sqlite3_errmsg(db) : sqlite3_errstr(rc));
        free(sql);
        sqlite3_close(db);
        return e;
    }
    sqlite3_busy_timeout(db, 15000);
    long long start = now_ns();
    rc = sqlite3_exec(db, sql, print_row, NULL, &err);
    if (rc != SQLITE_OK) {
        int e = fail("exec", err ? err : sqlite3_errmsg(db));
        sqlite3_free(err);
        free(sql);
        sqlite3_close(db);
        return e;
    }
    int result = report_core(start);
    free(sql);
    rc = sqlite3_close(db);
    if (rc != SQLITE_OK) return fail("close", sqlite3_errstr(rc));
    return result;
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--exec") == 0) return run_exec(argv[2], argv[3]);
    if (argc == 3) return run_read(argv[1], argv[2]);
    fprintf(stderr, "usage: bench_acid_lib DB SQL | bench_acid_lib --exec DB FILE\n");
    return 2;
}
BENCH_CLIENT
gcc -O2 -I "$oracle/src/sqlite-amalgamation-3540000" \
    -o "$helper" "$helper_src" "$oracle/libsqlite3.a" -lm -ldl -lpthread
"$helper" 2>&1 | grep -q '^usage:' || die "helper smoke test failed"

# --- manifest ---------------------------------------------------------------
(
  cd "$oracle"
  {
    sha256sum sqlite3 libsqlite3.a bench_acid_lib
    (cd fixtures && sha256sum *.db)
    (cd workloads && sha256sum *.sql)
    (cd expected && sha256sum *.tsv)
  } > SHA256SUMS
)

say "fixtures:"
ls -l "$fixtures"/*.db
say "expected:"
ls -l "$expected"/*.tsv
say "helper: $helper"
say "manifest: $oracle/SHA256SUMS"
