#!/bin/sh
# Each unmarked query must succeed twice. A leading ! denotes an expected
# parse/bind failure from BOTH engines. Signals and empty output never count.
set -eu
bin=${1:?usage: oracle.sh <bsqlite> <db> [queries]}
db=${2:?usage: oracle.sh <bsqlite> <db> [queries]}
queries=${3:-"$(dirname "$0")/queries.txt"}
test -f "$db"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-oracle.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
sep=$(printf '\t')
version=$(sqlite3 -version)
case "$version" in
  3.5[2-9].*) set -- -batch -noheader -list -cmd '.mode list --escape off' -cmd '.separator "\t"';;
  *) set -- -batch -noheader -separator "$sep";;
esac
n=0; bad=0; fail=0
while IFS= read -r q || test -n "$q"; do
  case "$q" in ''|'#'*) continue;; esac
  expected=0
  case "$q" in '! '*) expected=1; bad=$((bad+1)); q=${q#'! '};; esac
  n=$((n+1))
  # Open only disposable copies: even a SQLite read may checkpoint a WAL.
  for engine in ref mine; do
    rm -f "$tmp/$engine.db-wal" "$tmp/$engine.db-shm"
    cp "$db" "$tmp/$engine.db"
    if test -f "$db-wal"; then cp "$db-wal" "$tmp/$engine.db-wal"; fi
  done
  ref=0; mine=0
  sqlite3 "$@" "$tmp/ref.db" "$q" >"$tmp/ref" 2>"$tmp/ref.err" || ref=$?
  "$bin" "$tmp/mine.db" "$q" >"$tmp/mine" 2>"$tmp/mine.err" || mine=$?
  cmp "$db" "$tmp/mine.db"
  if test -f "$db-wal"; then cmp "$db-wal" "$tmp/mine.db-wal"; else test ! -e "$tmp/mine.db-wal"; fi
  test ! -e "$tmp/mine.db-shm" && test ! -e "$tmp/mine.db-journal" || exit 1
  if test "$ref" -eq "$expected" && test "$mine" -eq "$expected" && cmp -s "$tmp/ref" "$tmp/mine"; then
    if test "$expected" -eq 1 && test -s "$tmp/ref.err" && grep -q '^bsqlite: ' "$tmp/mine.err"; then continue; fi
    if test "$expected" -eq 0 && test ! -s "$tmp/mine.err"; then continue; fi
  fi
  fail=$((fail+1))
  printf 'DIFF sqlite=%s bsqlite=%s expected=%s: %s\n' "$ref" "$mine" "$expected" "$q" >&2
  cat "$tmp/ref.err" "$tmp/mine.err" >&2
  cmp "$tmp/ref" "$tmp/mine" || :
done < "$queries"
printf 'queries=%d expected_errors=%d diffs=%d\n' "$n" "$bad" "$fail"
test "$n" -gt 0 && test "$fail" -eq 0
