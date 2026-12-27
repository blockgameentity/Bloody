#!/bin/sh
# Linux: count completed sync calls outside the timed benchmark. strace -y
# identifies the WAL by descriptor path, including descriptor reuse.
set -eu

blood_arg=${1:?usage: sync.sh bsqlite [oracle_dir]}
root_arg=${2:-target/oracle}

die() { printf 'sync.sh: %s\n' "$*" >&2; exit 1; }

resolve_path() {
  if command -v realpath >/dev/null 2>&1; then
    realpath -- "$1"
  elif [ -d "$1" ]; then
    (CDPATH= cd -P -- "$1" && pwd -P)
  else
    dir=$(CDPATH= cd -P -- "$(dirname -- "$1")" && pwd -P)
    printf '%s/%s\n' "$dir" "$(basename -- "$1")"
  fi
}

blood=$(resolve_path "$blood_arg")
root=$(resolve_path "$root_arg")
sqlite="$root/sqlite3"

version=$("$sqlite" -version)
case "$version" in
  "3.54.0 "*) ;;
  *) die "unexpected sqlite3 version: $version" ;;
esac

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-sync.XXXXXXXX")
tmp=$(resolve_path "$tmp")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

expected_check=$(printf 'ok\n1000\nx')

for mode in normal full; do
  sql="$root/workloads/autocommit1k_${mode}.sql"
  [ -f "$sql" ] || die "missing workload: $sql"
  inserts=$(LC_ALL=C awk '{ n += gsub(/INSERT INTO/, "") } END { print n + 0 }' "$sql")
  [ "$inserts" -eq 1000 ] || die "expected 1000 INSERT INTO in $sql, got $inserts"

  min_wal=1
  if [ "$mode" = "full" ]; then
    min_wal=1000
  fi

  for engine in "$sqlite" "$root/bench_acid_lib" "$blood"; do
    name=$(basename -- "$engine")
    db="$tmp/${name}-${mode}.db"
    log="$tmp/sync.trace"
    cp "$root/fixtures/auto_base.db" "$db"

    if [ "$engine" = "$sqlite" ]; then
      timeout 120 strace -qq -y -o "$log" -e trace=fsync,fdatasync \
        "$sqlite" -init /dev/null -batch -bail "$db" <"$sql" >/dev/null
    elif [ "$engine" = "$blood" ]; then
      timeout 120 strace -qq -y -o "$log" -e trace=fsync,fdatasync \
        "$blood" "$db" <"$sql" >/dev/null
    else
      timeout 120 strace -qq -y -o "$log" -e trace=fsync,fdatasync \
        "$engine" --exec "$db" "$sql" <"$sql" >/dev/null
    fi

    counts=$(LC_ALL=C WAL_PAT="${db}-wal>" MAIN_PAT="${db}>" awk '
      length($0) >= 3 && substr($0, length($0) - 2) == "= 0" {
        total++
        if (index($0, ENVIRON["WAL_PAT"]) > 0) wal++
        if (index($0, ENVIRON["MAIN_PAT"]) > 0) main++
      }
      END { printf "%d %d %d\n", wal + 0, main + 0, total + 0 }
    ' "$log")
    IFS=' ' read -r wal main total <<EOF
$counts
EOF

    if [ "$main" -lt 1 ] || [ "$wal" -lt "$min_wal" ]; then
      die "sync count check failed: engine=$engine mode=$mode wal=$wal main=$main"
    fi
    if [ -s "${db}-wal" ]; then
      die "WAL not checkpointed: ${db}-wal"
    fi

    if ! check=$("$sqlite" "$db" "PRAGMA integrity_check; PRAGMA foreign_key_check; SELECT count(*) FROM items;" && printf x); then
      die "integrity check command failed for $engine $mode"
    fi
    if [ "$check" != "$expected_check" ]; then
      die "integrity check failed for $engine $mode"
    fi

    printf '%s %s: WAL=%d main=%d total=%d; checkpointed, count=1000, integrity_check=ok, foreign_key_check=empty\n' \
      "$name" "$mode" "$wal" "$main" "$total"
  done
done
