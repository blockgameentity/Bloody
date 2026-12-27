#!/bin/sh
set -eu
bin=${1:?usage: wal_oracle.sh <bsqlite> <wal.db> [queries]}
db=${2:?usage: wal_oracle.sh <bsqlite> <wal.db> [queries]}
test -s "$db-wal" || { echo "missing WAL: $db-wal" >&2; exit 2; }
exec sh "$(dirname "$0")/oracle.sh" "$bin" "$db" "${3:-$(dirname "$0")/wal_queries.txt}"
