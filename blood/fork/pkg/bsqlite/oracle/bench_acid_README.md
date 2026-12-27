# bsqlite ACID benchmark

`bench_acid.sh` measures seven read metrics (cold, warm and peak RSS) and five write metrics
under WAL `synchronous=NORMAL` and `FULL`. Every engine gets the same SQL text, the same
durability pragmas and the same stdout sink. Every read output is checked against a generated
expected TSV; every write database is checked with SQLite 3.54.0's `integrity_check`,
`foreign_key_check`, an explicit parent-orphan count, a logical-content digest, and (for the C
engines) the file SHA-256.

`bench_acid_gen.sh` emits `target/oracle/bench_acid_lib.c` and links it statically with
`target/oracle/libsqlite3.a`. The engine has no C or FFI; the driver is shell with an inline
Python harness, and all generated data lives under `target/`.

## Setup

From the repository root:

```sh
sh pkg/bsqlite/oracle/bench_acid_fetch.sh
sh pkg/bsqlite/oracle/bench_acid_gen.sh
```

`bench_acid_fetch.sh` pin-verifies:

| artifact | version | verification |
|---|---|---|
| SQLite CLI + `libsqlite3.a` | 3.54.0, source id `be8d059e…` | zip SHA-256 `68e913b0…`, `sqlite3.c` SHA3-256 `8efd453d…` from the 3.54.0 release log |
| Turso `tursodb` | 0.8.4 | release `.sha256` (`8d30a4eb…` for the Linux x86-64 tar) |
| DuckDB | 1.5.5 | copied from `PATH`; `sqlite_scanner` installed by DuckDB |

`target/oracle/VERSIONS.txt` records the resolved versions and hashes.
`target/oracle/SHA256SUMS` records the built CLI, library, helper, fixtures, workload scripts
and expected TSVs. `bench_acid_gen.sh` regenerates the fixtures deterministically.

## Read fixtures and exact metrics

Two fixtures:

| fixture | size | shape |
|---|---:|---|
| `items.db` | 16.10 MiB | 400,000 rows: `items(id INTEGER PRIMARY KEY, bucket, kind, score REAL, val, name)`, index `bucket_idx(bucket)`, plus `kinds(k,label)` with seven rows |
| `payload-96.db` | 96.10 MiB | one row: `payload(id INTEGER PRIMARY KEY, body TEXT, marker)` with a 96 MiB body |

The seven read metrics are exactly:

| metric | fixture | SQL |
|---|---|---|
| `rowid_point` | `items.db` | `SELECT id,name,val FROM items WHERE id=271828` |
| `indexed_equal` | `items.db` | `SELECT id,val FROM items WHERE bucket=7919 ORDER BY id` |
| `filtered_groups` | `items.db` | `SELECT kind,count(*),sum(val) FROM items WHERE score>500 GROUP BY kind ORDER BY kind` |
| `join` | `items.db` | `SELECT label,count(*),sum(val) FROM items JOIN kinds ON kind=k GROUP BY label ORDER BY label` |
| `stream_all` | `items.db` | `SELECT id,kind,score,val,name FROM items ORDER BY id` |
| `body_96` | `payload-96.db` | `SELECT body FROM payload` |
| `top10` | `items.db` | `SELECT id,name,score FROM items ORDER BY score DESC,id LIMIT 10` |

The input columns are deterministic:
`bucket` is `i%10000`, `kind` is `i%7`, `score` is a REAL built from binary fractions
(`((i*37)%4000)/4.0`), `val` is `(i*7919)%1000003-500000`, and `name` is NULL every 1000th row.
`top10` includes integral and fractional values stored under REAL affinity.

`bench_acid_gen.sh` writes the reference output for each metric to
`target/oracle/expected/<metric>.tsv` plus `expected/manifest.tsv` (fixture, bytes, SHA-256,
sorted-row SHA-256). The expected byte counts match the published table exactly:
`rowid_point` 20, `indexed_equal` 559, `filtered_groups` 115, `join` 115, `stream_all`
11,709,480, `body_96` 100,663,297, `top10` 192.

## Write fixtures and exact metrics

There is one base database per workload shape, copied fresh for every timed run:

| workload | base | shape |
|---|---|---|
| `bulk100k` | `bulk_base.db` | empty `items(id, parent_id, v, s)` **with** `idx_items_parent` and `idx_items_v`; 100,000 rows in one `BEGIN IMMEDIATE` / literal multi-row `INSERT … VALUES` / `COMMIT` |
| `autocommit1k` | `auto_base.db` | empty `items(id, v, s)` with **no secondary indexes**; 1,000 single-row INSERT statements, each its own transaction |
| `indexed_update` | `index_base.db` | 20,000 seeded rows with both indexes; 2,000 rowid updates and 1,000 secondary-index (`parent_id`) updates in one transaction |
| `indexed_delete` | `index_base.db` | 20,000 seeded rows with both indexes; 1,000 rowid deletes and 1,000 secondary-index (`v`) deletes in one transaction |
| `mixed` | `index_base.db` | five committed batches, each 200 inserts + 100 indexed updates + 50 indexed deletes + one aggregate read |

Each workload exists at `NORMAL` and `FULL`. Timed scripts contain these pragmas:

```sql
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;   -- or FULL
PRAGMA wal_autocheckpoint=0;
...
PRAGMA wal_checkpoint(TRUNCATE);
```

The timed interval includes a final truncating checkpoint. The explicit threshold
removes automatic checkpoints from both SQLite and Blood runs. Run
`sh pkg/bsqlite/oracle/sync.sh target/bsqlite` on Linux to count actual sync calls
during the 1,000 commits (requires strace). Turso accepts unknown pragmas silently;
treat its timings as informational.

The write bases contain **no `REFERENCES` clauses** and no `foreign_keys` pragma. `parent` is
still present so the driver can run both `PRAGMA foreign_key_check` (always empty because no
foreign key is declared) and an explicit
`SELECT COUNT(*) FROM items WHERE parent_id NOT IN (SELECT id FROM parent)` orphan check.
`autocommit1k` has no `parent_id`, so its orphan column is `-`.

## Protocol

- **Cold**: the database file and sidecars are evicted with
  `posix_fadvise(POSIX_FADV_DONTNEED)` before the run. Executables and libc stay warm.
- **Warm**: `--warm-runs` runs (default 5) after `--warmups` untimed runs; the table reports the
  median and min/max.
- **C timings**: the `lib` process uses `sqlite3_prepare_v2`/`sqlite3_step` for reads and
  `sqlite3_exec` for scripts. The JSON also records `core_cold_ms` and `core_warm_ms` on the
  open connection, from preparation or execution through stdout flush. The wall time includes
  process startup, opening the database and closing it. A warm run warms the file cache only.
- **RSS**: one extra fresh process under `/usr/bin/time -f '%M'`. `wait4()` after `fork` inherits
  the Python parent's resident pages and over-reports, so GNU time provides an honest child-only
  peak.
- **Expected output**: every engine's stdout is hashed and compared to
  `expected/manifest.tsv`. SQLite-family engines must match the expected TSV bytes exactly;
  Turso's `|` list separator and DuckDB's output are canonicalised to tab-separated rows, with a
  sorted-row fallback reported as row parity.
- **Write verification**: `PRAGMA integrity_check` must be `ok`, `PRAGMA foreign_key_check` must
  be empty, the explicit orphan count must be 0 where the schema has `parent_id`, the ordered
  `items` (and `parent`) rows and the script output must match the reference. File SHA-256 is
  reported separately.
- **Fixture guard**: read fixtures are made read-only and their SHA-256s are checked after every
  engine/metric. An engine that writes to a read fixture aborts the run.
- **Timeout**: one engine invocation is killed after `--timeout` seconds (default 600).

## Running

Smoke, C CLI vs in-process C only:

```sh
sh pkg/bsqlite/oracle/bench_acid.sh --quick --reads-only
sh pkg/bsqlite/oracle/bench_acid.sh --quick --writes-only
```

Final, including bsqlite and the optional engines:

```sh
sh pkg/bsqlite/oracle/bench_acid.sh \
  --bsqlite /path/to/bsqlite \
  --extras --turso-writes \
  --warm-runs 11 --cold-runs 9 --warmups 1 \
  --write-runs 5 --write-cold-runs 3
```

`--extras` adds Turso and DuckDB reads when their binaries are in `target/oracle/` (or on
`PATH`). Turso writes are off by default (`--turso-writes` opts in). DuckDB is measured on reads.

Results go to `target/oracle/results/<UTC stamp>/results.json` and `results.md`. The JSON holds
every run, engine/fixture SHA-256s, output SHA-256s, expected-match flags, RSS, integrity, orphan
and parity flags. Exit status is 0 only when both SQLite runners and any supplied bsqlite binary match the
expected TSVs and pass the write checks.

## Limits

- **Concurrent load**: the machine can be busy with compiler jobs. Smoke timings taken under load
  are not meaningful; run the final pass on an idle machine.
- **Write variance**: `autocommit1k@full` is 1,000 fsyncs; virtio writeback makes individual runs
  vary. Use `--write-runs 3` or more and compare medians.
- **No power-loss test**: durability is compared by identical SQL under WAL NORMAL/FULL plus the
  explicit final `wal_checkpoint(TRUNCATE)`, not by killing the process or machine.
- **Turso**: if SQLite's
  `integrity_check` cannot open the result, the row is marked as a format failure. Write timings
  are excluded unless `--turso-writes` is given.
- **DuckDB**: `sqlite_scanner` loads per process. DuckDB lacks the matching SQLite WAL pragmas,
  so it only runs the read queries. Its numbers include
  extension load. It is informational, not a CLI-to-CLI comparison.
- **bsqlite**: the driver assumes the documented CLI (`bsqlite DB [SQL]`, SQL on stdin when
  omitted, multiple statements, WAL/synchronous pragmas and `wal_checkpoint`). A binary that
  rejects one is recorded as unsupported; the driver fails if a required engine rejects a workload.
- **Cold cache** by `fadvise` only evicts the database's clean pages; the executable stays warm.
