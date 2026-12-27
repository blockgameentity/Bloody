# bsqlite

23-family benchmark harness comparing the `pkg/bsqlite` C ABI shared library (`libbsqlite.so`)
against system `libsqlite3` in three configurations: `sq_stock` (default pragmas), `sq_tuned`
(64 MiB cache, `temp_store=MEMORY`, `synchronous=NORMAL` for writers, `mmap_size=0`), and
`sq_mmap` (`sq_tuned` with `mmap_size=268435456`).

Zero Python. Requires a Blood compiler (or a prebuilt `libbsqlite.so` and `blood_sqlite.h`),
a C11 compiler, `libsqlite3` development headers, `awk`, and `jq`.

## Build and run

```sh
# Build libbsqlite.so and the C11 worker/driver binaries into bench/bsqlite/out/
sh bench/bsqlite/build.sh

# Reuse a prebuilt libbsqlite.so (expects blood_sqlite.h beside it or via --header)
sh bench/bsqlite/build.sh --bsqlite-so path/to/libbsqlite.so

# Run 3 rounds (default) with SQLite FULLMUTEX and write bench/bsqlite/out/bsqlite.json
sh bench/bsqlite/run.sh

# Quick 1-round smoke run to a custom path
sh bench/bsqlite/run.sh --rounds 1 --mutex fullmutex --out bench/bsqlite/out/smoke.json

# Run both FULLMUTEX and NOMUTEX modes (top-level summary reflects fullmutex; both under .modes)
sh bench/bsqlite/run.sh --rounds 5 --mutex both --out -

# Verify the driver rejects a perturbed workload result
sh bench/bsqlite/run.sh --selftest
```

`bench/bsqlite/run.sh` builds automatically when artifacts are missing from `--out-dir` and runs
fixtures inside a temporary directory removed on exit. Pass `--rebuild` (or `BENCH_REBUILD=1`) to
force a rebuild. `out/` is gitignored.

## Environment variables (`bench_v2.c`)

- `BENCH_BSQLITE_DIR` — fixture and preserved-database work directory (default: `./out/work`).
- `BENCH_BSQLITE_BIN_DIR` — directory containing `bench_v2_bsqlite` and `bench_v2_sqlite` (default: driver executable directory).
- `BENCH_BSQLITE_TSV` — output path for the TSV table (default: `<BENCH_BSQLITE_DIR>/bench_v2_results.tsv`).
- `BENCH_V2_CPU` — CPU list passed to `taskset -c`, or `none` to skip pinning (default: `2` when more than 2 CPUs are online, else `0`).
- `BENCH_V2_SQ_MUTEX` — `fullmutex` (default) or `nomutex`.
- `BENCH_V2_PERTURB` — negative control (`cksum`, `drop`, `neg`, `wrong`, or `empty` followed by `:<cell>`).
- `BENCH_V2_PERTURB_TAG` — engine tag targeted by `BENCH_V2_PERTURB` (for example `bsqlite`).

## Verification layers

Every run must pass all four checks before any timing table or `parity.ok: true` report is written:

1. Timed loops digest every result with a chained, non-cancelling mix of column count, values, row count, and `DONE`; repeated scans require every iteration to match iteration 0.
2. Workers compare every cell digest against a C oracle computed directly from the fixture generators (exit `4` on mismatch).
3. The driver requires exactly one `RESULT` per `(engine, cell, round)`, positive finite timings, and identical non-zero digests across all engines and rounds against `sq_stock` round 1.
4. Write cells preserve their database files. The driver re-digests each file with SQLite, runs `PRAGMA integrity_check`, verifies `create_index_50k` via `sqlite_master`, `EXPLAIN QUERY PLAN`, and `INDEXED BY` vs `NOT INDEXED`, and verifies `vacuum_delete_40k` shrinks `page_count` with `freelist_count = 0`.

## JSON output (schema 1)

- `parity`: `ok`, `mismatches`, `verified_digests`, `cells`, `engines`, `rounds`.
- `summary`: row and family counts plus `per_row` and `equal_family` win counts and geometric mean ratios (`opponent / bsqlite`; values `> 1` mean `bsqlite` is faster) for `sq_stock`, `sq_tuned`, and `sq_mmap`.
- `rows[]`: every cell (`role` is `row`, `sub-phase`, `marker`, `excluded`, or `probe`), `rw`, median/min nanoseconds per engine, ratios against each SQLite configuration, and the shared 64-bit hex digest. Only `row` cells vote in summaries.
- `families[]`: one entry per scoring family (23 total, including `WINDOW`: `win_count_page`, `win_row_number`, `win_prefix_sum`, `win_sliding_100` over `items WHERE id <= 1000`) with `rw`, `rows`, `bsqlite_geomean_ns`, ratios, `beats_stock_and_tuned`, and `beats_all_three`.

## Native Blood benchmarks and profiling (`bench/bsqlite/native/`)

`bench/bsqlite/native/` is a standalone Blood package (`bsqlite_bench`) kept out of the root
`workspace.blood`. It seeds a deterministic 1,000-row, 100-group in-memory table
`t(id INTEGER PRIMARY KEY, grp INTEGER, v INTEGER, tag TEXT)` (with `idx_t_grp ON t(grp, v)`)
under `std.sys.MemFs` and exposes nine `pub fn bench_*(mut b: std.perf.Bencher) -> u64`
benchmarks in `bench.blood`:

- `bench_point_pk_select`
- `bench_range_scan_1k`
- `bench_group_by_agg`
- `bench_win_count_over_page`
- `bench_win_row_number_part`
- `bench_win_prefix_sum`
- `bench_win_sliding_sum_100`
- `bench_win_range_groups`
- `bench_win_repeated_spec`

This native harness is `bsqlite`-only (for profiling and relative `-O3` comparisons; it asserts
non-empty results and calibration-independent checksums, while cross-engine digest parity against
`libsqlite3` lives in `bench_v2` above). Use `bench/bsqlite/native/run.sh` to stage it alongside
`std` and `pkg/bsqlite` without editing root `workspace.blood`. Set `STAGE_DIR` (outside `std/`,
`pkg/bsqlite/`, and `bench/bsqlite/native/`) to reuse both `ws/` and `db/` across repeated runs.
`profile` passes `--release` by default unless `--release`, `--prove`, `--profdata`, or `--static`
is supplied (`build` likewise omits `--release` when `--dev` is supplied). Bare `--save`/`--compare`
tags live under `STAGE_DIR/ws/.blood/` (so pass `STAGE_DIR` to persist tags); pass absolute paths
inside `--against CMD` or `--pgo` options.

```sh
# Type-check and run the native -O3 benchmark suite
BLOOD_STD_STORE=0 sh bench/bsqlite/native/run.sh check
BLOOD_STD_STORE=0 sh bench/bsqlite/native/run.sh bench

# Profile allocation sites or CPU stacks via bsqlite_bench.main
# CLI: [all|<name>|--list] [iters]  (or env BSQLITE_BENCH / BSQLITE_BENCH_ITERS; default: all 10)
BLOOD_STD_STORE=0 sh bench/bsqlite/native/run.sh profile --alloc -- win_sliding_sum_100 50
BLOOD_STD_STORE=0 sh bench/bsqlite/native/run.sh profile --sample -- win_sliding_sum_100 200
```
