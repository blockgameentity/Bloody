# bsqlite-trust

Coverage-guided libFuzzer + ASan targets for `tools/bsqlite-trust/fuzz_pkg`, a
fuzz-only package exercising `bsqlite` without touching the host filesystem:

| Target | Entry point(s) | Scope | Trap self-test env |
|---|---|---|---|
| `fuzz_record` | `bsqlite_fuzz_decode_record`, `bsqlite_fuzz_decode_page` | 100-byte DB header, varints, serial types, record scans, `decode_local_col`, page layout, cell bounds, `local_payload_size` | `FUZZ_RECORD_TRAP_SELFTEST=1` |
| `fuzz_sql` | `bsqlite_fuzz_sql` | Raw `tokenize`/`parse_pragma`, `parse_select`/`parse_create_table`, ABI handle registry (`abi_open_volume`/`abi_prepare`/`abi_step`/`abi_finish`/`close_handle`), bounded multi-statement execution (<= 64 KiB, <= 32 statements, <= 128 steps/stmt) on `:memory:` under `std.sys.Fs.Empty` | `FUZZ_SQL_TRAP_SELFTEST=1` |
| `fuzz_image` | `bsqlite_fuzz_image` | `parse_header`, ABI `abi_open_volume`, `Database.open_memory` (`.Reader` and `.Exclusive`) on raw images and a header-aligned copy when raw bytes lack a matching header (<= 256 KiB), plus `PRAGMA integrity_check`, `sqlite_master`, and bounded table/view scans (<= 128 steps/stmt) under `std.sys.Fs.Empty` | `FUZZ_IMAGE_TRAP_SELFTEST=1` |
| `fuzz_wal_shm` | `bsqlite_fuzz_wal` | `wal_cksum`, `inspect_index`, `parse_wal_header`, `check_frame` (<= 256 frames), `build_index`, `shm_region_prepare`/`shm_append_prepared`/`shm_append`, and `MemFs`-backed offline recovery, live `-shm` (with shared DMS lock), and writer adoption (<= 256 KiB) | `FUZZ_WAL_SHM_TRAP_SELFTEST=1` |

`fuzz_record.c`, `fuzz_sql.c`, `fuzz_image.c`, and `fuzz_wal_shm.c` share
`fuzz_common.h` for `__asan_default_options`, `fail_on_trap`, and
`run_trap_selftest_if_set`.

## Build

Requirements on Linux: a Blood compiler with cdylib trap recovery
(`blood_cdylib_last_trap` / `blood_last_trap_code` / `blood_last_trap_msg`),
`clang-23` (or `CLANG=clang`), and POSIX `awk`/`sed`.

```sh
# Single target (backwards-compatible default builds fuzz_record)
tools/bsqlite-trust/build_fuzz.sh [OUT]

# Select one target or all four (shares one IR emission and shard compile)
tools/bsqlite-trust/build_fuzz.sh --target record|sql|image|wal_shm|all [--out-dir DIR]
```

The script stages a temporary workspace (`std`, `pkg/bsqlite`, and
`tools/bsqlite-trust/fuzz_pkg`), runs
`blood build bsqlite_fuzz --cdylib --emit-ir`, adds `sanitize_address` to the
function attribute groups in every non-runtime IR shard with POSIX `awk`
(keeping the single `*-rt.ll` runtime shard uninstrumented because its
arena/trap glue `_longjmp`s out of recovered exports), compiles each shard once
with `-fsanitize=fuzzer-no-link,address`, and links each requested C harness
with `-fsanitize=fuzzer,address`. The build fails if any shard fails to compile,
if the IR objects have no undefined `__sanitizer_cov_*` / `__asan_report_*`
references, or if any built binary does not report a Blood trap in its
self-test.

`BLOOD` overrides the compiler; otherwise `blood` must be on `PATH`. `CLANG`,
`JOBS` (default `8`), and `OUT` (for the default `record` target when neither
`[OUT]` nor `--out-dir` is given) are also overridable. Built binaries are
gitignored when written under `tools/bsqlite-trust/`.

## Run

```sh
tools/bsqlite-trust/fuzz_record -max_total_time=10 -rss_limit_mb=512 -timeout=2 corpus-record
tools/bsqlite-trust/fuzz_sql -dict=tools/bsqlite-trust/sql.dict -max_total_time=60 -rss_limit_mb=1024 -timeout=2 corpus-sql
tools/bsqlite-trust/fuzz_image -max_total_time=60 -rss_limit_mb=1024 -timeout=2 corpus-image
tools/bsqlite-trust/fuzz_wal_shm -max_total_time=60 -rss_limit_mb=1024 -timeout=2 corpus-wal
```

`fuzz_wal_shm.c` defines `LLVMFuzzerCustomMutator` wrapping `LLVMFuzzerMutate`
to repair the 32-byte WAL header magic (`0x377f0682` LE / `0x377f0683` BE),
version (`3007000`), power-of-2 page size (`512..65536`), cumulative header
checksum, frame salt copies, and chained frame checksums across complete frames
(leaving 1/16 of mutations untouched to keep invalid-header/checksum paths
active). Set `FUZZ_WAL_NO_FIX=1` to disable these repairs for baseline
comparison.

## Trap firewall and ASan notes

Every `bsqlite_fuzz_*` entry point returns `1` on normal completion or `0` when
a Blood trap unwinds the `@export` boundary (`BSQLITE_TRAP`). Each C harness
checks the return code and `blood_cdylib_last_trap()`, prints
`BLOOD TRAP <code>: <msg>`, and raises `SIGILL` via `raise(SIGILL)` before
`__builtin_trap()` so libFuzzer saves a crash artifact on both x86_64 and
aarch64. Setting a target's `*_TRAP_SELFTEST=1` env var
invokes `bsqlite_fuzz_trap_probe(2)` during `LLVMFuzzerInitialize`; `build_fuzz.sh`
runs this check on every built binary.

`__asan_default_options` sets `detect_leaks=0:abort_on_error=1:handle_segv=1`.
Blood's cdylib parks its thread-local arena and bounded scratch across calls, so
LeakSanitizer reports a constant exit-time leak even with zero decoder bugs.
Keep `-rss_limit_mb` enabled to catch unbounded growth; pass
`ASAN_OPTIONS=detect_leaks=1` when diagnosing a suspected heap leak. Every
database and statement handle is closed or finalized before returning so
`std.hot` slot capacity is never exhausted across long runs.

AddressSanitizer does not instrument the `*-rt.ll` runtime shard; bounds traps
in Blood code remain the primary memory guard, with ASan covering every
non-runtime shard and the C harness.

## sqllogictest harness

Standalone C11 runner (`slt_runner.c`) with an embedded RFC 1321 MD5
implementation (zero OpenSSL dependency). It loads `libsqlite3` at runtime via
`dlopen(path, RTLD_NOW | RTLD_LOCAL)` so the same binary runs against both stock
`libsqlite3.so.0` and `bsqlite`'s shared library without symbol collisions.

### Fetch the pinned corpus

```sh
tools/bsqlite-trust/fetch_slt.sh [DEST_DIR]   # default: target/slt
```

Downloads the canonical 622-file `sqllogictest` `test/` tree pinned to commit
`c93ac416f05635ff5cc490009add936d9753d01d` (from the
`github.com/gregrahn/sqllogictest` Fossil-export mirror because `sqlite.org`
gates non-browser fetches behind Fossil's interactive browser-verification
challenge) and verifies the uncompressed tar stream SHA-256
(`61e9f0d136dd63fabc7ab0114cdd40af1b27851a34c974512358141154afa4a8`; gzipped
tarball SHA-256 `0b02c1f4ab85a6c3fc69ace07bb05d24a2b256b99503f78700b2832fb1296b80`).
Re-runs are a no-op when `.slt-fetched` and the 622-file count match. Never
commit downloaded `.test` files; `target/` is gitignored.

### Build and run

```sh
tools/bsqlite-trust/build_slt.sh [OUT]        # default: tools/bsqlite-trust/slt_runner
tools/bsqlite-trust/slt_runner \
    --lib /usr/lib/x86_64-linux-gnu/libsqlite3.so.0 \
    --json target/slt-report.json \
    target/slt/test
```

Options: `--lib PATH` (default `libsqlite3.so.0`), `--engine NAME` (default
`sqlite`), `--jobs N` (default online CPUs), `--timeout SEC` (default `5`),
`--allow-unsupported`, `--json PATH`, `--max-failures N` (default `50`).

Each `.test` file runs in an isolated `fork()` worker against a fresh
`:memory:` database with per-statement `alarm(timeout)` guards and shared-memory
progress reporting so crashes or timeouts report the exact file and line without
taking down the parent.

### Buckets and strictness

Results are partitioned into `PASS`, `UNSUPPORTED_FEATURE` (only with
`--allow-unsupported` and an explicit unsupported-feature message, never generic
`SQLITE_ERROR`), `CASCADE_SKIP` (remaining applicable records after a
`statement ok` hits `UNSUPPORTED_FEATURE`), `WRONG_RESULT`, `WRONG_ERROR`,
`TRAP_OR_CRASH` (`SQLITE_INTERNAL` or signal termination), and `TIMEOUT`
(`SIGALRM`). `--engine bsqlite` is rejected at startup, and `onlyif bsqlite` / `skipif bsqlite`
directives are always rejected as `WRONG_ERROR`. The runner exits `0` iff `known_bug_count == 0`
(`wrong_result + wrong_error + trap_or_crash + timeout`).

Note on `evidence/slt_lang_aggfunc.test:480`: upstream `slt_sqlite.c` ignores
`sqlite3_step` errors after its `SQLITE_ROW` loop and therefore treats that
query's `integer overflow` as zero rows. `slt_runner` deliberately reports
`sqlite3_step` failures so runtime errors are never masked as empty results, so
stock SQLite 3.45.1 reports 1 `WRONG_ERROR` out of 5,939,879 records.

## Deterministic simulation testing (DST-2 and DST-3)

Standalone simulation runner (`tools/bsqlite-trust/dst_pkg/`, package
`bsqlite_dst`, entry `bsqlite_dst.main`) exercising `pkg/bsqlite` strictly over
`std.sim.SimFs` without touching the host filesystem (except when writing
sampled crashed disk dumps via `--dump-dir`):

- **DST-2 (`dst_model.blood`)**: randomized multi-epoch crash and fault
  state-machine driven by `std.Tape`, `verify.SwarmMask`, `verify.ReachTracker`
  (22 `sometimes` sites), and `std.tape.ShrinkCursor`. Covers `INSERT`,
  `INSERT OR REPLACE`, `UPDATE`, `DELETE` (including 4.5 KiB overflow payloads),
  `BEGIN`/`COMMIT`/`ROLLBACK`, nested `SAVEPOINT`/`ROLLBACK TO`/`RELEASE`,
  `PRAGMA journal_mode` (`DELETE`/`WAL`), `PRAGMA synchronous` (`FULL`, plus
  `NORMAL` in `WAL` mode), `PRAGMA fullfsync`, `PRAGMA cache_size` (down to 10
  pages; `spill_cache` tracks `PRAGMA page_count >= 12` as a proxy), `PRAGMA wal_checkpoint`
  (`PASSIVE`/`FULL`/`RESTART`/`TRUNCATE`), `VACUUM MAIN`, clean reopen,
  injected `EIO`/`ENOSPC`/`EINTR`/short-write faults, mid-operation `SimOp.Cut`
  crashes, `ordered_volatile`, `subsector_tear`, `drop_dirty_on_sync_eio`, and
  double crashes during recovery. Checks `PRAGMA integrity_check = ok` and exact
  post-crash state against the in-memory model history (`bsqlite`'s
  `integrity_check` inspects live B-trees and secondary index contents; full
  freelist and page-ownership checks come from standard `Database.open_writer`
  admission, while the full-table scan checks row parity with model history
  and stock `sqlite3` optionally cross-checks dumps on
  `--dump-dir`).
- **DST-3 (`dst_linear.blood`)**: multi-connection deterministic concurrency
  suite (2–6 connections sharing one `SimDisk` with OFD byte-range locks,
  including 5+ simultaneous staggered readers to exercise WAL read-mark slot
  sharing on slots 1–4). Interleaves `BEGIN DEFERRED`/`IMMEDIATE`/`EXCLUSIVE`,
  `SELECT`, DML, `COMMIT`, `ROLLBACK`, `PASSIVE`/`RESTART`/`TRUNCATE`
  checkpoints, connection close/reopen, and mid-commit writer crashes (recorded
  as crash-bounded indeterminate writes, checking all `2^k` omit/complete assignments up to `crash_t`). Verifies every history with
  `verify.Spec.try_linearizable` (13 `sometimes` sites; per-epoch steps are capped at 64
  to keep search bounded) and prints the ASCII swimlane on violation.

### Build and run

```sh
# Fast default smoke (--suite all --epochs 100 --steps 80 --seed 1)
tools/bsqlite-trust/run_dst.sh

# Deeper run with sampled raw crashed disk dumps verified by stock sqlite3
BLOOD=blood BLOOD_CPU=x86-64-v3 tools/bsqlite-trust/run_dst.sh \
    --suite all --epochs 500 --steps 100 --seed 1 \
    --dump-dir target/dst-dumps --dump-every 50

# Negative self-test: drop every Sync/SyncAs and confirm DST-2 catches data loss
tools/bsqlite-trust/run_dst.sh --selftest-drop-sync --seed 1

# Deterministic replay check (same seed -> identical digest)
tools/bsqlite-trust/run_dst.sh --suite dst3 --epochs 50 --seed 42 --replay-check
```

`run_dst.sh` stages `std`, `pkg/diff`, `pkg/verify`, `pkg/bsqlite`, and
`tools/bsqlite-trust/dst_pkg` into a disposable workspace, builds the release
binary with `BLOOD` (default `blood`; honors `BLOOD_CPU` and optional `OUT`),
forwards all flags, runs `sqlite3 <db> "PRAGMA integrity_check;"` on a copy of
every dumped crashed image when `--dump-dir` is given and `sqlite3` is
installed, and removes the temporary workspace on exit.

Options: `--suite dst2|dst3|all`, `--epochs N`, `--steps N`, `--seed U64`,
`--dump-dir DIR`, `--dump-every N`, `--max-failures N` (default `1`),
`--only-epoch N`, `--selftest-drop-sync`, `--replay-check`.

`ReachTracker.sometimes` assertions are enforced (failing with exit `1` on any
0-hit site) when `--epochs >= 20` and neither `--only-epoch` nor
`--selftest-drop-sync` is set. `fault_eio`, `fault_enospc`, and `fault_eintr`
are tracked separately (alongside `fault_eio_or_enospc`).

## Runner (`nightly.sh`) and CI

`tools/bsqlite-trust/nightly.sh` is a POSIX `sh` entry point that runs the trust
gates for a chosen profile, captures per-gate logs under `<out>/logs/`, and
writes a canonical, sanitized `summary.json` (formatted with `jq -S`, no host
names, usernames, or `$HOME` paths).

### Profiles

| Profile | `diff_fuzz` (`fast` / `tlp` / `ref`) | DST-2 / DST-3 | ASan libFuzzer (×4) | `sqllogictest` | Default strictness |
|---|---|---|---|---|---|
| `pr` | `50×60` / `50×60` / off (advisory with `--include-known-findings`) | `--selftest-drop-sync` only (`100` / `50` with `--include-known-findings`) | off (`0s`) | off | required: syntax, builds, selftests, `fast`, `tlp`, `test_abi` |
| `nightly` | `500×80` / `500×80` / `200×60` (max 50 failures) | `2,000×80` / `1,000×64` (dumps checked with `sqlite3`) | `60s` each | runs if `--slt-dir` or `--with-slt`, else `skipped` | `ref`, `dst2`, `dst3`, `sqllogictest` advisory |
| `release` | `2,000×80` / `2,000×80` / `2,000×60` (max 50 failures) | `10,000×80` / `5,000×64` (dumps checked with `sqlite3`) | `21,600s` (6h) each | runs if `--slt-dir` or `--with-slt`, else `skipped` | enables `--strict-dst` and `--strict-slt` |

```sh
# Inspect planned gates without invoking blood or cc
tools/bsqlite-trust/nightly.sh --profile pr --dry-run

# Fast PR profile with a prebuilt compiler
tools/bsqlite-trust/nightly.sh --profile pr --blood /path/to/blood --out target/trust-pr

# Nightly profile reusing a pre-fetched sqllogictest corpus
tools/bsqlite-trust/nightly.sh --profile nightly --slt-dir target/slt --out target/trust-nightly
```

### Options

- `--repo DIR`: repository root (default: parent of `tools/bsqlite-trust`).
- `--out DIR`: report directory (default: `./bsqlite-trust-report`; rejects an existing non-directory).
- `--blood BIN`: Blood compiler binary (default: `$BLOOD` or `blood` on `PATH`).
- `--lib PATH`: reuse a prebuilt `bsqlite` `libsqlite3` shared library instead of running `pkg/bsqlite/compat/build.sh`.
- `--ref-lib PATH`: stock `libsqlite3` shared library for `diff_fuzz --mode ref` (auto-detected on standard Linux/macOS paths when omitted).
- `--slt-dir DIR`: pre-fetched `sqllogictest` corpus directory; `--with-slt` fetches it into temporary scratch via `fetch_slt.sh` when omitted.
- `--profile pr|nightly|release`: budget preset (default: `nightly`).
- `--fuzz-seconds N`: override per-target libFuzzer duration (`0` skips fuzzers).
- `--jobs N`: parallel worker count for builds and `slt_runner` (default: online CPUs).
- `--strict-ref`, `--strict-dst`, `--strict-slt`: promote `diff_ref`, `dst2`/`dst3`, or `sqllogictest` from advisory to required. `--strict-slt` requires `supported_pass_pct >= 99.99`, `raw_pass_pct >= 92.0`, `wrong_result == 0`, `trap_or_crash == 0`, and `timeout == 0`.
- `--include-known-findings`: in `pr`, also run advisory `diff_ref`, `dst2`, and `dst3` checks.
- `--bin-dir DIR`: persist built binaries and `libsqlite3` under `DIR` (instead of temporary scratch) so a later `--bin-dir DIR --skip-build` run can reuse them.
- `--skip-build`: reuse existing binaries instead of rebuilding (reads from `--bin-dir DIR` when set, otherwise `target/compat-bsqlite/`, `target/bsqlite-trust/diff_fuzz`, and `tools/bsqlite-trust/{bsqlite_dst,slt_runner,fuzz_*}`).
- `--dry-run`, `-h` / `--help`: print planned steps or usage and exit `0`.

### Summary schema and exit codes

`<out>/summary.json` has `schema_version: 1`, `suite: "bsqlite-trust"`,
`profile`, `commit`, `date_utc`, `overall_status` (`"pass"` or `"fail"`), and a
`gates` array of `{ name, status, exit_code, elapsed_s, advisory, log_file, metrics }`
objects (`status` is `"pass"`, `"fail"`, `"advisory_fail"`, or `"skipped"`;
`log_file` is relative to `<out>`).

Exit codes: `0` when every required (non-advisory) gate passes (or on
`--dry-run` / `--help`), `1` when any required gate fails, `2` on invalid CLI
arguments or missing required tools/inputs. Temporary staging directories are
removed on `EXIT`, `HUP`, `INT`, and `TERM` after `chmod -R u+w`.

### GitHub Actions workflow

`.github/workflows/bsqlite-trust.yml` runs with `permissions: contents: read` on
non-draft pull requests touching `pkg/bsqlite/**`, `pkg/bsqlite/compat/**`,
`pkg/verify/**`, `tools/bsqlite-trust/**`, `compiler/own/**`, `compiler/cfg/**`,
or the workflow file itself, daily on `schedule`
(`23 10 * * *`, `nightly` profile), and on `workflow_dispatch` (`pr` or
`nightly`).

- `lint-and-c-build` (`ubuntu-latest`): runs `sh -n` and `shellcheck -s sh -S warning`,
  verifies `sqlite3.map`/`sqlite3.exp` parity, builds `diff_fuzz` and
  `slt_runner`, syntax-checks `pkg/bsqlite/compat/test_abi.c` (direct and
  `-DBS_TEST_DLOPEN`), and runs `nightly.sh --dry-run` for all three profiles.
- `trust-pr` (`blacksmith-8vcpu-ubuntu-2404`): installs `clang-23`, `lld-23`,
  `libclang-rt-23-dev`, `libsqlite3-dev`, `sqlite3`, and `jq`, downloads the
  seed pinned in `.github/release/seed.json` via `.github/release/seed.sh` to
  build the checkout's Stage-1 `blood` compiler (via
  `tools/stage-bootstrap-ws.sh`), runs `nightly.sh` (`pr` with
  `--fuzz-seconds 0` on PRs; `nightly` with `--fuzz-seconds 60` on schedule or
  manual `nightly` dispatch), and uploads the report artifact for 14 days.
