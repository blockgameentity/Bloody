# blood-test

End-to-end `blood test` latency, peak RSS, per-phase breakdown, and optional head-to-head rival
benchmark suite. Strict POSIX `sh` + `awk` + `jq` (zero Python; prefers a single-process `perl` `Time::HiRes` `CLOCK_MONOTONIC` wrapper (also enforcing `--timeout` when `timeout`/`gtimeout` is absent), falling back to `date +%s%N`, failing fast if neither sub-second clock is present).

## Isolation & Methodology

- **Clean staging:** Copies only committed `HEAD` files via `git archive HEAD` (uncommitted local edits are ignored; the staged commit SHA is recorded in `policy.corpus_commit`) into an isolated
  scratch directory under normalized `TMPDIR` (falling back to `tar` excluding `.blood`/`.git`/`target`
  when outside a git repo). Probe `.base` templates live outside the scanned workspace tree.
- **Uninstrumented timing:** Timed `blood test` invocations run **without** `--self-profile` so
  profiler overhead never skews wall clock. Peak RSS (`peak_rss_mib`) and per-phase durations
  (`phases_ms`) come from a separate untimed run. `phases_ms` always includes the six base keys
  `{check,emit,link,test_run,select,dispatch}` (`null` when absent), merged with every stage row
  scraped from the `--self-profile` `stage` table plus `unattributed` when reported (falling back
  to standalone legacy lines for those six keys when no stage table is emitted).
- **Environment scrubbing:** Done before the timer starts. By default, all `BLOOD_*` and `B2_*`
  variables except `BLOOD_STD_STORE` are scrubbed (`--keep-env` preserves them for explicit matrix
  runs), `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` are unset, and a UTF-8 `LC_CTYPE` is preserved so
  UTF-8 tests (such as `apps/bwc -m`) run accurately (`LC_ALL=C` is scoped strictly to `awk`/`sort`).
- **Strict parity:** Every prime and sample parses the tool's actual summary line (not just exit
  code), rejecting missing summaries, wrong counts, or violated cache/execution contracts.
  Execution errors (`status: "error"`) are tracked separately from parity failures
  (`status: "parity_failed"`).

## Workloads

| Case | Package | Prime | What it measures |
|---|---|---|---|
| `toml-cold-noload` | `pkg/toml` (pure) | none | Cold compile + run from fresh DB |
| `toml-cold-load` | `pkg/toml` (pure) | `blood load .` | Cold compile + run after load |
| `toml-warm` | `pkg/toml` (pure) | `load` + `test` | Full-run verdict replay (`executed == 0`) |
| `toml-edit-1` | `pkg/toml` (pure) | `load` + `test -k` | Single-line filtered test-source edit (`executed == 1`) |
| `toml-edit-ws` | `pkg/toml` (pure) | `load` + `test -k` | Top-of-file comment edit after `namespace` (`executed == 0`) |
| `bwc-cold-noload` | `apps/bwc` (mixed) | none | Cold mixed pure + host-effectful run |
| `bwc-warm-noload` | `apps/bwc` (mixed) | `blood test` | Repeat mixed run without prior load (tracks read-only cache cliff) |
| `bwc-cold-load` | `apps/bwc` (mixed) | `blood load .` | Cold mixed run after load |
| `bwc-warm-load` | `apps/bwc` (mixed) | `load` + `test` | Repeat mixed run after load |
| `bwc-edit-1` | `apps/bwc` (mixed) | `load` + `test -k` | Single-line filtered test-source edit in mixed app |
| `bsed-cold` / `bsed-warm` / `bsed-edit-1` | `apps/bsed` + `pkg/regex` + `pkg/verify` | `load` (+ `test`) | Multi-package workspace (catches cohort shattering) |
| `bjq-cold` / `bjq-warm` / `bjq-edit-1` | `apps/bjq` + `pkg/regex` + `pkg/verify` | `load` (+ `test`) | Larger multi-package workspace (`--profile full`) |
| `batch-12-cold` | `batch12` (synthetic 12-file pure) | none | Cold compile + run from fresh DB, no prior load (`cold-noload`; via `--cases`) |
| `batch-12-warm` | `batch12` (synthetic 12-file pure) | `load` + `test` | Full-run verdict replay after `blood load .` (`warm-load`, `executed == 0`; via `--cases`) |
| `batch-12-edit-1` | `batch12` (synthetic 12-file pure) | `load` + `test -k` | Single-line filtered test-source edit (`executed == 1`; via `--cases`) |
| `self-edit-build` | `blood-compiler` (staged repo) | `load --stage-only .` + `build --dev` | Repeated 1-line semantic delta rebuild of `compiler/drive/cli.blood` (`blood.drive.main`; skipped if absent; all `counts` keys `null`; via `--cases`) |
| `rivals` (`--rivals`) | Matched 51-test pure LCG | per row | Cold, warm, and filtered 1-line test-source edit vs `cargo`, `go`, `zig`, `bun` |

*Note on `edit-1`:* changes a single test line calling a stable helper with a new input and its
precomputed constant expected output — measuring filtered test-source edit latency, not
production-code invalidation.

*Note on `--rivals`:* all 5 languages assert against precomputed integer constants (exact in `u64`,
`uint64`, and IEEE-754 double). Rivals get isolated scratch `HOME`/`TMPDIR`/`XDG_CACHE_HOME` and
scrubbed `RUSTFLAGS`/`RUSTC_WRAPPER`/`GOFLAGS`/`GOENV`/`GOWORK`/`LD_PRELOAD` (preserving installed
`RUSTUP_HOME`/`CARGO_HOME`/`GOROOT`). Go's cold `GOCACHE` is pre-warmed with `go build std` so cold
times reflect the project build (matching prebuilt std in Blood, Rust, and Zig); Go warm hits are
parsed from `go test -json` (`Cached: true`) and reported as cached rather than executed. Cargo runs
`--lib --offline` (skipping doctests) with default concurrency unless `--cargo-jobs N` is passed.
Blood runs both raw (`warm`/`edit`, primed with one ordinary `blood test`) and `postload`
(`warm-postload`/`edit-postload`, primed with `blood load .` + `blood test`) side by side.

## Usage

```sh
# Quick inner-loop check (toml + bwc)
sh bench/blood-test/run.sh --blood ./blood --profile quick --runs 1

# Head-to-head rivals (cargo, go, zig, bun; uninstalled rivals auto-skip)
sh bench/blood-test/run.sh --blood ./blood --rivals --runs 3 --out /tmp/rivals.json

# Generate baseline and candidate reports, then compare via blood-dev bench-run
blood-dev bench-run --suite blood-test --blood ./blood-base --runs 3 --out /tmp/base.json
blood-dev bench-run --suite blood-test --blood ./blood-new  --runs 3 --out /tmp/cand.json
blood-dev bench-run --compare /tmp/base.json /tmp/cand.json --fail-on-regression
```

### Optional flags & JSON fields

- **`--warm-home`** (or `BENCH_BLOOD_TEST_WARM_HOME=0|1`): reuses one shared `HOME` across
  `cold-noload` and `cold-load` Blood cases instead of allocating a fresh `HOME` per cold repeat.
  When any `*-cold*` case is selected, the shared `HOME` is primed once (untimed, outside all rows);
  if priming fails, the harness logs a note and falls back to fresh `HOME`s for cold cases.
  `policy.warm_home` records effective usage (`true` when enabled and priming succeeded or no
  `*-cold*` case was selected; `false` otherwise). Each row records `home_mode`: `"fresh"`,
  `"warm"`, or `null` (skipped `self-edit-build` and non-Blood rival rows); `cold-noload` /
  `cold-load` rows report `"warm"` only when `--warm-home` is active, `warm-*` / `edit-*` /
  `self-edit-build` / Blood
  warm and edit rival rows report `"warm"`, and `rival-50-cold-blood` always uses `"fresh"`.
- **`--dev-stats`**: sets `BLOOD_DEV_STATS` on untimed `--self-profile` test probes only (never on
  timed runs, `--warm-home` priming, or `self-edit-build` build probes, because `BLOOD_DEV_STATS`
  bypasses the build-product cache). When an untimed probe passes parity and writes a non-empty
  `.declines` sidecar or `BLOOD_DEV_STATS` file, the row includes
  `dev_declines: { count, lines, complete, source }` (total lines and deduplicated lines; omitted
  otherwise), preferring a non-blank `.declines` sidecar (`source: "declines_sidecar"`,
  `complete: true`) and otherwise filtering `decline=` lines from the single-line
  `BLOOD_DEV_STATS` file (`source: "last_stats_line"`, `complete: false`).
- **`--fsync-probe`**: runs a 50-sample 4 KiB write/flush/fsync probe (via `perl` `Time::HiRes`
  `CLOCK_MONOTONIC`) and attaches `host.fsync_probe: { samples: 50, median_ms, p95_ms }` (`null` if
  unavailable or failed; omitted unless `--fsync-probe` is passed).

Set `BENCH_BLOOD_TEST_PROFILE` (`quick`/`default`/`full`), `BENCH_BLOOD_TEST_CASES`,
`BENCH_BLOOD_TEST_RIVALS` (`0`/`1`), or `BENCH_BLOOD_TEST_WARM_HOME` (`0`/`1`) when invoking
through `blood-dev bench-run`.