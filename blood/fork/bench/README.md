# `bench/`

Declarative benchmark registry and unified `blood-dev bench-run` runner for Blood suites.

## Files

- `bench/manifest.json` — schema 1 registry of every benchmark suite (`active` and `planned`), its target path, thread policy, rivals, corpus ID, fairness environment, parity mode, regression gates, and metrics.
- `blood-dev bench-run` (`apps/bdev/bench/run/`) — runner that lists, validates, executes active suites, writes a single schema 1 JSON report, and compares reports against a baseline.
- `blood-dev bench-validate` (`apps/bdev/bench/validate.blood`) — schema and invariant checker for `bench/manifest.json`.
- `apps/bdev/bench/run/run_tests.blood` and `apps/bdev/bench/cli/suite_tests.blood` — unit tests for `bench-run` and `bench-cli-suite`; `bench/tests/manifest_test.sh` — self-tests for the remaining `bsqlite` and `blood-test` shell harnesses.

## Usage

```sh
# List suites
blood-dev bench-run --list
blood-dev bench-run --list --status active --tag cli
blood-dev bench-run --list --json

# Validate the manifest
blood-dev bench-run --validate

# Preview planned commands without building or running rivals
blood-dev bench-run --dry-run --suite cli-bwc

# Run one suite or all active suites
blood-dev bench-run --suite cli-bwc --runs 10 --out bench/out/bwc.json
blood-dev bench-run --suite all --tag pr-eligible --check-quiet --max-load 0.5
blood-dev bench-run --suite bsed,bsort,bdu,bhash --runs 10 --check-quiet --pin-core 0 --out bench/out/cli4.json

# Lock and verify host rival versions (no hostname, username, or home paths)
blood-dev bench-run --lock-rivals bench/out/rivals.lock
blood-dev bench-run --check-rivals bench/out/rivals.lock
blood-dev bench-run --check-rivals --suite bsed,bsort,bdu,bhash bench/out/rivals.lock

# Attach separate 1-shot untimed libcnt.so counters (Linux, cli-suite only)
sh tools/prof/build.sh
blood-dev bench-run --suite bhash --runs 10 --collect-counters --out bench/out/bhash.json

# Compare against a baseline report
blood-dev bench-run --suite cli-bwc --compare baseline.json --fail-on-regression
blood-dev bench-run --compare baseline.json candidate.json --fail-on-regression
```

`--suite all` runs only `active` suites matching `--tag` (if given). Naming a `planned` suite explicitly exits non-zero.

## Relationship to underlying harnesses

- `cli-suite` (`cli-bgrep`, `cli-bfd`, `cli-bjq`, `cli-bawk`, `cli-bdiff`, `cli-bwc`, `bsed`, `bsort`, `bdu`, `bhash`): delegates to `blood-dev bench-cli-suite --tool <name> --runs <N>` with `BENCH_BIN` isolated to a per-run temporary directory (unless `BENCH_BIN` is set explicitly) so edits and `--blood` overrides never reuse stale binaries, and folds its full schema 1 JSON payload into `suites[].data`. See [CLI suite](#cli-suite-blood-dev-bench-cli-suite) for its corpus, workloads, parity gate and JSON.
- `bsqlite`: delegates to `bench/bsqlite/run.sh --rounds <N>` (default `3`, or `--runs` when set) with `--out-dir` isolated to a per-run temporary directory (unless `BENCH_BSQLITE_OUT_DIR` is set), builds `libbsqlite.so` and the C11 harness against `libsqlite3`, and folds its schema 1 JSON and `parity.ok` into `suites[].data`.
- `compress`: builds and runs the workspace package `bench/compress` (`bench.compress.run.main`), captures its TSV rows, CRC-32 values, retired instructions, and peak RSS into `suites[].data`. Set `COMPRESS_BENCH_CHECK=1` to enable `--check` against `bench/compress/results/<label>.tsv`.
- `ui` (`blood-pkg`): builds and runs `bench/ui` (`bench.ui.main`) headless and validates its JSON payload.
- `blood-test`: delegates to `bench/blood-test/run.sh` (default `--runs 3`) and validates its JSON output.
- Opt-in suites outside `workspace.blood` (`1brc`, `jsonbench`, `tasks`, `ingress`, [`io-uring`](io-uring/README.md), `wasm`, `bvr`, [`zoekt`](zoekt/README.md)) and not-yet-wired tool/engine suites remain `status: "planned"` until automated runners are attached.

## CLI suite (`blood-dev bench-cli-suite`)

`blood-dev bench-cli-suite` (`apps/bdev/bench/cli/`) compares the Blood CLI tools (`bgrep`, `bfd`,
`bjq`, `bawk`, `bdiff`, `bwc`, `bsed`, `bsort`, `bdu`, `bhash`) with the system programs they
replace (`rg`, `fd`, `jq`/`jaq`, `mawk`/`gawk`, `diff`, `wc`, `sed`, `sort`, `du`,
`sha256sum`/`b3sum`) on deterministic synthetic corpora, and writes one machine-readable schema 1
JSON report. `blood-dev bench-run` drives it for the `cli-suite` manifest entries (see
[Relationship to underlying harnesses](#relationship-to-underlying-harnesses)); it can also run on
its own.

Timing, ABBA interleaving, warmups and peak RSS come from Blood's own
[`apps/bbench`](../apps/bbench/README.md), built from the same checkout with the same compiler.
The runner additionally computes **SHA-256 of every command's stdout** and refuses to record a
timing unless every candidate on a workload produced the same bytes and exit code.

### Run

```sh
# all ten tools, ten timed runs each
blood-dev bench-cli-suite --tool all --runs 10

# one lane, report to a path of your choice
blood-dev bench-cli-suite --tool bfd --runs 6 --out target/cli-suite-bfd.json

# pin execution to core 0 and attach 1-shot untimed libcnt.so counters (Linux)
blood-dev bench-cli-suite --tool bhash --runs 10 --pin-core 0 --collect-counters target/prof/libcnt.so

# stdout instead of a file
blood-dev bench-cli-suite --tool bwc --runs 6 --out -
```

Optional flags and environment variables (`blood-dev bench-cli-suite --help` lists them all):
- `--pin-core SPEC` (`BENCH_PIN_CORE`): pin timed runs and counter runs via `taskset -c SPEC` (on Unix, each timed child is pinned after a `taskset` probe so `bbench`'s pipe drainer is free to run on other cores, with `--bin` preserving candidate metadata; exit `2` on invalid spec, `3` if `taskset` is missing).
- `--collect-counters LIBCNT` (`BENCH_LIBCNT`): after a passing `bbench` run, run each candidate once untimed under `LD_PRELOAD=LIBCNT` (`CNT_FORMAT=json`) and attach `counters` to `candidates[]`. Linux only; path must not contain `:` or whitespace.
- `BENCH_WARMUP` (default `3`), `BENCH_REBUILD=1` (regenerate the corpus), `BENCH_KEEP=1` (keep the per-run work directory).

`--runs` is the number of timed runs per command. `bbench` needs at least **6 paired runs** before
it will crown a winner; fewer runs still produce valid JSON but every verdict is `Inconclusive`
(`InsufficientSamples`), which is the honest answer. The default is 10.

The report defaults to `bench/cli-suite/out/cli-suite.json`; the runner creates the directory, and
`bench/.gitignore` ignores every `out/`.

### Requirements

The harness itself is written in Blood. It generates the corpus, hashes output, sorts lines and
assembles the JSON in-process, so it needs no shell, `awk`, `jq` or `sha256sum` of its own. It needs:

- The `blood` compiler CLI (`BLOOD=/path/to/blood`, else `blood` on `PATH`, else `~/blood-head`).
  The runner builds `apps/bbench` and each Blood tool with `blood build` into `bin/` of a private
  per-run work directory (`$TMPDIR/cli-suite.XXXXXX`, mode `0700`, removed afterwards unless
  `BENCH_KEEP=1`), so it never times a stale binary. Set `BENCH_BIN` to reuse prebuilt tools from
  that directory; missing ones are built into it. It never rebuilds the compiler.
- Unless `BLOOD_CC` is set, the runner looks for `clang-23` on `PATH`, then checks
  `/usr/lib/llvm-23/bin/clang` and `/opt/homebrew/opt/llvm@23/bin/clang`.
- `taskset` only for `--pin-core`.

The rivals are what the comparisons measure, not harness dependencies: `rg`, `fd`, `jq`, `mawk` or
`gawk`, `diff`, `wc`, `sed`, `sort`, `du`, `sha256sum`, and optionally `jaq` and `b3sum`. A lane
needs at least one installed rival. Missing rivals are recorded under `skipped`; a lane with no
rival at all is skipped when `--tool all`, and is an error when named explicitly. Each lane's
expected rival flavor (for example GNU coreutils for `wc`, `sort` and `du`) is in its
`bench/manifest.json` notes.

### Deterministic corpus

The corpus is generated on first use into `BENCH_CORPUS`, which defaults to a per-user cache:
`$XDG_CACHE_HOME/blood/bench-corpus`, else `$HOME/.cache/blood/bench-corpus`, else
`$TMPDIR/blood-bench-corpus-u<uid>` (`%LOCALAPPDATA%\blood\bench-corpus` on Windows). The
fixed-seed generators live in `apps/bdev/bench/cli/corpus.blood`. Generation is versioned
(`cli-suite-corpus-v3`); a mismatched or missing `.complete` marker regenerates every artifact, and
`BENCH_REBUILD=1` forces it. The runner refuses to clear a directory without its ownership
marker, and refuses symlinked, group- or world-writable, or foreign-owned corpus directories.

| id | artifact | shape |
|---|---|---|
| `log50m` | `log50m.txt` | 500,000 log lines, ~50 MB, ~5% `ERROR`, `NEEDLE_A` every 997th line |
| `ndjson100k` | `events.ndjson` | 100,000 JSON records, ~15 MB |
| `json15m` | `array15m.json` | the same 100,000 records as one JSON array, ~15 MB |
| `tsv500k` | `rows500k.tsv` | 500,000 tab-separated rows |
| `csv500k` | `rows500k.csv` | the same rows as CSV with a header |
| `tree10k` | `tree/` | 100 directories × 100 files, mixed `.log`/`.txt`/`.blood`/`.json` |
| `diff_old50k`, `diff_new50k` | `old50k.txt`, `new50k.txt` | 50,000-line pair with changed, deleted and inserted lines |
| `nums500k` | `nums500k.txt` | 500,000 unsorted integers in `-50000..50000` with duplicates |

Big artifacts carry their byte count and SHA-256 in the report; the tree carries its file count and
a SHA-256 over the sorted relative path list.

### Workloads

Every command runs from the same process environment, on the same corpus, with no TTY (the tools'
redirected-output formatting). On Unix, timed stdout is drained through `bbench --output pipe`;
when `--pin-core` is set, `taskset` is probed first and applied to each timed child (with `--bin`
set to the candidate binary) so the pipe drainer is free to run on other cores. For `bgrep`
(`tree_count_1t`, `tree_count_mt`), `bfd` (`tree_ext`, `tree_match`) and `bdu` (`tree_b_1t`),
the runner sorts stdout lines under `LC_ALL=C` before comparing digests, preserves duplicate
lines, and times the commands with `bbench --verify-sort` (avoiding `--sort path`, which disables
ripgrep's parallel directory walk; `tree_count_mt` uses each tool's default parallelism subject to
CPU affinity and worker cap). The `bgrep` lane also sets `BGREP_NO_CACHE=1`.

| tool | rival | workload | command |
|---|---|---|---|
| `bgrep` | `rg` | `log_count_1t` | `--no-config -j1 -c ERROR log50m.txt` |
| `bgrep` | `rg` | `log_regex_1t` | `--no-config -j1 'svc-(0[0-9]\|1[0-5]).*ms=[89][0-9]{2}' log50m.txt` |
| `bgrep` | `rg` | `tree_count_1t` | `--no-config -j1 -c NEEDLE_A tree/` |
| `bgrep` | `rg` | `tree_count_mt` | `--no-config -c NEEDLE_A tree/` |
| `bfd` | `fd` | `tree_ext` | `-t f -e log . tree/` |
| `bfd` | `fd` | `tree_match` | `-t f file_07 tree/` |
| `bjq` | `jq` | `ndjson_levels` | `-r .level events.ndjson` |
| `bjq` | `jq` | `ndjson_select` | `-c 'select(.status >= 400) \| {id, level, ms}'` |
| `bjq` | `jaq` (optional) | `ndjson_levels_jaq` | `-r .level events.ndjson` |
| `bjq` | `jq` | `json_array_select` | `-r '.[] \| select(.status >= 500) \| .id' array15m.json` |
| `bawk` | `mawk` and `gawk` | `tsv_sum` | `-F '\t' '{s+=$3} END{printf "%.0f\n", s}'` |
| `bawk` | `mawk` and `gawk` | `csv_errors` | `-F, 'NR>1 && $5==500 {n++} END{print n}'` |
| `bdiff` | `diff` | `unified50k` | `-u --label old --label new old50k.txt new50k.txt` |
| `bwc` | `wc` | `log_lines` | `-l log50m.txt` |
| `bwc` | `wc` | `log_chars` | `-m log50m.txt` |
| `bwc` | `wc` | `tsv_words` | `-w rows500k.tsv` |
| `bsed` | `sed` | `log_sub` | `'s/ERROR/FATAL/g' log50m.txt` |
| `bsed` | `sed` | `log_delete` | `'/DEBUG/d' log50m.txt` |
| `bsed` | `sed` | `log_filter` | `-n '/ERROR/p' log50m.txt` |
| `bsed` | `sed` | `log_ere_multi` | `-E -e 's/svc-([0-9]+)/S\1/' -e '1,250000s/INFO/OK/' -e '/DEBUG/d' log50m.txt` |
| `bsort` | `sort` | `lex_1t` | `--parallel=1 log50m.txt` (1T-vs-1T) |
| `bsort` | `sort` | `numeric_1t` | `--parallel=1 -n nums500k.txt` (1T-vs-1T) |
| `bsort` | `sort` | `unique_1t` | `--parallel=1 -u nums500k.txt` (1T-vs-1T) |
| `bsort` | `sort` | `reverse_1t` | `--parallel=1 -r nums500k.txt` (1T-vs-1T) |
| `bdu` | `du` | `tree_sb_1t` | `-j 1 -sb tree/` vs `-sb tree/` (apparent bytes, 1T-vs-1T) |
| `bdu` | `du` | `tree_sk_1t` | `-j 1 -sk tree/` vs `-sk tree/` (1 KiB blocks, 1T-vs-1T) |
| `bdu` | `du` | `tree_b_1t` | `-j 1 -b tree/` vs `-b tree/` (sorted parity, 1T-vs-1T) |
| `bhash` | `sha256sum` | `sha256_log50m` | `--sha256 log50m.txt` vs `log50m.txt` |
| `bhash` | `sha256sum` | `sha256_batch` | `--sha256` across 7 corpus files |
| `bhash` | `b3sum` (optional) | `blake3_log50m` | `--blake3 log50m.txt` vs `--num-threads 1 log50m.txt` |

`bdiff` and `diff` both exit 1 on different files, so that lane runs `bbench --ignore-failure`
and still requires both exit codes and both stdout SHA-256 values to match. Unified diff output is
order-sensitive, so it is hashed verbatim: the `bdiff` lane never sorts or passes
`--verify-sort`.

### Parity gate

Before `bbench` is allowed to time a workload, `bench-cli-suite` runs every candidate once, captures stdout
and its exit code, optionally sorts the output, and compares the SHA-256 digests. A mismatch marks
the workload `parity.ok: false` and `status: "parity_failed"`, sets its `winner` to `null`, names
the offending rival on stderr, records an error, skips `bbench` timing entirely, and makes the
process exit 1 after the report is written. No timing is collected and no winner is ever crowned
for output that did not match. `bbench` then performs its own mandatory BLAKE3 + exit-code parity
check on each timed command, so a mismatch must survive two independent gates to reach the JSON.

### JSON (schema 1)

The document is chart-ready and self-describing:

- `schema: 1`, `generated_at`, `machine` (`os`, `arch`, `kernel`, `cpu`, `cores`).
- `runner`: `name` and `script` (both `"blood-dev bench-cli-suite"`), report `version`, engine
  (`bbench`), `runs`, `warmup`, `order`, `pin_core` (`null` when unset), `counters`
  (`"libcnt.so"` or `null`), and the exact compiler and `bbench` paths and versions.
- `corpus`: every artifact's path, bytes and SHA-256.
- `tools[]`: each Blood binary and rival binary (path, version, SHA-256), then `workloads[]`.
- Each workload: `id`, `command`, `corpus`, `verify_sort`, `status` (`"ok"`,
  `"parity_failed"`, or `"error"` when `bbench` exits nonzero or its report does not match the
  candidates), `winner`, `parity` (the SHA-256 gate's candidate list), and `candidates[]`
  with `median_ms`, `mean_ms`, `peak_rss_mib`, `speedup {verdict, ratio, ci_lo, ci_hi, reason}`,
  `winner`, and (when `--collect-counters` is enabled) `counters`. A workload that fails the SHA-256 gate has an empty `candidates[]`; one that fails `bbench`
  parity (`parity_ok` and `parity_checked` must both be `true` and every row `BASELINE`/`PASS`
  with the expected exit code on every sample) keeps its candidate diagnostics only when `bbench`
  itself exited 0; a nonzero `bbench` exit (as on a real `DIFFER`) leaves an `error` workload with
  empty `candidates[]`. Only an `ok` workload publishes any `winner`.
- `parity {comparisons, mismatches, ok}` and `summary {tools, workloads, comparisons, blood_wins,
  rival_wins, inconclusive, mixed, errors}`.

`speedup.ratio` is `median(baseline / candidate)`, so `> 1` means the candidate (the rival) is
faster. A rival's `winner` is `"blood"` only when the shared judge returns `Slower` for the rival
(equivalently `ratio` clears the effect band below 1); a `Faster` rival wins, and an
`Inconclusive` comparison crowns nobody. A workload's `winner` is `"mixed"` when its rivals split.

Example skeleton (paths shortened):

```json
{
  "schema": 1,
  "machine": {"os": "Linux", "arch": "x86_64", "kernel": "6.12.115", "cpu": "AMD EPYC 9554P 64-Core Processor", "cores": 8},
  "runner": {"name": "blood-dev bench-cli-suite", "schema": 1, "version": 1, "engine": "bbench", "runs": 10, "warmup": 3, "order": "abba"},
  "corpus": {"version": "cli-suite-corpus-v3", "artifacts": [{"id": "log50m", "bytes": 50347177, "sha256": "5cd8bb32..."}]},
  "tools": [{
    "tool": "bwc",
    "blood": {"name": "bwc", "version": "bwc 0.1.0", "sha256": "..."},
    "rivals": [{"name": "wc", "version": "wc (GNU coreutils) 9.4", "sha256": "..."}],
    "workloads": [{
      "id": "tsv_words",
      "parity": {"ok": true, "baseline_sha256": "..."},
      "candidates": [
        {"name": "bwc", "median_ms": 5.131, "peak_rss_mib": 3.16, "winner": null},
        {"name": "wc", "median_ms": 47.932, "peak_rss_mib": 3.16, "speedup": {"verdict": "Slower", "ratio": 0.1068}, "winner": "blood"}
      ],
      "winner": "blood"
    }]
  }],
  "parity": {"comparisons": 3, "mismatches": 0, "ok": true},
  "summary": {"tools": 1, "workloads": 3, "comparisons": 3, "blood_wins": 1, "rival_wins": 0, "inconclusive": 2, "mixed": 0, "errors": 0}
}
```

### Notes on honesty

- Every candidate is a real, unmodified system binary; the Blood side is built from this checkout.
- Timings include process spawn and wait4 overhead, so sub-5 ms workloads are spawn-dominated and
  `bbench` warns about them. Prefer the larger corpora when quoting a ratio.
- `bbench` withholds a crown when the 95% bootstrap interval overlaps 1.0, the host is noisy, or
  the effect is under its 2% practical-effect floor. The JSON keeps the reason; do not flatten
  `Inconclusive` into a win.
- The report records absolute corpus, binary and compiler paths. Publish the numbers, not the raw
  JSON, unless the host paths are acceptable; `out/` is gitignored for that reason.

## Honesty gates
- Every manifest entry must declare `parity.required: true`.
- Every active entry must declare at least one rival, unless tagged `self-only`.
- Every entry tagged `compress` or `image-encode` must declare `gates.max_size_delta_pct`.
- `--check-quiet` checks the 1-minute host load average and exits `3` when it exceeds `--max-load` (default `0.5`). Reports record `load_1m`, `cpu_governor` (Linux `cpu<N>/cpufreq/scaling_governor` for the first pinned core or `cpu0` when unpinned, else `null`), and `pin_core` under `machine`.
- `--pin-core SPEC` pins benchmark execution with `taskset -c SPEC` (exits `2` on invalid spec, `3` if `taskset` is unavailable) and records `pin_core`. When omitted, `cli-suite`, `blood-pkg`, and `blood-test` run unpinned (`BENCH_PIN_CORE`, `BENCH_LIBCNT`, and caller `LD_PRELOAD` are cleared for `cli-suite` workload runs to keep provenance accurate), while `bsqlite` retains its own default CPU pin (`bench/bsqlite/bench_v2.c`).
- `--lock-rivals [FILE]` emits a deterministic, sorted schema 1 lockfile (honoring `umask`) of every manifest rival plus `cc`, `jq`, `rustc`, `uname -srm`, Linux `ldd --version` first line (stored under `host.glibc`, `null` off Linux), and sanitized CPU model (home paths, `/home/<user>`, `/Users/<user>`, hostname, and username — including `id -un` fallback and case-insensitive word matching — are redacted before 200-char truncation; `--manifest` is treated as trusted because `version_cmd` runs via `sh -c`). `--check-rivals FILE` exits `1` on missing rivals or version drift across active suites' required rivals (or the `--suite` selection, plus installed optional rivals), and exits `2` on malformed lockfiles.
- `--collect-counters` resolves `libcnt.so` (from `$PROF_LIBCNT`, `target/prof/libcnt.so`, or `tools/prof/libcnt.so`; exits `2` with a build hint if missing) and runs a separate 1-shot untimed `LD_PRELOAD` pass per `cli-suite` candidate so wall-clock timings stay unpolluted. `libcnt.so` records `libc` allocator and memory-copy counts (`malloc`, `calloc`, `realloc`, `free`, `allocB`, `memcpy`, `memcpyB`, `memmove`, `memmoveB`, `memset`, `memsetB`), not hardware retired instructions or cycles.
- `blood-dev bench-run` exits `1` whenever any suite records `parity_failed` or `error`.
- `--compare --fail-on-regression` exits `1` on any parity drop, CRC change, metric exceeding its manifest gate, missing baseline workload/row, or zero overlapping items.

## Output

Reports default to `bench/out/run.json` (`bench/out/` is gitignored). Embedded compiler paths and `cli-suite` payloads include absolute host paths; review or strip host paths before publishing raw JSON.
