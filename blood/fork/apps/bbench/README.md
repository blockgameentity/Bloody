# bbench

A CLI/systems benchmarking tool in Blood (`0 unsafe`; OS timing/process APIs via manifest-declared FFI symbols in `package.blood`). Build: `blood build bbench.main -o bbench`.

## Highlights

- **Output parity (`--verify`, default for `>= 2` commands).** Runs each command once untimed, streams stdout in 64 KiB chunks through `--verify-hash blake3|sha256` (default `blake3`; `std.hash.Blake3`/`std.crypto.Sha256`, compatible with `--verify-sort`), records exit status/byte count, flags `DIFFER`, disqualifies mismatched candidates from speedup ratios, and exits `1`; `--no-verify` opts out. SHA-256 prints the full 64-hex digest; `bbench.v1` records `parity_hash`/`digest`.

- **Scheduling (`--order auto|abba|balanced|sequential|random`, default `auto`).** `auto` picks `abba` for `<= 2` commands and seeded `random` for `>= 3`; `balanced` rotates/reverses cycles. Interleaved rounds (`A, B, B, A` / `0..K` then `(K-1)..=0`) cancel thermal/background drift; samples log `predecessor`; bare direct commands resolve `PATH` once outside timing. Without `--runs`, `--min-time` (default `3.0` s) runs until both `--min-runs` (default `10`) and the budget are met, capped by `--max-runs` (default `10000`); `sequential` disables the default budget and rejects `--min-time > 0`. `--output pipe` (Unix-only; rejected on Windows) drains timed stdout through a pipe instead of `/dev/null`.

- **Resource telemetry and binary inspection.** Reports monotonic wall time, peak RSS, user/system CPU. Unix `wait4` reports minor/major page faults and voluntary/involuntary context switches; Windows supplies total page faults only. The split/context switches show `n/a` (`null` in JSON) on Windows and ingested JSONL; When available, `page_faults`/`page_faults_median` give per-sample totals and per-command medians. Inspection covers ELF64/Mach-O 64 stripped size, `.text` size, and linkage.

- **Statistical judge and export.** Paired ratios/verdicts come from `std.perf.stats`: paired ABBA ratios, deterministic 2,000-resample percentile bootstrap, MAD/IQR and bimodality gates. An uncrowned ratio names the gate (`1.04x [0.95..1.14] · inconclusive (noisy host)`). Reports median ± MAD, 95% bootstrap CI, mean ± σ, IQR (p25–p75), p95, min…max, CV%, Peak RSS, outlier/cold-cache/spawn-floor warnings; `CV > 10%` or a sample beyond `Q3 + 3×IQR` prints `NOISY`. Two-sided Welch's t-test vs baseline (exact Student-t p-value); terminal summaries show speedup/CI/p-value or `inconclusive (<reason>)`; `--compare` uses `no significant diff (p = …)`. Outputs terminal, `--markdown <path>`, and `--json <path>` (`bbench.v1`).

- **Baseline comparison and regression gate.** `--compare <baseline.json>` matches rows by label (then position) against any saved `--export-json` report; reports speedup, independent-samples bootstrap CI, Welch p-value, percent change, and verdict per command. `--fail-on-regression <pct>` exits `1` only when a slowdown has `p < 0.05`, both Welch mean and median delta say slower, and it exceeds `pct`%; skewed mean/median disagreement prints `mixed / inconclusive` and never fails.

- **PMU, pinning, load gate, and epoch lock (`std.perf`).** `--hw` (Linux opt-in) reads inherited user-space `instructions`, `cycles`, `branch_misses` plus derived `IPC` and baseline-to-candidate instruction ratio (`> 1.0` = fewer instructions) via `std.perf.HwCounters.open_profile_core()` with `time_enabled`/`time_running` scaling; medians appear in terminal, `--markdown`, and additive `bbench.v1` JSON; falls back with notice on macOS/Windows or refused `perf_event_open`. `--pin <CPU>` (Linux, `0..1023`) saves/restores parent affinity, pins via Linux affinity syscalls (children inherit), records `pinned_cpu`; exits `2` on invalid CPU/non-Linux. `--max-load <LOAD>` samples 1-minute load (`std.perf.host_loadavg_1m()`) before, after each round, and at end; exits `2` immediately (releasing `--lock`) if any sample exceeds `LOAD` or is unreadable; peak `> 1.0` flags `NOISY`. `--lock`/`--lock=<DIR>` acquires `std.perf.EpochLock` (default `<tmp>/bbench-epoch-lock`), renews every `stale_after_ns / 4` (150 s default) between runs, verifies release; exits `2` when held, lost mid-run, or unable to renew/release.

- **ISA scan (`--check-isa`, `--forbid-avx512`).** Runs `llvm-objdump` (`--x86-asm-syntax=att`) or `objdump` (`-M att`) with `-d --no-show-raw-insn` once outside timing on every resolved x86-64 binary (including `--bin`), streaming disassembly to count `%zmm0..31`/`%ymm0..31` (ignoring `#` comments and inline `<...>`); EVEX AVX-512VL on `%xmm`/`%ymm` or `%k0..%k7` is excluded from `%zmm`. Advisory `--check-isa` records unverified/skipped notes and omits counts for unresolved binaries, scripts, files `> 256 MiB`, unrecognized formats/architectures, empty disassembly, or targets changed before execution; `--forbid-avx512` fails closed (exit `2`) on all of these, missing tool, disassembly failure, or identity change, and exits `1` when any x86-64 binary has `zmm_insns > 0`. On dynamically linked Linux ELF64 x86-64 binaries it walks up to 64 unique canonical `DT_NEEDED` libraries via `ldd` under effective child cwd/loader environment (`needed_libs`/`readelf` fallback when no loader override is active), per-file 256 MiB limit, excluding `linux-vdso`/loaders — glibc `libc.so.6` carries AVX-512 IFUNCs, so `--forbid-avx512` flags it unless `--no-isa-deps` is passed. Binary identity is re-checked before/after disassembly and before each parity/warmup/timed/RSS phase for verified and known non-x86-64 targets (already-unverified advisory `--check-isa` targets keep their original `isa_note` instead of re-checking; covers `--prepare`/`--cleanup` hooks and external replacement; strict drift runs `--cleanup` only if `--prepare` ran). `--shell` resolves only plain single commands (with optional `<`/`>`/`>>`/`1>`/`2>` redirections to plain unquoted targets; plain quoted arguments are accepted, while quotes or `=` in token 0, quotes in redirection targets, `$`/`` ` ``/`\` inside double quotes, metacharacters, expansions, globs, comments, heredocs, nested shells, wrappers/keyword dispatchers — checked on both token and canonical basename — and common POSIX/bash/zsh/dash plus `cmd.exe` builtins are rejected; not exhaustive — use a path or `--bin`). On Unix, `PATH` lookup requires an executable regular file (`X_OK`); relative paths containing a separator resolve inside `--cwd`, direct Unix bare-name lookup resolves relative `PATH` entries against the parent cwd, and `--shell` inference resolves against the effective child `PATH` (after `--env`) and `--cwd`.

- **Fairness metadata and JSONL ingest.** `--tier strict-1to1|idiomatic-safe|unchecked`, `--cpu-target <ISA>`, repeatable `--caveat <TEXT>` (always in `caveats` JSON and under `Caveats:`), `--bytes <N>` (MiB/s, MB/s), positional repeatable `--coded-bytes <N>` (`coded_bytes`, `ratio`, `size_delta_pct` vs baseline); with `--ingest-jsonl`, CLI `--bytes` overrides JSONL `bytes` and positional `--coded-bytes` overrides that command's JSONL `coded_bytes`. `--ingest-jsonl <FILE>` (optional `--strict-hw-mux`) ingests one JSON sample per line (`name`, `wall_ns < 2^62`), sorts by `(round, seq)`, rejects conflicting `bytes` and intra-group `coded_bytes`, and routes to the same judge/parity/ISA/`--compare`/`bbench.v1` pipeline without live load sampling or `--max-load`. With `>= 2` commands, rows may not mix explicit/omitted `round`, per-command `round`s must be unique, and every candidate's sorted `round` sequence must match baseline (else exit `2`). Independently of `--verify`, non-zero `exit_code` on a non-disqualified command exits `1` unless `--ignore-failure`. Cannot combine with positional commands or `--pin` (exit `2`). On offline ingest, `hw_time_running > hw_time_enabled` always exits `2` (live runs clamp `running > enabled` deltas). `--strict-hw-mux` applies to live `--hw` runs (live runs without `--hw` only emit a note) and `--ingest-jsonl`, exiting `2` on unavailable counters, omitted residency fields on hardware-counter rows (wall-time-only ingested rows with no counter fields and neither residency field are accepted), one-sided residency fields, `hw_time_enabled == 0`, or scaled residency (`hw_time_running < hw_time_enabled`). Missing digests never yield `parity_checked: true`/`PASS` (every sample needs a non-empty 64-hex digest unless `--no-verify`); `--name` group reordering remaps `predecessor` (out-of-range `null`). Live receipts record Linux `HostInfo` telemetry, RSS-probe metadata, and `publication_tier` (`publishable` iff `max_load <= 0.5`, `--lock`, `runs >= 10`, and `--pin`; else `exploratory`).

## Usage

```sh
# Direct zero-shell execve mode (default) with mandatory BLAKE3 parity check:
bbench -n bgrep './bgrep -c fn compiler' -n ripgrep 'rg -c fn compiler'

# Unsorted multi-threaded file listing comparison with Markdown + JSON export:
bbench --verify-sort \
  --markdown bench.md --json bench.json \
  -n bfd './bfd .blood compiler' \
  -n fd  'fd .blood compiler'

# Shell pipelines (--shell sh):
bbench --shell sh --no-verify -w 3 -r 15 \
  -n gzip 'gzip -1 -c payload.tar' \
  -n zstd 'zstd -1 -c payload.tar'

# Save a baseline once, then fail CI only on a significant regression larger than 5%:
bbench --json bench-base.json -n blood './bgrep -c fn compiler'
bbench --compare bench-base.json --fail-on-regression 5 -n blood './bgrep -c fn compiler'

# Linux hardware PMU counters, 1-minute load gate, and shared epoch lock:
bbench --hw --max-load 0.5 --lock -n blood './bgrep -c fn compiler' -n ripgrep 'rg -c fn compiler'
```

## Tests

```sh
blood test apps/bbench/
```
