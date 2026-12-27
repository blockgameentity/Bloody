# diff-fuzz

Deterministic cross-backend differential fuzzer for Blood, implemented as a standalone zero-dependency Blood package.

## What it does

- Generates seeded, well-typed, terminating, side-effect-free Blood programs covering all eight integer widths (`i8`–`i64`, `u8`–`u64`), wrapping arithmetic, bitwise and masked shift operations, guarded division/remainder, short-circuit booleans, transparent and wrapped single-field scalar newtypes, mixed-alignment and nested structs, non-Copy structs passed by `move`, `mut` borrows, enums with unit/tuple/named payloads, exhaustive `match` and `is` patterns, `Option<T>` and `??`, fixed arrays with in-place mutation (`for x in mut arr`), tuples, bounded `for`/`while`/stateful `loop`, fuel-bounded recursion, `fails` / `fail` / `?` / `try ... catch`, second-class non-escaping closures, and (with `--fork-pct`) deterministic-value `scope`/`fork` blocks covering plain, heap `str`/`Vec<u8>`, linear, ZST linear, failing, generic `?Discard`, nested, and looped forks under `std.tasks.PoolTasks`.
- Batches `--batch K` cases into one package (`case_0`..`case_{K-1}` with `test "t_i" { assert case_i() == 0u64 }`) and executes them through `blood --json test` with verdict caching disabled (`BLOOD_NO_VERDICT_CACHE=1`).
- Compares normalized outcomes (exact `u64` value, trap kind, failure, timeout, crash, gap, or refusal) across `--modes` (`vm`, `llvm-dev`, `llvm-rel`, `x64`, `guarded`).
- When a batch crashes, times out, or fails `blood check`, binary-searches to the offending seed(s). When a case disagrees across backends, re-runs it in isolation and runs a deterministic block-and-statement `ddmin` shrinker, writing `repro-seed-<S>.blood` and `repro-seed-<S>.json` to `--out`.
- With `--edit-mode`, mutates a tagged helper constant in place and checks that each backend's warm incremental store matches a fresh cold store.
- With `--incremental` (Linux and macOS only), runs a curated multi-step edit-history corpus (reference, const, type, runtime-call, layer/bundle, `@deriver` `quote`, contract, `c_sources`/`@repr(C)`, `cdylib`/`staticlib` + `--emit-header`/`--rt-prefix`, `blood test` verdict, `check`/`lint`, cache-dir routing, `blood run`, `BLOOD_DAEMON=1` + in-place same-mtime, and `x64` lanes) plus seeded multi-step edit chains. Each arm runs under a full replacement environment (`std.sys.Command.env = .Some(...)`) with isolated `HOME`, `XDG_CACHE_HOME`, `BLOOD_CACHE_DIR`, `BLOOD_OBJ_CACHE`, `BLOOD_PKG_CACHE`, `TMPDIR`, and `XDG_RUNTIME_DIR`, comparing warm runs against an empty `fresh` store (default, no bypass variables), `cold` (`BLOOD_QUERY_V2_COLD=1`), or `both`, with BLAKE3 artifact-byte reporting, `ddmin` step-history shrinking, `<cache>/v1/ws`-aware cache-layer ablation (`--bisect`), and `repro.json` + `step-NN/` + `replay.sh` output.

## Build and run

```sh
cd tools/diff-fuzz
blood test
blood build --dev diff_fuzz.main -o /tmp/diff-fuzz

# Offline self-test (verdict normalization, mismatch detection, ddmin shrinking)
/tmp/diff-fuzz --self-test

# Fuzz 50 seeds across VM, LLVM dev, LLVM release, and direct x64
/tmp/diff-fuzz --compiler "$(which blood)" --seed 1 --count 50 --batch 10 --modes vm,llvm-dev,llvm-rel,x64 --out /tmp/repros

# Fuzz a specific seed range with intentional traps (15%) and warm-vs-cold edit checks
/tmp/diff-fuzz --seeds 100..120 --trap-pct 15 --edit-mode --out /tmp/repros

# Fuzz fork/scope cleanup across native backends (vm cannot run PoolTasks)
/tmp/diff-fuzz --compiler "$(which blood)" --seed 1 --count 20 --batch 5 --fork-pct 100 --modes llvm-dev,llvm-rel,x64,guarded --out /tmp/repros

# Run the incremental-vs-fresh corpus and 2 seeded 8-step chains across 4 workers
/tmp/diff-fuzz --incremental --compiler "$(which blood)" --seed 1 --jobs 4 --bisect --out /tmp/inc-repros

# List matching incremental cases without running the compiler
/tmp/diff-fuzz --incremental --list --family refs,comptime
```

## Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--compiler BIN` | `blood` | Compiler binary to invoke. |
| `--seed U64` | `1` | Starting seed when `--seeds` is unset. |
| `--count N` | `20` | Number of programs to generate when `--seeds` is unset. |
| `--seeds START..END` | `""` | Half-open seed range overriding `--seed` and `--count`. |
| `--modes LIST` | `vm,llvm-dev,llvm-rel,x64` | Comma-separated backends (`vm`, `llvm-dev`, `llvm-rel`, `x64`, `guarded`). |
| `--batch K` | `10` | Cases packed into each batch invocation. |
| `--timeout SEC` | unset | Timeout in seconds, `>= 1`, capped at `3600` (defaults to `15` for cross-backend, `60` for `--incremental`; `0` exits `2`). Under `--incremental`, each subprocess gets its own budget rather than a shared step deadline: the compiler gets `SEC`, each built executable run, C-driver compile, and C-driver run gets `min(SEC, 30)`, and `daemon status`/`daemon stop` each get `10` seconds. In cross-backend mode, `SEC` is passed to `blood test --timeout` and each batch invocation gets `min(SEC * slots + 30, 3600)` (with `SEC` and `slots` capped at `3600`). |
| `--out DIR` | temp dir | Output directory for `repro-seed-<S>.{blood,json}` (or a newly created `<case-id>[-N]/{repro.json,replay.sh,step-NN/}` under `--incremental`, never deleting existing directories). |
| `--trap-pct PCT` | `0` | Percentage (`0..=100`) of cases emitting an intentional trap. |
| `--fork-pct PCT` | `0` | Percentage (`0..=100`) of cases emitting `scope`/`fork` blocks (under `std.tasks.PoolTasks`; cannot include `vm`). |
| `--max-shrink-steps N` | `60` | Maximum oracle evaluations while shrinking one reproducer. |
| `--edit-mode` | `false` | Mutate one helper constant and compare warm vs cold stores. |
| `--incremental` | `false` | Run the incremental-vs-fresh edit-history corpus and seeded chains (Linux and macOS only; exits `2` on other hosts). |
| `--oracle MODE` | unset | Incremental oracle (requires `--incremental`): `fresh` (default, or saved mode from `repro.json` under `--replay`; empty dirs, no bypass vars), `cold` (`BLOOD_QUERY_V2_COLD=1`), or `both`. |
| `--family LIST` | `""` | Comma-separated incremental families (`refs`, `layers`, `comptime`, `contracts`, `ffi`, `tests`, `recovery`, `cache`, `run`, `daemon`, `x64`, `chains`; requires `--incremental`). |
| `--filter SUBSTR` | `""` | Run only incremental cases whose id contains `SUBSTR` (requires `--incremental`). |
| `--jobs N` | `1` | Concurrent incremental cases per wave (`>= 1`; requires `--incremental`). |
| `--blood-jobs N` | `2` | `BLOOD_JOBS` passed to each incremental child compiler (`>= 1`; requires `--incremental`). |
| `--std-store DIR` | unset | Optional non-empty `BLOOD_STD_STORE` path (requires `--incremental`). |
| `--chains N` | `2` | Number of seeded multi-step edit chains (`0..=1000`; requires `--incremental`). |
| `--chain-steps N` | `8` | Number of edits per seeded chain (`0..=256`; requires `--incremental`). |
| `--bisect` | `false` | Ablate cache layers on the first mismatch of each failing case (requires `--incremental`). |
| `--no-shrink` | `false` | Skip `ddmin` step-history shrinking on mismatches (requires `--incremental`). |
| `--strict-bytes` | `false` | Treat warm-vs-oracle artifact BLAKE3 differences as mismatches (requires `--incremental`). |
| `--replay DIR` | unset | Replay a saved non-empty reproducer directory through the live runner, restoring saved `oracle` (when `--oracle` is unset) and `strict-bytes` mode (requires `--incremental`; conflicts with `--family` and `--filter`; executes trusted source code). |
| `--list` | `false` | List matching `--incremental` cases and exit (requires `--incremental`). |
| `--self-test` | `false` | Run offline self-tests without invoking the compiler. |
| `--json` | `false` | Emit the final summary as JSON. |

Exit code is `0` when every generated program checks and agrees on a verdict across all selected modes, `1` on any mismatch, compile rejection, timeout, or unanimous non-verdict, and `2` on usage or host I/O error. Under `--incremental`, per-case status precedence is `ERROR` > `MISMATCH` > `FIXTURE_WARN` > `ORACLE_DIFF` > `PASS` (with `SKIPPED` for unmet host requirements). Compiler crashes (signal/non-code exits) on either live comparison arm, oracle timeouts, warm timeouts on skipped steps, I/O failures, and daemon-stop or slot-cleanup failures all report `ERROR` without running further shrinking or bisection (probe I/O or cleanup failures halt probing immediately, while retaining any earlier step mismatches and still saving a reproducer when mismatches were recorded; a compiler crash occurring only inside a shrink or bisect probe rejects that candidate or marks the ablation `Invalid`); a warm-only timeout on a compared step whose oracle succeeded reports `MISMATCH` and preserves its timeout phase during shrinking and bisection. Exit code is `0` when there are no mismatches, fixture warnings, or errors (`SKIPPED` and `ORACLE_DIFF` under `--oracle both` stay `0`), `1` on any `MISMATCH`, `FIXTURE_WARN`, or `ERROR`, and `2` on usage or host I/O error (an explicit `--out` directory is created and verified to resolve to a directory before running cases; a per-case reproducer-save I/O error marks that case `ERROR`, still attempts remaining reproducers and prints the summary, and exits `2`). Warm `BLOOD_DAEMON=1` steps omit non-allowlisted base `BLOOD_*` knobs and verify via `blood --json daemon status` that `requests` advanced for the observed daemon PID, with PID continuity keyed by `(workspace, sorted env)` (evidence that a request reached the daemon; the server increments `requests` before execution and the client can still fall back in-process on a non-`Ran` reply). The `all_caches` ablation stops running warm daemons before wiping disk caches, and daemon teardown temporarily retries with recorded pre-wipe `--db` store paths when a wiped store causes `daemon stop` to report `daemon is not running` (tracked in #5824 ahead of #3969 removing `--db`). Cache-layer wipes and workspace-edit directory creation, reads, writes, and deletions use descriptor-relative no-follow traversal anchored at each private slot, and workspace file contents are written verbatim without placeholder expansion. Saved `replay.sh` launchers are POSIX `sh` wrappers around `diff-fuzz --incremental --replay` (override `BLOOD`, `DIFF_FUZZ`, or `STD_STORE` in the environment; set `STD_STORE=""` to omit `--std-store`) so replay uses the exact same execution, write-mode, C-driver, routing, and daemon-cleanup path as the live runner. `--replay` validates workspace/file names, environment keys, and compiler arguments against the supported fixture allowlist, and compiles and executes the saved Blood (and optional C driver) sources, so only replay trusted reproducer directories. `--incremental` requires a Linux or macOS host and exits `2` on Windows and Wasm (its replacement environment and descriptor-relative `renameat` workspace writes are POSIX-only). Within `--incremental`, C-driver cases require `clang`/`cc`/`gcc` on `PATH` and `x64` cases require Linux x86_64; other hosts report `SKIPPED`.

## Layout

- `src/rng.blood` — deterministic SplitMix64 PRNG helpers backed by `std.rand.Rng`.
- `src/gen.blood` — scope-tracked, guaranteed-well-typed Blood generator and edit mutator.
- `src/runner.blood` — backend mode configuration, subprocess execution, and JSON verdict normalization.
- `src/shrink.blood` — iterative `ddmin` engine, top-level/statement slicer, and reproducer writer.
- `src/main.blood` — CLI, batch orchestration, bisection, edit-mode verification, and reporting.
- `src/world.blood`: incremental world model, isolated child environments, workspace edits, and snapshot materialization.
- `src/edits.blood`: curated incremental-soundness corpus and seeded multi-step edit-chain generator.
- `src/oracle.blood`: incremental step execution, output normalization, warm-vs-oracle comparison, shrinking, bisection, and parallel runner.
- `src/ablate.blood`: `<cache>/v1/ws`-aware cache-layer ablation, effective-environment routing checks, and `repro.json`/`replay.sh` save/load.
- `src/selftest.blood`: `--self-test` checks invoked by `src/main.blood`.
- `src/diff_fuzz_tests.blood`: unit tests (`blood test`).