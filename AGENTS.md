# AGENTS.md

Notes for anyone — human or agent — working in this repository.

# Do not use shell grep and find, they are slow, use rg and fd for shell. Renai does not follow this rule and does not care since it gets executed in luau functions anyway

## Max 500-600 line cap, prefer 400.
Depends on complexity but split up every .rs file if they are above a line cap. Use `scripts/gate.sh` (if it is not there then create it) for checking line cap and `cargo check` as the final gate, do not use it excessively.

## NEVER run `victory` directly. Every invocation goes through `victory-soak`.

**This means `victory run`, and nothing excuses it.** Not one quick probe "to
see if it still faults", not five in a row to "check whether it is flaky", not
wrapped in `timeout`, not backgrounded, not through `env VAR=...`. If the
title runs, it runs under `victory-soak`; the harness costs one line of argv
and gives back a verdict instead of an exit code.

Static subcommands (`inspect`, `config`, `census`) do not execute the title —
they open a file and print what is in it — so they are allowed. They are also
the only ones.

The rule is not about politeness to a tool. `./target/debug/victory run <title>
--execute` tells you an exit code and nothing else, and a title that hangs
there hangs *you*: no stall timer, no RSS ceiling, no VRAM guard, and no
report. Run it five times by hand and you have five exit codes; run it five
times through the harness and you have five verdicts, five fault sites and the
call trace that led to each one. Every hour this project lost to a bring-up was
an hour spent reading one exit code that a soak report would have explained in
its first three lines.

```sh
# THE ONLY FORM. Even a one-shot probe:
./target/debug/victory-soak --for 20 --stall 5 --out target/loop/probe \
    --vram 1024 -- ./target/debug/victory run <title.exe> --execute

# Not this, ever:
./target/debug/victory run <title.exe> --execute
timeout 20 ./target/debug/victory run <title.exe> --execute
```

The one exception is a run that *must* be interactive — a window, input, or a
live frame time worth measuring — and it is a decision to state out loud in the
same message that runs it, not a shortcut taken quietly.

`victory-soak` runs the same command, bounds it, captures both stdout and
stderr, and answers with a verdict, the fault site, stall thread stacks, the
runtime calls that led there, and what they mean:

```sh
nix develop --impure --command cargo build -p victory -p victory-harness

./target/debug/victory-soak --for 20 --stall 5 --out target/loop/boot \
    --vram 1024 -- ./target/debug/victory run /path/to/title.exe --execute
```

- **Batch iteration:** `--repeat 8 --parallel 8 --baseline <prev-out>` runs
  eight boots in parallel, tallies each fault site, diffs `gone`/`new`/`still
  there` rates against the previous batch, and writes `repeat.json` + `faults.txt`.
- **Fast-path verification:** `--stop-on <substring>` exits `0` (`PASSED`) the
  moment the target milestone line appears; `--fail-fast` aborts `--repeat` on
  the first crash or stall.
- **Live memory watch:** `--watch +0xRVA` (or absolute `0xADDR`, comma-separated
  for multiple) samples mappings and distinct 64-bit values while the child runs.
- **Stall diagnosis:** On stall, `victory-soak` captures thread stacks via
  parent-side `ptrace` + `SIGUSR2` (`.pdata`/image-resolved in `victory-loader`)
  before killing the process group.
- **Call trace (`VICTORY_TRACE_CALLS`):** **On by default** (set
  `VICTORY_TRACE_CALLS=0` when benchmarking untraced paths). Keeps a lock-free
  ring of the last 4,096 HLE calls with **return values** (`dll!symbol -> 0x<ret>`),
  written per run to `<out>/calls-*.txt` (`VICTORY_TRACE_FILE`). `victory-soak`
  summarizes common and differential call tails automatically. Its sibling
  `VICTORY_HLE_TRACE` is slow and changes timing — use only for targeted questions.
- **CPU profiling:** `--no-cpu` is the default (`--cpu` opts in to `hotpath`).

The only exception to running through `victory-soak` is a run that *must* be
interactive — a window, input, or a live frame time worth measuring.

## Bring-up & Perf Toolkit

- **Annotated x86-64 disassembly & xrefs:**
  - `victory inspect <title.exe> --disasm <rva[:len]>` decodes the `.pdata`
    function with `-->` on the fault RVA, resolving RIP-relative IAT calls
    (`; IAT dll!symbol`) and `.rdata` ASCII/UTF-16LE strings.
  - `victory inspect <title.exe> --find-string <text>` locates ASCII/UTF-16LE
    strings and their RVAs.
  - `victory inspect <title.exe> --xrefs <symbol|rva>` finds `.pdata` functions
    referencing an IAT import or RVA.
- **Zero-rebuild hypothesis testing:**
  - `VICTORY_HLE_RET=<Symbol>=<hex>[,<Dll!Symbol>=<hex>...]` overrides any
    import's return value without recompiling.
  - `VICTORY_TITLE_PATCH=<rva>:<old>:<new>` patches guest code bytes at load.
- **`perf-loop` plugin tools:** `boot` (supports `repeat_count`, `parallel`,
  `watch`, `patch`, `hle_ret`, `stop_on`, `fail_fast`, `rebuild`, auto-baseline
  diff, auto-disasm, stale-binary check), `probe_ret` (parallel HLE return-value
  sweep), `milestone`, `checkpoint`, `measure`, `ab`, `add_candidate`.

## Never run `cargo test`. Use the shell, and use nextest.

Every test run goes through the Nix dev shell, because several crates need system
libraries that only the shell provides (`libX11` for `device_query`, `libudev` for
`gilrs`, the Vulkan loader, `spirv-tools`). And every test run uses `nextest`,
which isolates each test in its own process: a test that panics on a machine with
no display, no driver or no gamepad then fails *that test* instead of taking the
run down with it.

```sh
nix develop --impure --command cargo nextest run -p <crate>
nix develop --impure --command cargo nextest run          # the whole workspace
```

Not this:

```sh
cargo test                       # wrong: outside the shell, and no isolation
nix develop --command cargo test # wrong: inside the shell, but no isolation
```

Same rule for the other verbs: `nix develop --impure --command cargo build`,
`… cargo clippy`, `… cargo bench`. The `--impure` is needed because the shell
reads the working tree rather than a Git revision.

`cargo xtask …` is an alias for `cargo run -p xtask --` and works the same way:

```sh
nix develop --impure --command cargo xtask shaders --strict
```

## Use `parking_lot`, never `std::sync::Mutex`.

A poisoned mutex is not a safety feature here, it is an outage. `std::sync::Mutex`
marks itself poisoned when a thread panics while holding it, and from then on every
`lock()` returns `Err`, so one panic in one worker silently disables that shared
state for the rest of the process.

`parking_lot::Mutex` never poisons, its guards are smaller, and it is already a
workspace dependency:

```rust
use parking_lot::{Mutex, RwLock};

let tail = Arc::new(Mutex::new(Vec::new()));
tail.lock().push(line);   // no unwrap, no into_inner, no poison dance
```

Not this:

```rust
use std::sync::Mutex;

tail.lock().unwrap().push(line);                        // poisons everything after
found.lock().unwrap_or_else(|e| e.into_inner());        // the workaround, not the fix
```

Reaching for `unwrap_or_else(|e| e.into_inner())` is the tell: that is the
workaround for poisoning, and the correct answer is the other lock type. The one
place `std::sync` still belongs is a condition variable, or an API (a trait bound,
a third-party type) that requires `std::sync::Mutex` by name; say so in a comment
when that happens.

## What those commands mean here

- `cargo nextest run -p victory-vulkan` and `-p victory-gpu` need a Vulkan driver;
  they skip cleanly when there is none.
- `cargo xtask shaders --strict` is the shader gate: it exits non-zero on a single
  refused container. CI runs it, so a local run that fails it will fail there too.
- `cargo xtask tune` prints the `-C target-cpu` this machine may use. A tuned
  build is opt-in and never the default.
- `cargo xtask keys dump | scan | verify` is the remapper's toolkit.

## Platforms

The internals stay platform-independent. Anything that only makes sense on one
host belongs in that host's crate — `victory-windows` or `victory-linux` — and
the portable crates must build and test on any machine. The graphics stack is
Vulkan on every host: `victory-shaders` translates to SPIR-V once, and
`victory-vulkan` draws it, on Windows and Linux alike.
