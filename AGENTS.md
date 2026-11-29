# AGENTS.md

Notes for anyone — human or agent — working in this repository.

# Do not use shell grep and find, they are slow, use rg and fd for shell. Renai does not follow this rule and does not care since it gets executed in luau functions anyway

## Max 500-600 line cap, prefer 400.
Depends on complexity but split up every .rs file if they are above a line cap. Use scripts/gate.sh (if it is not there then create it) for checking line cap and cargo check as the final gate, do not use it excessively.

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
state for the rest of the process. In this project that state is a reporting
channel: a panicking reader thread turned the harness's own output buffer and
stall clock into permanently unavailable values, and the failure surfaced as "the
run recorded nothing" instead of "a thread panicked". Chasing that costs more than
the bug did.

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
