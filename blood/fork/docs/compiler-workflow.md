# Working on the Blood compiler

How to change `compiler/`, `std/` or `pkg/`. [`AGENTS.md`](../AGENTS.md) has the rules and wins where
the two differ. [`SKILL.md`](../skills/blood/SKILL.md) teaches the language.

## Set up a checkout

Work in a Git worktree with its own store, and record its files once:

```sh
blood load --stage-only .
```

- `--stage-only` skips checking; `blood load .` checks the whole workspace.
- The store lives in [the cache](#the-cache) (`--db DIR` overrides it). Keep it warm between runs.
- Here, Blood uses the `std/` you're editing, not the compiler's bundled copy.
- Commands pick up edits automatically; `--read-only-store` disables that and refuses changed files.
- `blood --version` prints the active compiler.

## The loop

1. Edit, then run the smallest test that covers the change:

   ```sh
   blood test --list std.bytes.next_line            # the tests that reach a definition
   blood test -k 'name' path/to/file_tests.blood
   ```

2. Run `blood check PATH` and `blood lint PATH` on what you changed. `blood lint --fix --dry-run`
   previews fixes; `blood-dev ci ratchet-diff --base REF --ratchet lint` compares against the merge
   base of `REF`.
3. After driver, codegen, linker or runtime edits, build and try the compiler:

   ```sh
   blood build --dev blood.drive.main -o /tmp/blood-new
   ```

4. Stage only the files you changed.

| You changed | Run |
|---|---|
| The body of one definition | `check FILE`, then `test FILE` |
| A whole area, or you added a test file | `check FILE`, then `test compiler/AREA/*_tests.blood` |
| A type or ownership rule | `check` on the smallest example, then that area's tests |
| A program | `build ENTRY -o OUT`, then run it |

## Rules that catch people out

- **File names pick the batch.** `compiler/` infers `blood` and `tests` batches from file names
  (`is_test_file_path`); new files need no manifest entry.
- **New syntax waits for a release.** `std/` and `compiler/` must build with the older compiler pinned
  in `.github/release/seed.json`, so a feature you add today can't be used there until the next
  release is pinned.
- **Compile-time code** runs on the BIR VM (both `const` initializers and `@derive` expansion).
- **Numbers need context.** Give the compiler version and the machine with every measurement.
- **Something annoyed you?** File a GitHub issue labelled `pain` before you work around it.

## Debug a test

- `blood test --trace NAME` runs one test case in the interpreter and prints its last 256 events, plus the
  values of its locals if it traps, as a failed `assert` does. For a test that takes a seed, add `--seed 5`.
- A test that takes `(seed: u64)` runs with seeds 0 to 7. `--seed 5` runs one, `--seeds 0:64` runs a
  range, and `--fuzz 30s` searches for a failing input.
- A failing seeded test prints a `bt1_` token. Repeat it with `blood test --replay bt1_...` and the same
  `--engine`. When it fails again, fix the bug and keep the token in a regression test
  (`std.tape.decode_token` and `std.Tape.replaying_strict`). When it passes, the test depends on
  thread timing or on something outside it. Find that; don't add a retry or a sleep.
- `--failed` reruns the last failures, `--last` prints the last report, and `--slowest N` lists the
  slowest tests.

## Build options

| Flag | Use |
|---|---|
| `--dev`, `--release` | No optimization, for a quick try; or the default, a release build |
| `--opt` | Set the optimization level |
| `--lto`, `--pgo` | Tune a release build |
| `--asan`, `--tsan`, `--ubsan` | One sanitizer at a time. `--ubsan` covers only C and Objective-C sources; Blood checks its own arithmetic and bounds |
| `--symbols` | Keep symbols. ELF and Mach-O builds include source lines, arguments, locals and struct fields where available. ELF builds get a build ID. On a Mac, programs and dynamic libraries for Apple systems also get `OUT.dSYM` if `dsymutil` works |
| `--emit cdylib`, `--emit staticlib` | C library. `--emit-header PATH` writes its header; non-`blood` `--rt-prefix NAME` renames runtime hooks and hides `staticlib` internals |
| `--emit dylib` | An image to hot-reload. `--state-type TYPE` records the layout of the state it keeps |
| `--emit ir` | LLVM IR and a script that builds it with Clang alone |
| `--target TRIPLE` | Build for another platform ([supported targets](targets.md)) |

On Linux and macOS, a program that runs with ASan skips the runtime's cache of freed blocks, so a read of a
freed block is reported. You don't need `BLOOD_RT_NOCACHE=1`, and `BLOOD_RT_NOCACHE=0` doesn't turn the
cache back on. `blood test --tsan` sets the switch for you; set it yourself to run a `--tsan` build.

Static libraries build for Linux (GNU and musl) and for Apple arm64: macOS 15, iOS 17.4, Mac Catalyst 17.4,
tvOS 17.4, visionOS 1.1 and watchOS 26 (10.4 in the simulator), or newer.

## Look things up

- `blood map compiler/own --docs` lists what a directory holds. `blood map '*lower*'` finds a name.
- `blood show NAME` prints a definition, `--docs` its interface and docs, `--callers` who uses it, and
  `--expanded` the code its derives generate. Ask for several names in one call, because each call
  opens the store again.
- `blood lint --dead` lists definitions nothing reaches. `--entry NAME` sets what counts as a start.

[`compiler/README.md`](../compiler/README.md) maps each compiler stage to its directory, and
[`compiler/prove/README.md`](../compiler/prove/README.md) covers the prover.
[`style.md`](style.md) covers naming, folders and house style.

## Measure

`blood profile ENTRY` profiles a program; `blood bench` times public `bench_*` functions (see
[`perf.md`](guide/perf.md)). Add `--self-profile` to `check`, `test` or `build` to time the compiler.

To test a `std/` edit elsewhere, run `blood build --std-store DIR` (empty folder), then run that
same `blood` there with `BLOOD_STD_STORE=DIR`.

## The cache

Since v0.0.23, Blood's cache lives outside the checkout in `~/.cache/blood` (`$XDG_CACHE_HOME/blood`;
Windows `%LOCALAPPDATA%\blood\cache`). `BLOOD_CACHE_DIR` overrides it (absolute, no `..`, outside
the checkout).

- `v1/ws/<key>/f<format>/` holds one checkout's store (results and compiled code).
- Auto-pruning trims to 85% once over 10 GiB (`BLOOD_CACHE_MAX_GB`, whole number; `0`, `off` or
  `none` disables), oldest first. It covers default `objs/` (with `object_receipt`, `thinlto`),
  `k2-std/`, `v1/{bin-id,tmp}`, `toolchain/{k2-cc,derived}`, and unlocked `v1/ws/` stores (deleted
  worktrees, superseded `f<N>`, disposable caches, and whole stores when still over 85%). It skips
  `v1/pkgs/`, `v1/run/`, `toolchain/pgo/`, `objs/dev-*`, external overrides, and `--db` stores.

`blood cache prune [--max-gb N] [--dry-run]` also prunes `objs/dev-*` providers, `v1/run/`,
`toolchain/pgo/`, `v1/pkgs/` and `v1/pkgs/git/` (keeping `.git-*` receipts), `BLOOD_OBJ_CACHE` and
`BLOOD_PKG_CACHE` overrides, and rebuildable caches in the active store. `--max-gb 0` clears all
eligible entries; `--dry-run` only reports.

To clear a store now, delete its `<key>/` folder (or `v1/ws/`); `rm -rf .blood` no longer does it,
and old `.blood/store*` folders are unused. List stores on Linux/macOS:

```sh
grep -oH '"physical_path":"[^"]*"' ~/.cache/blood/v1/ws/*/origin
```

In CI, cache `BLOOD_CACHE_DIR` to restore `objs/` and `v1/pkgs/`; a fresh clone starts with an empty
store. For now, set `BLOOD_DB` outside the checkout (and restore it) to keep a store across clones.
