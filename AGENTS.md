# AGENTS.md

Notes for anyone — human or agent — working in this repository.

# Do not use shell grep and find, they are slow, use rg and fd for shell. Renai does not follow this rule and does not care since it gets executed in luau functions anyway

## Do not use `objdump` (or any other outside disassembler). Use `victory inspect`.

`victory inspect <image> --disasm <rva[:len]>` already decodes with iced-x86 and
annotates what a bare disassembler cannot: `-->` targets, `.pdata` function
bounds, IAT symbols and `.rdata` string previews. `--xrefs` and `--find-string`
answer the questions `objdump` cross-referencing was being retyped for. Spawning
`objdump` re-derives the RVA-to-file-offset arithmetic by hand, which is how
several hours of this project's bring-up were spent on addresses nobody meant.
If the disassembly is missing something the question needs, extend
`apps/victory/src/disasm.rs` -- do not reach for a second decoder.

## Max 500-600 line cap, prefer 400.
Depends on complexity but split up every .rs file if they are above a line cap. Use `scripts/gate.sh` (if it is not there then create it) for checking line cap and `cargo check` as the final gate, do not use it excessively.

A `.luau` file is capped lower: **400 lines, no exceptions.** Split it into a module that `require`s the one below it rather than growing the file. The `perf-loop` plugin is the reference shape -- `keys`, `config`, `core`, `harness`, `limits`, `brief`, `tools/*`, `docs`, all under 400 with `init.luau` merging the tools.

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

- **Auto-diagnostics on crash & stall (default on):** `victory-soak` defaults
  `VICTORY_SEH_TRACE=1`, captures full GPRs (`rAX..r15`) + fault-safe memory
  and stack string previews, auto-disassembles the top 3 main-image fault frames
  (or top 2 stalled guest frames; opt out with `--no-disasm`), prints the last
  20 run-length-compressed HLE calls (with captured path/string args), filters
  startup noise on stdout, and writes structured `probes`, `disasm`,
  `calls_tail`, and `stall_kind` fields to `report.json`. Read `victory-soak`'s
  output first before running separate `inspect --disasm` calls.
- **Zero-rebuild CLI flags (prefer over env-var prefixes):**
  - `--break <rva[:count[:[reg+off]]][,...]>` (`VICTORY_BREAK_RVA`): arms live
    `int3` probes that log `rCX/rDX/r8/r9/rAX/rSI/rDI/r12..r15`, ASCII/UTF-16LE
    previews, and optional `[reg+off]` memory reads, then single-steps and
    re-arms up to `count` hits (default 5). **Use `--break` to inspect live
    arguments/structs in a 0.2s soak run instead of statically reversing callers.**
  - `--hle-ret <Symbol=hex[,...]>` (`VICTORY_HLE_RET`): overrides any import's
    return value without recompiling.
  - `--patch <rva:old:new[,...]>` (`VICTORY_TITLE_PATCH`): patches guest code
    bytes at load.
  - `--build`: rebuilds `victory` before running. Without `--build`,
    `victory-soak` automatically warns if the binary is older than any `.rs`
    file in `crates/` or `apps/`.
- **Batch iteration:** `--repeat 8 --parallel 8 --baseline <prev-out>` runs
  eight boots in parallel, tallies each fault site, diffs `gone`/`new`/`still
  there` rates against the previous batch, and writes `repeat.json` + `faults.txt`.
- **Fast-path verification:** `--stop-on <substring>` exits `0` (`PASSED`) the
  moment the target milestone line appears; `--fail-fast` aborts `--repeat` on
  the first crash or stall.
- **Live memory watch:** `--watch +0xRVA` (or absolute `0xADDR`, comma-separated
  for multiple) samples mappings and distinct 64-bit values while the child runs.
- **Stall diagnosis:** On stall, `victory-soak` samples a 150 ms CPU/disk delta
  to classify `DEADLOCK (0% CPU)` vs `SPIN-LOOP` vs `BUSY`, flushes `calls-*.txt`
  and dumps `.pdata`/image-resolved thread stacks on `SIGUSR2`, symbolizes
  `victory+0x...` host frames via `addr2line`, deduplicates identical worker
  stacks, and summarizes `/proc` wait channels on stdout before killing the
  process group.
- **Call trace (`VICTORY_TRACE_CALLS`):** **On by default** (set
  `VICTORY_TRACE_CALLS=0` when benchmarking untraced paths). Keeps a lock-free
  ring of the last 4,096 HLE calls with **return values and fault-safe
  path/string argument previews** (`dll!symbol("G:\appdata0.rpf") -> 0x<ret>`,
  including both sides of `strcmp`/`_strnicmp`), flushed on crash, exit, and
  `SIGUSR2` stalls to `<out>/calls-*.txt` (`VICTORY_TRACE_FILE`). Repeating
  1–4 call poll cycles (e.g. `QPC; Sleep`) are run-length compressed in the
  report tail. Its sibling `VICTORY_HLE_TRACE` is slow and changes timing — use
  only for targeted questions.
- **CPU profiling:** `--no-cpu` is the default (`--cpu` opts in to `hotpath`).

The only exception to running through `victory-soak` is a run that *must* be
interactive — a window, input, or a live frame time worth measuring.

## `--screenshot <N>`: a report counts frames; it cannot show you one.

A soak report counts presented frames, names the call that failed and tallies
what led there, and none of that separates a wrong picture from a missing one: a
frame cleared to the wrong colour presents, and so does geometry built from a
vertex buffer read at the wrong stride. Both are green numbers over a black
screen, and the report is honest about neither.

So `victory-soak --screenshot <N>` writes frame N as a PNG, `--screenshot all`
writes every frame the soak lists instead of just the one, and
`--screenshot-dir <dir>` says where they land — otherwise they sit next to the
`report.json` of the same `--out`. Ask for the frames you care about, then look
at them; the file is the feedback.

Reach for it whenever the question is visual: a shader that compiles, binds and
draws nothing, the purple/pink of a texture uploaded in the wrong format or a
sampler with nothing bound, a vertex buffer decoded at the wrong stride or
offset, a frame that is one flat clear colour because nothing after the clear
was recorded. Say what the image showed in the commit that fixes it.

### The screenshot is the *current* status, not a pretty frame

A screenshot of frame 8 of a healthy run shows a black screen and tells you
nothing. What a Status section needs is the frame that shows **what is blocking
now** — the defect itself, from the run that reproduces it:

- the frame where the picture goes wrong, not where it is merely empty: a
  crashed run's last presented frame, a frame that spikes (a stall's, an
  out-of-memory run's, the frame a `--repeat` batch shows the fault on);
- the run has to be the one that *failed*, so take it from that run's `--out`
  directory (`--screenshot <N>` on the failing seeds, or `--screenshot all`
  under `--repeat`/`--trials` and keep the one that faulted);
- name what the defect looks like in the caption — "solid magenta", "half the
  screen black", "one triangle in the corner" — because the next reader is
  comparing their fix against that sentence, not against an abstract claim.

A screenshot nobody captioned is a screenshot nobody can act on.

## Bring-up & Perf Toolkit

- **Annotated x86-64 disassembly & xrefs:**
  - `victory inspect <title.exe> --disasm <rva1[:len],rva2[:0xlen],...>` decodes
    one or more comma-separated `.pdata` functions in a single invocation (both
    decimal and `0x` hex lengths supported), with `-->` on each target RVA,
    resolving RIP-relative IAT calls (`; IAT dll!symbol`) and `.rdata`
    ASCII/UTF-16LE strings. Batch multiple RVAs into one `--disasm` call.
  - `victory inspect <title.exe> --find-string <text>` locates ASCII/UTF-16LE
    strings and their RVAs.
  - `victory inspect <title.exe> --xrefs <symbol|rva>` finds `.pdata` functions
    referencing an IAT import or RVA.
- **Zero-rebuild hypothesis testing:**
  - Prefer `victory-soak --break`, `--hle-ret`, and `--patch` flags (or their
    underlying env vars `VICTORY_BREAK_RVA`, `VICTORY_HLE_RET`,
    `VICTORY_TITLE_PATCH`).
- **`perf-loop` plugin tools:** `boot` (supports `repeat_count`, `parallel`,
  `watch`, `patch`, `hle_ret`, `stop_on`, `fail_fast`, `rebuild`, auto-baseline
  diff, auto-disasm, stale-binary check), `probe_ret` (parallel HLE return-value
  sweep), `milestone`, `checkpoint`, `measure`, `ab`, `add_candidate`.

## Run everything inside `nix develop --impure`, or there is no Vulkan device.

The dev shell is not only a set of build inputs: it is where the Vulkan loader
and the NVIDIA ICD are found. Outside it, `victory` boots the title with **no
Vulkan device at all** — `crates/victory-gpu/src/record.rs` logs "no Vulkan
device on this machine: the console's command stream is recorded and not
submitted" — and every later symptom is an artefact of a machine that cannot
submit. Pipeline creation, fence waits and presents all behave differently when
the queue is a recorder, so a fault found outside the shell says nothing about
the one inside it.

So every command that *runs* something — a soak, a boot, a test, a bench, a
build — is prefixed. Only static subcommands (`victory inspect`, `victory
config`, `victory census`) read a file and are fine either way.

```sh
nix develop --impure --command ./target/debug/victory-soak --for 20 --stall 5 \
    --vram 1024 -- ./target/debug/victory run /path/to/title.exe --execute
```

Not this:

```sh
./target/debug/victory run /path/to/title.exe --execute   # wrong: no ICD, no device
```

## `VICTORY_SKIP_MOVIE`: skip the movie, not Bink.

A headless box has nothing to show a movie on, and a movie being decoded costs a
decoder thread and a frame buffer a soak does not need — it is also where a run
that would otherwise report a fault instead sits in `BinkWait`. So `victory-soak`
asks for movies to be skipped by default:

```sh
--skip-movie all      # every movie (the harness default)
--skip-movie 1        # only the ones that play once: logos, intros
--no-skip-movie       # the title's own behaviour
```

The child sees it as `VICTORY_SKIP_MOVIE`; `VICTORY_SKIP_BINK` is the older
spelling and still read. `1` and `all` are the only values.

What is skipped is the **movie**, not Bink2: the title's own DLL stays loaded,
every export is bound, every open happens, and a skipped movie is put on its
last frame before its first is shown so the title's own end-of-movie check ends
it at once (`crates/victory-hle/src/modules/bink.rs`). Nothing about the title's
decoder is bypassed, which is what keeps this from being a second, separate
source of crashes.

## Commit once a change is measurably better. Not at the end of the session.

A soak report is the evidence, and it is worth nothing once it is lost under the
next edit. The moment a fix moves a number the report already prints — the frame
the boot reaches, the fault site gone, the stall reason changed, the RSS peak
down — commit it. Small commits with a measured sentence are how this project is
able to say *when* something started working, and a "big tidy-up" commit at the
end cannot: by then the diff is five unrelated fixes and nobody knows which one
paid.

So the loop is: change one thing, prove it with a soak, **commit**, then look for
the next thing. `perf-loop.record` refuses a claim that is not measured, and a
commit is the same rule applied to the tree.

```sh
git commit -m "vulkan: enable timelineSemaphore, the lost device's first VUID

VUID-VkSemaphoreTypeCreateInfo-timelineSemaphore-03252 is gone from a
VK_LAYER_KHRONOS_validation run (8 VUIDs -> 7)."
```

Not this:

```sh
git commit -m "fix stuff"   # six changes, one number, nobody can read it back
```

## `--speed N`: run the title's clock faster, not the CPU.

A soak's unit is a title state, and a title reaches its interesting states on
its own clock: a streamer's budget, an animation's next frame, a timeout's
expiry, a network retry. `victory-soak --speed N` (child: `VICTORY_SPEED=N`)
multiplies that clock, so `--speed 8` reaches minute-twenty of gameplay in
minute-two-and-a-half of wall time without making the host faster at anything.

```sh
victory-soak --speed 8 --for 120 -- ./target/debug/victory run title.exe --execute
```

What it scales, all in `crates/victory-hle/src/linux/w32_base.rs`:
`QueryPerformanceCounter`/`Frequency` and `GetTickCount64` (one monotonic
clock), and `Sleep`. What it does not scale is anything the host does — a
`WaitForSingleObject` with a timeout still expires in real time, and GPU work
still takes as long as the GPU takes. That is deliberate: those are the parts a
title cannot tell you about more cheaply than by waiting for them.

`1` is real time and the default; `0`, a negative number, or anything over
`1000` is refused rather than silently treated as 1.

## Every tenth local commit: rewrite README's Status, then push.

`README.md` is the project's status page, and it is only worth anything if it
describes the tree that is pushed, not the tree from ten commits ago. So:

```sh
git rev-list --count @{u}..HEAD    # how many local commits are unpushed
```

When that count reaches **10** — or before any push that is not an emergency —
do this, in order:

1. **Run the boot** and take the numbers from the report, not from memory —
   including the machine itself (`lscpu`, `free -g`, `nvidia-smi`), because a
   Status line that names the wrong CPU or the wrong amount of RAM is a lie a
   reader cannot check:
   `victory-soak --for 20 --stall 8 --out target/loop/readme -- ./target/debug/victory run <title> --execute`.
2. **Rewrite `README.md`'s [Status](#status) section** — frames presented, what
   is drawn, where the run stops, what crashes. Everything else in the file can
   stay; the Status table is the part that changes, and it has to be true.
3. **Screenshot the current status**, into the [Status](#status) section
   beside the numbers: the frame that shows what is blocking — see
   [the screenshot is the current status](#the-screenshot-is-the-current-status-not-a-pretty-frame).
   Run the soak that reproduces the problem, ask for that frame, and put the
   PNG in the repository with a caption saying what it shows. A push whose
   Status has no image is a Status that has not been looked at.
4. **Commit the README with that measurement** in the message.
5. **Push.**

Do not push with a stale Status, and do not rewrite the whole file when the
status is what changed: a README whose diff is one table row plus one sentence
is a README a reader can trust.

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
