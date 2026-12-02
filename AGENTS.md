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

Two of the shapes exist because a frame number is not something the caller
knows:

- `--screenshot first-drawn` writes the first frame that carried a draw — every
  earlier frame is a clear, and the interesting one is the first that is not.
- `--screenshot last` writes once a second like `all`, so `current.png` holds
  the last frame the run presented even when a stall timer kills the run before
  its own teardown (which is what happens to every failing soak here).

Reach for it whenever the question is visual: a shader that compiles, binds and
draws nothing, the purple/pink of a texture uploaded in the wrong format or a
sampler with nothing bound, a vertex buffer decoded at the wrong stride or
offset, a frame that is one flat clear colour because nothing after the clear
was recorded. Say what the image showed in the commit that fixes it.

**You do not have to look at the file to know whether it is blank.** The harness
decodes the PNG it asked for, runs a 64x64 colour sample *and* a full-image
RGBA scan (`picture stats`), and reports both:

```
picture       3840x2160 drawn: 5 colours (#2c2020ff 100%, #000000ff 0%, #f9f9f9ff 0%) of 4096 sampled pixels
picture stats R[0..249] G[0..249] B[0..249] A[88..255] · 20243 non-bg pixels (0.24%) bbox (2461,2044)..(3761,2104)
capture       --screenshot last: 11 written, 0 refused; a capture waits for the device to be idle, ...
```

`report.json` carries both (`"picture"` and `"picture_stats"`), so even a tiny
0.2% UI element in one corner is reported as exact non-background pixel count
and bounding box rather than missed by coarse sampling. The `capture` line says
what the capture cost the run.

### `--frame-dump`, `--bisect-blank`, `overrides`, and deduplicated `last output`

Four harness features exist specifically so an agent does not waste turns
guessing which pass drew to the presented target or which probe was active:

- **`--frame-dump`** (`VICTORY_FRAME_DUMP`): records every render pass, draw,
  and compute dispatch of the presented frame (~1/s), writes `<out>/frame-dump.txt`,
  prints a grouped table with the `[PRESENTED]` tag in `report.txt`, and dumps
  `.spv` binaries for only the pipelines that touched the presented target into
  `<out>/frame-shaders/` (ready for `spirv-dis`).
- **`--bisect-blank`**: runs a 4-stage automated blank-screen ladder in one
  invocation (`baseline` → `VICTORY_CLEAR_TEST=1,0,0,1` →
  `VICTORY_FRAGMENT_TEST=1,0,0,1` → `VICTORY_VERTEX_TEST=colour`) and reports
  the exact stage where rendering broke. Reach for this first whenever a frame
  goes flat/blank.
- **`overrides` banner**: printed at the top of `report.txt` and recorded in
  `report.json` (`"overrides"`). Lists every active `VICTORY_*` probe, `VK_*`
  layer, and non-default harness flag — or `none (plain run)` — so a probe or
  validation run is never mistaken for a plain baseline.
- **Deduplicated `last output`**: collapses repeated log shapes with `(xN)` so
  a single chatty warning cannot bury the real error in the tail.

### `--assert-picture`, `--fail-on-vuid`, `--min-frames`: gates a run can fail

A measurement a run cannot fail is a measurement nobody acts on. Three flags
turn the bring-up goal into a verdict, and any of them failing exits non-zero:

```sh
victory-soak --screenshot all --assert-picture not-blank --fail-on-vuid \
    --min-frames 5 -- for 20 -- ./target/debug/victory run <title.exe> --execute
```

```
gate          --assert-picture not-blank: FAILED (1 colours)
gate          --fail-on-vuid: PASSED (0 validation error line(s))
gate          --min-frames 5: INCONCLUSIVE (2 presented)
```

- `--assert-picture drawn|not-blank` — the picture is more than one colour. Use
  it as the check on any change that claims to fix the picture; a blank frame
  is now a red run rather than a line to read.
- `--fail-on-vuid` — no `Validation Error` in the run's output. Only real layer
  errors count: every run carries a driver warning that *mentions* VUIDs (the
  `VK_EXT_buffer_device_address` note), and counting that made a clean run fail.
- `--min-frames N` — the run presented at least N frames. A run that presented
  fewer is `INCONCLUSIVE`, not a stall lookalike.

### `--diff <report.json>`: what moved

```sh
victory-soak --diff target/loop/before/report.json --for 20 -- ... 
```

```
diff          verdict                stalled: no output -> stalled: no output (same)
diff          device lost            0 -> 0 (same)
diff          picture colours        1 -> 9
diff          1 of 5 numbers moved
```

This is the before/after a commit message needs, and it is read from the two
report files rather than assembled by hand — so the claim can be re-run against
the same pair.

### `device lost`, `BLIND`, and `message classes`

A lost device used to be invisible: the title keeps presenting failed
submissions, the soak ends on `--for`, and the verdict said `ran past --for`.
Now:

```
device lost   1063x: every later submission failed
verdict       BLIND (the device was lost 1063x)
```

`BLIND` outranks the harness's own stop reason, because a device that is gone is
a dead run whatever the clock says. And `report.txt` ends with the run's WARN and
ERROR lines collapsed to their shapes:

```
message classes (most repeated first):
       12x WARN victory_gpu::pipeline: no shader container in a console pipeline description; ...
           2026-12-02T04:00:00.1Z .. 2026-12-02T04:00:12.9Z
```

A 4000-line report is a dozen distinct facts, and this is the scan that finds
them before you read the tail.

### The Vulkan counterpart of `calls-*.txt`

`VICTORY_TRACE_CALLS` records the title's HLE imports. When a *submission*
fails, `victory-gpu` records the other side — the commands that were in flight,
with the handles the draws read through:

```
the commands in flight when the card went away commands=26
tail=["list 0: end_rendering begin_target(0x7ff26c0bdb00/.../R32G32B32A32_SFLOAT
  depth 0x7ff26c0c24a0/.../D32_SFLOAT_S8_UINT) bind_pipeline(0x7ff26cf28120 ...)
  bind_descriptor_sets bind_vertex_buffers(0: 0x7ff26c0c4d10@0xb7df10) draw(3x1) ..."]
```

That is the answer to "which command did the card fault in" for a fault the
validation layers do not name.

### When nothing names the fault: bisect with a switch, not a hypothesis

A GPU fault that no layer message names (`BLIND`, `device lost`, no VUID) is
not diagnosed by reading more code — it is bisected by turning one part of the
submission off and seeing whether the loss survives. Two switches exist for
that, and both are zero-rebuild:

```sh
# The barriers in the list: skipped, the dependency is still recorded
VICTORY_BARRIER_TEST=skip victory-soak --for 25 --stall 15 ...
# The uploads of title bytes into card memory
VICTORY_HEAP_SYNC=0 victory-soak --for 25 --stall 15 ...
# One draw's worth of the pipeline: a full-screen scissor, a pixel a draw
VICTORY_SCISSOR_TEST=full victory-soak ...
```

Measured on this tree, so the next agent starts where this one stopped:

| experiment | result |
|---|---|
| `--screenshot last --frame-dump --fail-on-vuid` (current `HEAD`) | **532 frames in 20 s, 0 VUIDs, 0 lost devices**; 4K loading UI rendered (`#2c2020ff` bg + bottom-right prompt, Xbox `(Y)` icon, white spinner, `20,243` non-bg pixels in `bbox (2461,2044)..(3761,2104)`) |
| `VICTORY_DEPTH_TEST=off` (on current UI rendering) | unchanged (`20,243` non-bg pixels): depth rejection is not why most bottom-right glyphs fill black |
| `VICTORY_VERTEX_TEST=slice` + `VICTORY_SLICE_STAMP=1` | block bound, slot 0 non-zero; the painting draw reads a slice published hundreds of writes back |
| `queue.rs::refresh_offsets` (replacing recorded dynamic offsets with current slice) | frame stops drawing (`#00000000`), so recorded offsets are not stale — reverted |
| `VICTORY_SKIP_PIPELINES=5983e7a1cb6cacb2` | validation-layer frame-170 stall moves to frame 380, so *that* pixel shader's draws bound it |
| `VICTORY_BARRIER_TEST=skip`, `VICTORY_HEAP_SYNC=0` | historical: ruled out barriers and heap syncs during earlier readback/blank bring-up |
| `VICTORY_VERTEX_TEST=triangle`, `VICTORY_FRAGMENT_TEST=1,0,0,1` | historical: proved coverage & fragment writes worked before `d2fd01f`..`c6864c4` fixed smooth varyings, per-PSO input layouts, MUBUF `idxen` stride, BGRA8 vertex colour/alpha blend, and `R16_UINT` index buffers |

Two things learned the hard way, both measured here:

- **A validation-layer run is a different run.** It can stall where the same
  build without it presents every frame the clock allows. Check the `overrides`
  banner at the top of `report.txt` (`VK_INSTANCE_LAYERS=...` vs `none (plain
  run)`) and the log line (`a validation layer is enabled` / `no validation
  layer`) before comparing two runs.
- **`env VAR=... nix develop ...` works; a `job`-started run does not inherit it.**
  A run started that way silently had no layer and presented 1733 frames.

### `VICTORY_CLEAR_TEST=r,g,b,a` (and `--bisect-blank`): is the picture empty or unread?

Whenever a regression turns the picture flat or blank again, reach for
`victory-soak --bisect-blank` first — it runs the 4-stage ladder automatically
(`baseline` → `VICTORY_CLEAR_TEST=1,0,0,1` → `VICTORY_FRAGMENT_TEST=1,0,0,1` →
`VICTORY_VERTEX_TEST=colour`) and names which stage stopped producing pixels.

The `VICTORY_CLEAR_TEST=1,0,0,1` stage specifically separates "nothing reaches
the target" from "the target is read wrong": `#ff0000ff` in `current.png`
proves the pass opened, the attachments transitioned, the copy ran, and
readback read the right image. If it stays `#000000ff`, readback is reading
the wrong attachment. And remember: **the capture is part of what is being
measured** — do not compare a `--screenshot` run to a no-capture run and call
the difference a fix.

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

- **Where a boot's CPU goes: `scripts/perf-boot <secs> <title.exe>`.** `perf`
  records the title *inside* `victory-soak` (stopped by SIGINT so its data is
  written before the soak's group kill), then prints samples per 250 ms by
  title code / our zlib (DirectStorage vs title threads) / blake3 / other, and
  busy guest threads. `victory-soak --cpu` profiles the harness, not the
  title. No call graphs at `perf_event_paranoid=2`; attribute by symbol and
  thread, and time a suspect path in code. Boot to the prompt is measured as
  first log line → `first bind ... hash=5983e7a1cb6cacb2` (with
  `--stop-on "hash=5983e7a1cb6cacb2"`), from log timestamps: `ran` is
  quantized to the soak's 250 ms poll.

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
  - `VICTORY_BARRIER_TEST=skip`, `VICTORY_HEAP_SYNC=0`, `VICTORY_SCISSOR_TEST=full`,
    `VICTORY_SKIP_MOVIE`, `VICTORY_SPEED=N`: the switches that bisect a fault no
    layer message names. See [when nothing names the fault](#when-nothing-names-the-fault-bisect-with-a-switch-not-a-hypothesis)
    for which of them have already been ruled out on this tree.
  - `perf-loop.context` writes the handover brief and `perf-loop.checkpoint`
    records the fault, what was ruled out and the next hypothesis — use both
    when you stop, so the next session does not repeat a disproof.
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
scripts/shell ./target/debug/victory-soak --for 20 --stall 5 \
    --vram 1024 -- ./target/debug/victory run /path/to/title.exe --execute
```

`scripts/shell <command>` **is** the dev shell: it sources the environment
`nix print-dev-env --impure` printed (cached in `target/devshell`, keyed by the
hash of the Nix files and `flake.lock`, pinned by a GC root) and `exec`s the
command. Same variables as `nix develop --impure --command` -- the
`LD_LIBRARY_PATH` is identical -- without evaluating the flake on every call:
**1.8 s → 0.05 s** per command, which is a quarter of a 5.5 s boot. Use it for
soaks, tests and builds; `nix develop --impure --command ...` stays correct
and is what to fall back to if the cache is ever in doubt
(`SHELL_REFRESH=1 scripts/shell true` rebuilds it).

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

## A soak fault: read the freeze before the fault.

When a soak reports a guest crash (`0xc0000005`, a faulting address in
`game_scarlett_master.exe`), look for a **frozen GPU timeline first**, before
disassembling guest code. On this tree a fault is often a *symptom*: a
submission's timeline value never arrives, the title's own stale-work watchdog
aborts on it, and the abort looks like a memory bug.

```sh
# One grep. If it hits, the fault is downstream of it.
rg "still waiting for a timeline value" target/loop/<out>/run-*.log
```

A timeline stuck on one value now ends the run itself: `--frozen-after
SECONDS` (default 8, 0 = off) turns it into `stalled: GPU timeline frozen`
with a `GPU TIMELINE FROZEN (N ms on one submission)` stall kind and the
threads' stacks, instead of letting the "still waiting" lines (every 2 s)
keep the stall timer from firing until `--for`. Check `journalctl -k` for
`NVRM: Xid` at the same time: 109 (CTX SWITCH TIMEOUT) is a channel that
never finished, 13/31 an MMU fault.

`victory-soak --repeat N` now prints this correlation itself (`timeline waits
Nx, worst T ms - the queue stopped completing work before this fault`), and
`repeat.txt` carries it. A fault with **no** timeline waits is a genuine
crash; a fault with them is a queue freeze and the fix belongs in
`victory-gpu/src/record.rs` / `record/shared.rs`, not in guest code.

Also: under `--parallel N` the batch now takes one budget place per run in
flight, so `--vram`/`--ram` actually bound what N concurrent GPU contexts can
promise. If the promises cannot all fit on the card, the batch says so before
the first run. A freeze under parallel load is worth checking against that
warning first.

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
