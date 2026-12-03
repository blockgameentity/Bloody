# AGENTS.md

Notes for anyone — human or agent — working in this repository.

## Ground rules

- **Search with `rg` and `fd`**, never shell `grep`/`find` (slow). Renai is
  exempt: it runs inside luau functions anyway.
- **Disassemble with `victory inspect`**, never `objdump` or another decoder.
  It already annotates `-->` targets, `.pdata` bounds, IAT symbols and `.rdata`
  strings; hand-derived RVA-to-file-offset arithmetic cost this project hours.
  If something is missing, extend `apps/victory/src/disasm.rs`.
- **Line caps:** `.rs` max 500–600 (prefer 400) — split above that. `.luau`
  max **400, no exceptions** — split into modules that `require` each other
  (`perf-loop` plugin is the reference: `keys`, `config`, `core`, `harness`,
  `limits`, `brief`, `tools/*`, `docs`, merged by `init.luau`). Check with
  `scripts/gate.sh` (create it if missing) plus `cargo check` as the final gate;
  don't run it excessively.
- **`parking_lot`, never `std::sync::Mutex`.** A poisoned std mutex disables
  shared state for the rest of the process after one panic. Writing
  `unwrap_or_else(|e| e.into_inner())` is the tell you picked the wrong lock.
  `std::sync` only for a condvar or an API that requires it by name — say so in
  a comment.
- **Platforms:** internals stay platform-independent; host-specific code lives
  in `victory-windows` / `victory-linux`, and portable crates must build and
  test anywhere. Graphics is Vulkan everywhere: `victory-shaders` → SPIR-V,
  `victory-vulkan` draws it.

## Run everything inside the dev shell, or there is no Vulkan device

Outside the Nix shell there is no Vulkan loader/NVIDIA ICD: `victory` boots
with **no device** (`record.rs` logs "no Vulkan device on this machine ...
recorded and not submitted"), and every symptom after that is an artefact.
Every command that *runs* something — soak, test, bench, build — is prefixed.
Only static `victory inspect|config|census|descriptions` are fine without it.

- `scripts/shell <cmd>` — cached `nix print-dev-env --impure` (in
  `target/devshell`, keyed on Nix files + `flake.lock`), same env as
  `nix develop --impure --command`, 1.8 s → 0.05 s per call. Prefer it.
  `SHELL_REFRESH=1 scripts/shell true` rebuilds the cache; fall back to
  `nix develop --impure --command ...` if in doubt.
- **Tests: never `cargo test`.** Always `cargo nextest run [-p <crate>]` inside
  the shell — crates need shell-only libs (`libX11`, `libudev`, Vulkan loader,
  `spirv-tools`), and nextest isolates a panicking test. Same for `build`,
  `clippy`, `bench`, and `cargo xtask …` (alias for `cargo run -p xtask --`).
- `-p victory-vulkan` / `-p victory-gpu` tests skip cleanly without a driver.
- `cargo xtask shaders --strict` is the shader gate: fails on any refused
  container *and* on finding none. It finds containers like `victory
  precompile` (`victory_shaders::sources`: SGD5 records unpacked, others by
  magic; every shader here is packed in `shaders.rpf`). `victory precompile`
  translates each container as a run would and lists failures by reason.
- `cargo xtask tune` prints the allowed `-C target-cpu` (opt-in, never default).
  `cargo xtask keys dump|scan|verify` is the remapper's toolkit.

## NEVER run `victory` directly — always through `victory-soak`

No exceptions for `victory run`: not a quick probe, not "checking if it's
flaky", not under `timeout`, backgrounded or `env VAR=...`. A bare run gives an
exit code and can hang *you* (no stall timer, RSS/VRAM guard or report); the
soak gives a verdict, fault site, stacks and call trace. Only static
subcommands (`inspect`, `config`, `census`, `descriptions`) may run bare.

The sole exception is a run that *must* be interactive (window, input, live
frame time) — state that decision out loud in the message that runs it.

```sh
scripts/shell cargo build -p victory -p victory-harness
scripts/shell ./target/debug/victory-soak --for 20 --stall 5 --out target/loop/probe \
    --vram 1024 -- ./target/debug/victory run <title.exe> --execute
```

**Read the soak output before running separate `inspect --disasm` calls.** By
default it sets `VICTORY_SEH_TRACE=1`, captures GPRs + fault-safe memory/stack
string previews, disassembles the top 3 fault frames (2 stalled guest frames;
`--no-disasm` to opt out), prints the last 20 RLE-compressed HLE calls, and
writes `probes`, `disasm`, `calls_tail`, `stall_kind` to `report.json`.

### Soak flags

| flag | what it does |
|---|---|
| `--break <rva[:count[:[reg+off]]],...>` | live `int3` probes logging regs, string previews and `[reg+off]` reads, up to `count` hits (default 5). **Use instead of statically reversing callers.** Every hit, with time and tid, lands in `<out>/run-*.log.probes` (stderr keeps only a tail). (`VICTORY_BREAK_RVA`) |
| `--hle-ret <Sym=hex,...>` | override an import's return value (`VICTORY_HLE_RET`) |
| `--patch <rva:old:new,...>` | patch guest code at load (`VICTORY_TITLE_PATCH`) |
| `--build` | rebuild first; otherwise it warns when the binary is older than any `.rs` |
| `--repeat N --parallel N --baseline <prev-out>` | batch boots, tally fault sites, diff gone/new/still-there; writes `repeat.json`, `faults.txt`. With `--screenshot`, each run captures into `<out>/shot-<n>/` and the batch prints `N different frames` grouped by non-bg px -- **how to measure a picture that comes and goes** |
| `--stop-on <substr>` / `--fail-fast` | exit `PASSED` on a milestone line / abort `--repeat` on first crash or stall |
| `--watch +0xRVA,0xADDR` | sample mappings and distinct 64-bit values live |
| `--speed N` | scale the title's clock (`VICTORY_SPEED`, 1..=1000, default 1): QPC/QPF, `GetTickCount64`, `Sleep` (`w32_base.rs`). Host waits and GPU work stay real-time |
| `--skip-movie all\|1` / `--no-skip-movie` | default `all`; `1` = play-once movies only. Skips the *movie*, not Bink2 — DLL loaded, exports bound, movie set to its last frame (`modules/bink.rs`). (`VICTORY_SKIP_MOVIE`; old name `VICTORY_SKIP_BINK`) |
| `VICTORY_PAD=<t:BUTTON,...>` (env) | scripted pad on Linux. **On by default** (`DEFAULT_PAD`, `modules/gameinput.rs`: A every 1.2 s from 2.8 s): a plain run walks past the prompt to the legal screen. `VICTORY_PAD=off` keeps a run on the prompt -- what the "Already measured" baselines below were taken with. |
| `--frozen-after S` | default 8 (0 = off): a GPU timeline stuck on one value ends the run as `GPU TIMELINE FROZEN` |
| `--cpu` | profile the *harness* with `hotpath` (off by default) |
| `--diff <report.json>` | before/after of verdict, device lost, picture colours, etc. — use it for commit messages. With captures on both sides it also prints `diff picture  N px moved ... bbox` (RGB as shown, alpha ignored) and writes `picture-diff.png` (moves in magenta) |
| `--bisect-hidden default\|VAR=v;VAR=v` | the ladder for content that is drawn but missing: baseline, a second baseline (the run's own noise), one run per switch (default `DEPTH_TEST=off`, `SCISSOR_TEST=full`, `BARRIER_TEST=skip`, `HEAP_SYNC=0`), `--parallel` at a time; each diffed against the baseline; verdict in `bisect-hidden.txt`. `INCONCLUSIVE` = two plain runs already differ: measure the flake with `--repeat` first |

- **Stalls** are classified `DEADLOCK (0% CPU)` / `SPIN-LOOP` / `BUSY` from a
  150 ms CPU/disk sample; thread stacks (`.pdata`-resolved, host frames via
  `addr2line`, deduplicated) and `/proc` wait channels are dumped on `SIGUSR2`.
- **Call trace** (`VICTORY_TRACE_CALLS`, on by default; `=0` when
  benchmarking): ring of the last 4096 HLE calls with return values and
  string args, flushed to `<out>/calls-*.txt` on crash/exit/stall.
  `VICTORY_HLE_TRACE` is slow and changes timing — targeted use only.
- **GPU side:** on a failed submission `victory-gpu` logs "the commands in
  flight when the card went away" with handles — that names the faulting
  command when no validation layer does.
- `report.txt` starts with an **`overrides`** banner (every `VICTORY_*` probe,
  `VK_*` layer, non-default flag, or `none (plain run)`), collapses `last output`
  by shape (numbers dropped, last 40 distinct, `(xN)`; the whole log is
  `run-*.log`), quotes a `kernel Xid` only from the run's own time window
  (`none during the run` otherwise), and ends with **`message classes`** — WARN/ERROR lines collapsed
  to shapes. Scan that before reading the tail.
- **`BLIND`** verdict = the device was lost; it outranks the stop reason.
- `--parallel N` reserves `--vram`/`--ram` budget per run in flight and warns
  up front if they can't fit — check that warning before chasing a parallel-only
  freeze.

### Pictures: a report counts frames, it can't show one

A wrong-colour clear and a wrong-stride vertex buffer both present frames.
Whenever the question is visual, capture:

- `--screenshot <N>|all|first-drawn|last` (`last` keeps `current.png` updated
  ~1/s so a stall-killed run still has its final frame); `--screenshot-dir`.
- The harness reports `picture` (64x64 colour sample) and `picture stats`
  (full scan: non-bg pixel count + bbox) in `report.txt`/`report.json` — you
  don't need to open the PNG to know if it's blank.
  Those numbers can stay the same while text appears (non-bg 7,928,230
  before and after the glyph fix): compare pictures with `--diff`, not stats.
- **Look at `shown.png`, not `current.png`**: the capture keeps the title's
  alpha (the legal screen's background is `#00000000`, a transparent sheet in
  a viewer); `shown.png` beside it is the frame as a display shows it, half size.
- `--frame-dump` (`VICTORY_FRAME_DUMP`): every pass/draw/dispatch of the
  presented frame to `<out>/frame-dump.txt`, `[PRESENTED]` table in
  `report.txt`, `.spv` of the pipelines that touched it in `<out>/frame-shaders/`.
- `--bisect-blank`: **first thing to reach for on a flat/blank frame.** Ladder
  `baseline` → `VICTORY_CLEAR_TEST=1,0,0,1` → `VICTORY_FRAGMENT_TEST=1,0,0,1` →
  `VICTORY_VERTEX_TEST=colour`, names the stage that broke. Red from the clear
  test proves pass, transitions, copy and readback; black means readback reads
  the wrong attachment.
- **Gates** (non-zero exit on failure): `--assert-picture drawn|not-blank`
  (use on any change claiming to fix the picture), `--fail-on-vuid` (real
  `Validation Error` lines only), `--min-frames N` (fewer → `INCONCLUSIVE`).
- The capture is part of the measurement: don't compare a `--screenshot` run
  with a no-capture run and call the difference a fix.
- Say what the image showed in the commit that fixes it.

## Diagnosing faults

**Read the freeze before the fault.** A guest crash (`0xc0000005` in
`game_scarlett_master.exe`) is often the title's watchdog aborting on a GPU
timeline value that never arrived. Check first:

```sh
rg "still waiting for a timeline value" target/loop/<out>/run-*.log
journalctl -k | rg "NVRM: Xid"   # 109 = ctx switch timeout, 13/31 = MMU fault
```

`--repeat` prints this correlation (`timeline waits Nx, worst T ms`). No
timeline waits → genuine crash. With them → queue freeze; the fix is in
`victory-gpu/src/record.rs` / `record/shared.rs`, not guest code.

**When no layer names a GPU fault** (`BLIND`, device lost, no VUID), bisect
with a zero-rebuild switch rather than reading code: `VICTORY_BARRIER_TEST=skip`,
`VICTORY_HEAP_SYNC=0`, `VICTORY_SCISSOR_TEST=full`, `VICTORY_DEPTH_TEST=off`,
`VICTORY_SKIP_PIPELINES=<hash>`.

Already measured on this tree — don't repeat these:

| experiment | result |
|---|---|
| `--screenshot last --frame-dump --fail-on-vuid` (HEAD) | 532 frames/20 s, 0 VUIDs, 0 lost devices; 4K loading UI (`#2c2020ff` bg, bottom-right prompt, `(Y)` icon, spinner; 20,243 non-bg px, bbox (2461,2044)..(3761,2104)) |
| `VICTORY_DEPTH_TEST=off` | unchanged — depth rejection isn't why bottom-right glyphs fill black |
| legal screen, `VICTORY_DEPTH_TEST=off` (before `3c55039`) | COPYRIGHT body appears -> Scaleform stencil mask; fixed by the title's depth/stencil state (`victory_vulkan::depth_stencil`) |
| legal screen, mapped glyph cache (before `3f4b83d`) | menu glyphs missing; fixed by in-place row refresh (`target::refresh_mapped`, `VICTORY_GLYPH_REFRESH=0` turns it off) |
| `--repeat 6 --parallel 3 --screenshot last` (`b0c0a99`) | COPYRIGHT body draws in 5 of 6 runs (7,930,433 vs 7,928,230 non-bg px): a flake, fixed by per-list draw state (`89bbd8c`): 6 of 6 runs pixel-identical, body drawn, 0 black frames (`target/loop/verify-state`) |
| `--bisect-hidden default` (`e8b48b7`) | INCONCLUSIVE: baseline was a body-less run, the second baseline moved the same 66,083 px |
| legal screen background (before `d100681`) | black, alpha 0..0.11: D3D12 *stream* pipelines (overlay `c68fe7ddd58938cd`) drew opaque, their blend/depth subobjects unread; now a magenta-to-plum gradient |
| `VICTORY_SKIP_PIPELINES` (before `e30131a`) | did not skip on Linux: topology/stride/queue re-binds restored the pipeline. Results with it from before that commit are void |
| copyright body letters: who draws what | visible letters = vector meshes, pixel `971d2a2e56a8536e` (`VICTORY_FRAGMENT_TEST_ONLY` paints them); missing letters = exactly the glyphs in the 2048x2048 A8 cache, drawn through rect lists in pass #3 |
| copyright body letters: ruled out | cache image stale (full re-upload every frame), depth/stencil (`DEPTH_TEST=off`), A8 sampled black (views forced to `(1,1,1,a)`), placed views aliasing the cache, SRV component mappings, rect-list right-angle corner chosen by geometry (2 of 3 runs went black; reverted) |
| copyright body letters: cause (`a6da596`) | a pass re-inserted the list's *final* bind; the cached-glyph draws (pixel `e075e00d08c6acfb`, stride 20) ran under the composite's pipeline and drew nothing. Fixed by a snapshot at each pass open. `VICTORY_SKIP_DRAW=774,870,dN` drops draws by index/vertex count |
| GPU timeline freeze / Xid 109 once the title loads (`target/loop/frz-*`, saved-profile data copy, default pad, `--for 60`): **RESOLVED, `s_cmpk_*` was untranslated as an SCC write (`703346fd`)** | Same submission every time (`begin_target=6,bind_pipeline=17,dispatch=22,...`, 12 draws of VS `e091a8f901b41891` with 256x256 LUT targets, frame ~10-13k, ~16 s after the key art). Each run's Xid pid is its own victory process (the soak quotes a Xid by time window; with 3 agents sharing the GPU check the pid, other runs' Xid 13/31 are theirs). **Not it:** `VICTORY_SKIP_PIPELINES` of the first compute (d91c/63cac, then 4e6c, f545: the submission just shows the next compute), all three computes, `BARRIER_TEST=skip`, `HEAP_SYNC=0`, `GPL=0` (all still freeze, 8 of 8 runs, 26-44 s). **Bisect:** skipping VS `e091...` = no freeze (run dies later in the DXR error); skipping pixels `e09dbe0f,e5053cb2,f8a31675` together = no freeze, each alone or `2e1c,0796,53d6` = freeze. Those pixel shaders are `PS_IntegrateEnvBRDF_*` (`VICTORY_SHADER_ONLY=<hash> victory shader-info --disasm shaders.rpf` names and disassembles one in 2 s): 1024-sample loop ending `s_add_i32 s2,s2,1; s_cmpk_eq_i32 s2,0x400; s_cbranch_scc0`. `VICTORY_SPIRV_DUMP` + `spirv-dis` (with `VICTORY_GPL=0`, GPL parts are not dumped): the SCC bool variable the branch reads had **no store at all**; the compare went into a throwaway int variable, because `scalar.rs` had `s_cmp_*` arms only (SOPK `s_cmpk_*` has a different prefix) so the loop never exited. Fix: `s_cmpk_*` arms (imm sign/zero extended) storing SCC. Measured: 8 of 8 freeze before; after, 4 of 4 `ran past --for` (60 s x2 saved profile, 120 s x2 saved profile and fresh+`VICTORY_PAD=legal`), 51k frames at 60 s / 100k at 120 s, no Xid, no timeline wait, no DXR >40-bit error seen (not reproduced in these runs). Lesson: a loop that never exits on the GPU is Xid 109; look for an SPIR-V variable that is read and never stored. |
| `VICTORY_VERTEX_TEST=slice` + `VICTORY_SLICE_STAMP=1` | block bound, slot 0 non-zero; painting draw reads a slice published hundreds of writes back |
| `queue.rs::refresh_offsets` (current slice for dynamic offsets) | frame stops drawing → recorded offsets aren't stale; reverted |
| `VICTORY_SKIP_PIPELINES=5983e7a1cb6cacb2` | validation-layer stall moves frame 170 → 380; that pixel shader's draws bound it |
| `VICTORY_BARRIER_TEST=skip`, `VICTORY_HEAP_SYNC=0` | historical: barriers and heap syncs ruled out |
| `VICTORY_VERTEX_TEST=triangle`, `VICTORY_FRAGMENT_TEST=1,0,0,1` | historical: coverage/fragment writes worked before `d2fd01f`..`c6864c4` |

- **A validation-layer run is a different run** — it can stall where a plain run
  doesn't. Check the `overrides` banner / "a validation layer is enabled" log
  line before comparing runs.
- `env VAR=... nix develop ...` passes env through; a `job`-started run does not
  (it silently ran without the layer).

## Toolkit

- `victory inspect <exe> --disasm <rva[:len],rva2[:0xlen],...>` — batch several
  functions in one call. `--find-string <text>` (ASCII/UTF-16LE → RVA).
  `--xrefs <symbol|rva>` (functions referencing an import or RVA).
- `victory descriptions <dump-dir> [--block 4005d8] [--words 184,188,192]` —
  reads a `VICTORY_DESCRIPTION_DUMP=<dir> VICTORY_DESCRIPTION_DUMP_MAX=5000`
  run (static, no shell): distinct pipeline state blocks, which word offsets
  vary and with what values, or how chosen offsets occur together. Where a
  register lives: `0x4005d8xx` block, 184/188/192 depth/stencil, 208 blend.
- `scripts/perf-boot <secs> <title.exe>` — `perf` on the title inside a soak;
  samples per 250 ms by title / zlib / hash / other, plus busy guest threads.
  No call graphs (`perf_event_paranoid=2`). Boot-to-prompt = first log line →
  `first bind ... hash=5983e7a1cb6cacb2` (use `--stop-on` with that hash), from
  log timestamps.
- `perf-loop` plugin: `boot` (repeat/parallel/watch/patch/hle_ret/stop_on/
  fail_fast/rebuild, auto-baseline diff), `probe_ret` (parallel HLE return
  sweep), `milestone`, `checkpoint`, `measure`, `ab`, `add_candidate`,
  `record` (refuses unmeasured claims). **When you stop**, run
  `perf-loop.context` (handover brief) and `perf-loop.checkpoint` (fault,
  what's ruled out, next hypothesis).

## Commits and README Status

**Commit as soon as a change measurably moves a number** the report prints
(frame reached, fault gone, stall reason, RSS) — not at session end. One
change, one soak, one commit, with the measurement in the message:

```sh
git commit -m "vulkan: enable timelineSemaphore, the lost device's first VUID

VUID-VkSemaphoreTypeCreateInfo-timelineSemaphore-03252 is gone from a
VK_LAYER_KHRONOS_validation run (8 VUIDs -> 7)."
```

**Every 10th unpushed commit** (`git rev-list --count @{u}..HEAD`), or before
any non-emergency push:

1. Run the boot (`victory-soak --for 20 --stall 8 --out target/loop/readme
   -- ./target/debug/victory run <title> --execute`) and take numbers from the
   report, plus the machine from `lscpu`, `free -g`, `nvidia-smi`.
2. Rewrite only `README.md`'s Status section: frames presented, what's drawn,
   where it stops, what crashes.
3. Add a screenshot of **what is blocking now** — from the run that fails
   (its `--out`; under `--repeat` keep the seed that faulted), the frame where
   the picture goes wrong, not a black frame 8. Caption the defect concretely
   ("solid magenta", "half the screen black").
4. Commit the README with the measurement in the message.
5. Push.
