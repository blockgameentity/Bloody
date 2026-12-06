# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its report on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Xbox Series build v1.0.2.1. The latest runs use revision `9591fce` plus the working-tree fixes described below.

**Current status: the default asynchronous world path draws a non-black scene
with no Xid or validation errors.** The first-run flow, legal screens, Settings,
key art, saved-profile load and world-load path all run. This is not yet stable,
playable gameplay: the latest run later exits on a guest null-pointer write.
That crash is separate from the picture gate and remains the next progression
blocker.

Latest bounded world-load run (`VICTORY_ONLINE=fake`, default asynchronous
pipelines, `--for 90 --stall 20`, `target/loop/renai-async-final`):

| Metric | Measured |
|---|---|
| Frames presented | **4,026** in 59.3 s |
| How it ends | Guest `0xc0000005` write to `0x0` at `game_scarlett_master.exe+0x23cf683`; no Xid |
| Picture | **1,630 sampled colours**, **5,444,437 non-bg pixels (65.64%)**; `--assert-picture not-blank` passes |
| Final frame | **0 draws with `pipe:0x0`**; unsupported mesh passes remain |
| Memory | **21,880 MiB peak RSS**, **14,784 MiB VRAM** (this process) |
| Shaders | 39 pipelines built, 0 translation refusals, 0 readback timeouts |

Async compilation now retains each pending bind's state and resolves it on the
submission thread; the title's recording threads do not wait for drivers. Pass
keys retain the bind-time topology, worker panics complete pending waiters, and
SPIR-V versions/interfaces follow the capabilities and stage in use. All 230
`victory-gpu` tests and 104 `victory-spirv-emit` tests pass. CPU-side work also
adds direct DirectStorage decode, VRAM budget gating, descriptor-heap builder
coverage, compute UAV stores, barycentric translation, and pipeline-binary
creation support.

The earlier black-composite slot-mask bug also remains fixed: Set 1 has 65,536
entries, so its index is masked with `SAMPLED_COUNT - 1`, not `& 255`
(`2bc90ef`).

Boot (fresh data dir, `--for 20`, the README command below with `VICTORY_HOST_IMAGE_COPY` off, `target/loop/readme`): 871 HLE imports bound across 8 DLLs + exe, **4,528 frames in 20 s**, 0 VUIDs, 0 Xid, 0 NVRM kernel lines, 8.0 GB RSS, 7.8 GB VRAM. The frame was **blank (#00000000)**: with host image copy off, mapped textures (glyph cache, UI) are never refreshed (1,988 x "mapped texture's written rows did not reach its image ... no host image copy"), so host copy stays the default. The last boot with it on drew LEGAL NOTICES complete (7.94M non-bg px, [legal screen](docs/status/legal-screen.png)).

```sh
scripts/shell ./target/debug/victory-soak \
    --for 20 --stall 8 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/readme \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

### The status picture

![The game-load frame: the title's own picture, captured at 3840x2160 and shown at 960x540 to stay inside the asset policy's 640 KiB limit](docs/status/game-load.png)

*The last frame of `target/loop/renai-async-final` (saved-profile game load, default asynchronous pipelines, 59.3 s): **3840x2160, 1,630 sampled colours, 5,444,437 non-bg pixels (65.64%)**. The picture gate passes with no Xid or VUIDs; the subsequent guest crash is still open.*

### What moved since the last Status
1. **The title renders its 3D world with default asynchronous pipelines**: a non-black 3840x2160 scene passes the picture gate with no Xid or VUIDs. A later guest null write blocks stable progression.
2. **The BAR1 wall is gone**: uploads use a mapped staging ring into plain VRAM, and P4 suballocates images in 256 MiB blocks. No `can't alloc VA space` or host-image-copy path is needed.
3. **Gates G4, G5 and G6 pass** (RTX 4090), alongside G1 and G2. G3 remains refused because it faulted the card.
4. **P0, P4, P5(a) and P5(b) are implemented**: counters/fault tooling, image blocks, lazy image creation and staging uploads are on by default. P5(b)'s GPU detile half is not implemented; staging uploads are the implemented upload fallback.
5. **CPU-side world-load blockers are fixed**: the fake token/security result, realloc ownership, WinHTTP callback payload lifetime, DirectStorage fence signalling and texture-description reuse all have focused test coverage.
6. **GPU safety**: `victory-soak gpu-check` and the in-run kernel watch remain mandatory; no card-level lines occurred in the latest runs.

### The tooling this session added

Switches the next GPU session gets, each with the CPU-side measurement or test
that proved it.

- **Shader names** (PLAN §24 R2): `victory shader-names [rpf] [hash...]` builds a
  hash -> name table beside the shader cache, and a run installs it on a thread
  of its own, so a frame dump or a refusal prints `5983e7a1cb6cacb2(PS_IntegrateEnvBRDF)`
  instead of bare digits. `cargo xtask shaders` prints its refusals a second time,
  by effect.
- **A clock worth diffing** (PLAN §24 R1): `VICTORY_PAD` takes `f120:A` beside
  `2.8:A`, and four HLE time readers that measured the host's clock (both wait
  families, `Sleep`, `user32`'s message time) now read the same virtual instant --
  without them a locked frame step was a half-measure.
- **An oracle** (PLAN §24 R5): `victory-isa-ref`, written from the ISA manual and
  never from the emitter. Writing it found three bugs in ops we translate.
- **Dumps and probes** (PLAN §24 R3, R4): the per-pass file plan, the format
  classes a NaN count means something for, and the report table are done and
  tested; the device readback is a named, unwired seam.
- **Our own overhead** (PLAN §16 P10): `VICTORY_ARENA_MAX` caps the glibc arenas
  that held 1.5 GiB, and every `std::sync::Mutex` behind an `into_inner` recovery
  is now `parking_lot`.
- **The shader gate, 21,513 -> 373 refusals of 26,503.** Two of them were not
  missing instructions: `victory-spirv`'s operand spill kept only the tail past
  eight operands (so `OpSwitch` lost its selector), and a barycentric operand was
  matched by the value in its register instead of the register. What is left is
  dominated by one `Gs` program whose user-data dwords name no binding
  (`docs/findings.md`).
- **Five measured CPU wins**: the SPIR-V module walk 55.3 -> 21.4 ns/module, soak
  admission 0.89 -> 0.01 ms per 200, a virtual reservation 2.59 us -> 119 ns, the
  soak's line reader 75.0 -> 65.4 ms per 200k lines, and the builder's per-instruction
  operand `Vec` 68.1 -> 66.3 us/module.
- **CPU-only groundwork, no card touched** (a fan-out of eight agents after the
  GPU guard's strikes were spent; every number below is a test count, not a
  frame): the reference interpreter gained the `v_pk_*` packed faces and the f16
  rules (`58` tests), lane width became the wave's rather than 32's with
  `docs/decisions/0009-wave64-lane-width.md` listing every site that assumed it
  (`74` ISA + `98` emit tests), `victory-vulkan` gained a 256 MiB block image
  allocator behind a seam, and the D3D12 depth-bias translation plus the
  comparison-sampler tables now exist as tested functions. Guest threads also
  start in the console's FP state (MXCSR `0x9FC0`) with `VICTORY_FP_STATE=1`
  reporting each distinct value.

The GPU half of the plan is unchanged: G4-G6 first, one at a time, behind
`victory-soak gpu-check`.


### Next: stable world rendering and the remaining memory phases

1. **Fix the next world-progression crash**: diagnose the guest null-pointer write at `game_scarlett_master.exe+0x23cf683` and preserve the non-black asynchronous picture without hiding a real host stall.
2. **Finish P1's descriptor-heap translator**; its device plumbing and bindings already exist behind `VICTORY_DESC_HEAP`.
3. **Implement P5's actual GPU detile** and P5(c) residency feedback. Lazy creation and the staging-upload fallback are done, but textures are still detiled on the CPU.
4. **Continue P2/P3 and P6–P12**: VRAM homing, budgets, GPU DirectStorage, correctness write-back and the remaining precompile/conformance work.

The measured target is playable progression with the title's picture, no guest crash or GPU fault, bounded memory, and no forced synchronous-compilation workaround. Historical measurements below remain useful for explaining the design, but are not claims about the latest build.

## Architecture & workspace layout

Internal crates stay platform-independent; host-specific code lives in `victory-linux` or `victory-windows`, and the graphics stack is Vulkan everywhere.

| Crate | Responsibility |
|---|---|
| `victory-core` | Shared types, error handling, tracing, and low-level utilities |
| `victory-pe` | PE/COFF image parsing, sections, `.pdata`, imports, and exports |
| `victory-loader` | Maps title PE images, TLS, SEH, threads, and resolves `dll!symbol` lookups |
| `victory-hle` | Console API layer: D3D12, XDK (`xgameruntime`), Win32, DirectStorage, XUser, Bink2, audio, input |
| `victory-gpu` | D3D12 objects (devices, queues, command lists, descriptors, targets, pipelines) mapped onto Vulkan |
| `victory-vulkan` | Vulkan 1.4 backend: instance, device, queues, dynamic rendering, push descriptors, memory, readback |
| `victory-shader`, `victory-spirv`, `victory-spirv-emit`, `victory-shaders` | Console shader decoding, RDNA/DXBC/DXIL-to-SPIR-V translation, caching, and pre-compilation |
| `victory-formats`, `victory-pipeline` | Console pixel format tables (`dxgiformat.h`), pipeline state stream parsing, and pipeline books |
| `victory-game` | Title-specific metadata, paths, and bring-up hooks |
| `victory-remap` | Controller-to-keyboard texture remapper (written, not yet tested end-to-end) |
| `victory-window`, `victory-input` | Cross-platform windowing (`winit`) and input (`gilrs` gamepads, `device_query` keyboard/mouse) |
| `victory-linux`, `victory-windows` | Host-specific OS glue (Linux is the active target; Windows host code is carried from the fork) |
| `victory-harness` | `victory-soak`, the bounded soak runner, frame inspector, and regression gate |
| `apps/victory` | Main CLI binary (`run`, `inspect`, `config`, `census`) |
| `xtask` | Workspace tasks (`cargo xtask shaders --strict`, `tune`, `keys`) |

---

## The instrument: `victory-soak`

Bring-up is a search, and `victory-soak` is what makes every step reproducible and measurable. Every execution of the title goes through `victory-soak` — never bare `victory run`. It bounds wall-clock time, RSS, and VRAM, captures stdout/stderr and the last 4,096 HLE calls (`calls-*.txt`), auto-disassembles crash/stall sites, decodes screenshots, and writes structured `report.txt` and `report.json` files.

```sh
scripts/shell ./target/debug/victory-soak \
    --for 20 --stall 8 --vram 1024 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/boot \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

### Key flags

| Flag | Purpose |
|---|---|
| `--for S`, `--stall S` | Wall-clock limit and silence threshold before declaring a stall |
| `--frozen-after S` | A GPU timeline stuck on one value for `S` seconds (default 8, `0` off) is a stall too: `stalled: GPU timeline frozen` |
| `--stacks-at S[,S...]` | Every thread's stack at chosen times of a run that is not stalled, and which title threads did not move between them |
| `--max-rss MiB`, `--vram MiB` | Hard memory ceilings so a runaway boot is killed cleanly |
| `--screenshot N\|first-drawn\|last\|all` | Capture presented frames as PNGs and decode pixel stats automatically |
| `--frame-dump` | Record per-frame render passes, draws, dispatches, `[PRESENTED]` tag, and dump presented `.spv` shaders to `<out>/frame-shaders/` |
| `--bisect-blank` | Run a 4-stage automated blank-screen ladder (`baseline` → `CLEAR_TEST` → `FRAGMENT_TEST` → `VERTEX_TEST`) to pinpoint which stage failed |
| `--assert-picture drawn\|not-blank` | Gate: fail non-zero if the captured frame is blank or flat |
| `--fail-on-vuid`, `--min-frames N` | Gates: fail on any real Vulkan validation error or fewer than `N` presented frames |
| `--diff <report.json>` | Print exact before/after deltas for verdict, device loss, colours, and frame counts |
| `--speed N` | Scale the title's monotonic clock (`QPC`, `GetTickCount64`, `Sleep`) by `N` without altering host timeouts or GPU execution |
| `--skip-movie all\|1`, `--no-skip-movie` | Skip Bink movies cleanly by advancing to their last frame while keeping the title's Bink2 DLL loaded (`all` is default) |
| `--break RVA[:n]`, `--hle-ret X=hex`, `--patch RVA:old:new` | Zero-rebuild live `int3` register/memory probes, HLE return overrides, and code patches |
| `--repeat N --parallel N --baseline DIR` | Run `N` boots in parallel and diff fault-site rates against a previous batch |
| `--stop-on TEXT` | Exit `0` (`PASSED`) the moment a target milestone line appears (matched with the log's colour codes stripped); boot to the prompt is `--stop-on "hash=5983e7a1cb6cacb2"` |
| `--disasm` / `--no-disasm` | Auto-disassemble top fault or stalled guest frames using `.pdata` + IAT + `.rdata` annotations |

### What a report gives you

- **`rss` & `vram`**: host memory at start/end/peak, and the run's own card memory (per process, sampled from `nvidia-smi` once a second) at end and peak.
- **`overrides`**: lists every active `VICTORY_*` probe, `VK_*` layer, and non-default harness flag — or `none (plain run)` — so a validation or probe run is never misread as a baseline.
- **`picture` & `picture stats`**: sampled colour breakdown plus a full-image RGBA scan (`R/G/B/A` min/max, exact non-background pixel count and percentage, and tight bounding box) so even a tiny 0.2% UI element is never missed.
- **`frame dump`**: grouped pass/draw/dispatch table for the presented frame with parameter offsets, shader hashes, topologies, and dumped `.spv` binaries for only the pipelines that touched the presented target.
- **Deduplicated `last output` & `message classes`**: collapses repeating log lines with `(xN)` and aggregates WARN/ERROR shapes with counts and time spans.
- **Bounded teardown**: every wait — including reaping a dead child — is bounded, so a soak never hangs.

---

## Building, inspecting, and testing

Run every build, test, and soak inside the dev shell, because the Vulkan loader and NVIDIA ICD live on its path. Outside it, `victory` falls back to a headless recorder with no Vulkan device. `scripts/shell <command>` is that shell's environment evaluated once and cached (`target/devshell`, keyed by the Nix files): 0.05 s per command where `nix develop --impure --command` takes 1.8 s. Either works.

```sh
# Build the title runner and soak harness
scripts/shell cargo build -p victory -p victory-harness

# Static reverse-engineering (runs with or without the dev shell)
./target/debug/victory inspect /path/to/game_scarlett_master.exe --disasm 0x2215c35:0x80
./target/debug/victory inspect /path/to/game_scarlett_master.exe --xrefs CreateCommittedResource
./target/debug/victory inspect /path/to/game_scarlett_master.exe --find-string "Scaleform"

# Run unit & integration tests (isolated per-process via nextest)
scripts/shell cargo nextest run -p victory-spirv-emit
scripts/shell cargo nextest run -p victory-harness
scripts/shell cargo nextest run

# Shader translation gate and workspace lint/line-cap gate
scripts/shell cargo xtask shaders --strict
bash scripts/gate.sh

# Where a boot's CPU goes, per 250 ms (perf inside victory-soak)
scripts/perf-boot 5.5 /path/to/game_scarlett_master.exe
```

> **Windows host code:** The Windows code inherited from the fork (`victory-windows`, F1 overlay, NVIDIA Streamline hooks) remains in the tree, but launcher subcommands (`play`, `get-*`, `upscaler-check`, `replay`) and PowerShell scripts have been removed. Linux is the active development target; `victory-windows` is not currently maintained for builds.

---

## Reporting a problem

Attach the artifacts from `<out>/` produced by `victory-soak`:

1. `<out>/report.txt` and `<out>/report.json`
2. `<out>/calls-*.txt` (the last 4,096 HLE calls with arguments and return values)
3. `<out>/current.png` and `<out>/frame-dump.txt` if the issue is visual

Include your CPU, RAM, GPU, and driver version (`lscpu`, `free -g`, `nvidia-smi`).

---

## Contributing

`AGENTS.md` is the working contract for both humans and agents:

1. **Measure every change.** Keep a change when a number in `report.json` moves — frames presented, colours/non-bg pixels, fault site eliminated, VUIDs reduced, RSS lowered.
2. **Commit per measurable step**, with the measured before/after in the commit message.
3. **Every tenth local commit, update Status and push**, with a fresh soak report and an accurately captioned status screenshot.
4. **Always run inside the dev shell** (`scripts/shell` or `nix develop --impure`), execute titles through `victory-soak`, and run tests through `cargo nextest run`.
5. **Respect file size caps** (prefer under 400 lines, max 500–600 lines for `.rs` files; 400 lines max for `.luau`), use `parking_lot` instead of `std::sync::Mutex`, and use `victory inspect` instead of external disassemblers.

---

## Credits and licence

Bloody descends from [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) and carries [readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound) as its Windows base; both are **GPL-3.0-or-later**, as is this repository. No game assets, title binaries, or NVIDIA SDK binaries are included in or will ever be committed to this repository; the one kind of game-derived file allowed is a status screenshot under `docs/status/` ([asset policy](docs/asset-policy.md)).
