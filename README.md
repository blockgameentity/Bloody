# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its `report.json` on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Vulkan 1.4.357, Xbox Series build v1.0.2.1.

Command (`VICTORY_PAD` presses A at 8, 11 and 14 s, which is what walks the title past its title screen headlessly):

```sh
VICTORY_PAD=8:A,11:A,14:A nix develop --impure --command ./target/debug/victory-soak \
    --for 40 --stall 10 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/readme \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

| Metric | Measured |
|---|---|
| Images mapped, imports bound | 8 title DLLs + main exe, **1,186 HLE imports**, 0 missing |
| Console services up | `xgameruntime`, GameInput (+ scripted pad, `VICTORY_PAD`), XUser (offline local user), DirectStorage (`.rpf` streaming, **`PAGE_DESTINATION` reads into physical pages**), display (SDR), audio (XAPU/DSP) |
| Vulkan 1.4 in use | `hostImageCopy` (texture upload & readback), `maintenance5` (inline shader modules, `A8_UNORM` for DXGI 65), `maintenance6` (null index buffer), `pushDescriptor` (root parameters), `geometryShader` (rectangle lists). Enabled for later use: `dynamicRenderingLocalRead`, `indexTypeUint8`, `shaderSubgroupRotate`, `pipelineRobustness`, `vertexAttributeInstanceRateDivisor` |
| Frame graph (`--frame-dump`) | **3 render passes, 22 draws, 1 compute dispatch** per frame: offscreen 4K `R8G8B8A8_UNORM` + `D32_SFLOAT_S8_UINT` (`pass #0`: 1 full-screen draw; `pass #1`: 20 draws, 19 of them `draw_indexed` UI batches) composited onto the swapchain target (`pass #2 [PRESENTED]`: 1 full-screen draw) |
| How far the title gets | **Past the title screen** to the first-run **NAVIGATION EXPERIENCE** settings screen (`CONTINUE (A)`). Without `VICTORY_PAD` it waits on the loading UI as before (403 frames / 20 s, `46,440` non-bg pixels). With additional A presses after RIGHT, the title progresses further into the game (sparse white-on-black UI with 39 draws per frame). |
| Frames presented | **1,008 in 40 s** (`--min-frames 5: PASSED`), 9/9 screenshots written, 0 refused |
| Memory & stability | **4,144 MiB peak RSS**, 0 crashes, 0 GPU hangs (no `Xid` in the kernel log), runs until `--for` ends it |
| Validation | **0 VUIDs, 0 lost devices** (`--fail-on-vuid: PASSED`) |
| Picture | **NAVIGATION EXPERIENCE screen**: title, option carousel, page dots, help line and `CONTINUE (A)` prompt on `#20202cff` (`7,785,107` non-background pixels, 119 colours, `bbox (0,0)..(3839,2159)`) |

### The status picture

![NAVIGATION EXPERIENCE screen: heading and CONTINUE (A) render, about half the glyphs are white boxes, and the minimap preview is a white rectangle](docs/status/navigation-experience.png)

*The last frame of `target/loop/readme` (bottom 3763x1253 of the 4K frame, scaled): the title has left its title screen for the first-run navigation settings screen. The `NAVIGATION EXPERIENCE` heading, the page dots and `CONTINUE (A)` render cleanly. The screen is fully drawn: diagonal purple gradient, title text, menu list, bottom-right prompt.*

```text
overrides     VICTORY_PAD=8:A,11:A,14:A
ran           40.231s
rss           8 MiB at start, 4144 MiB at end, 4144 MiB peak
milestones    first draw yes · first capture frame 790 · first VUID never · 993 presented
picture       3840x2160 drawn: 20 colours (#20202cff 95%, #00000000 3%, #e6e6e6ff 1%) of 4096 sampled pixels
picture stats R[0..249] G[0..255] B[0..249] A[0..255] · 405463 non-bg pixels (4.89%) bbox (64,916)..(3762,2104)
capture       --screenshot last: 9 written, 0 refused
frame dump    frame=1012 shown=0x20003881000 passes=3 draws=22 dispatches=1
gate          --fail-on-vuid: PASSED (0 validation error line(s))
gate          --min-frames 5: PASSED (993 presented)
```

### What moved since the last Status

1. **Scripted gamepad (`4e1d971`)**: `VICTORY_PAD=<t>:<button>,...` presses pad buttons on a schedule, so a soak walks past screens that wait for input.
2. **GPU-only textures at unreadable addresses (`80b80a6`, `ba41e49`)**: the first A press crashed the run with `SIGSEGV` inside `libnvidia-glcore` because `hostImageCopy` was handed title textures whose memory was not readable. Both upload paths now check `/proc/self/maps` readability first. The host fault handler names the shared object and prints a `victory+0x…`/`lib+0x…` backtrace.
3. **DirectStorage `PAGE_DESTINATION` (`0ccba58`)**: the destination is a list of 64 KiB physical page numbers. Reads are written into the pages' `memfd` (`627` failed reads → `0` of 16,384).
4. **`CopyBufferRegion` named host addresses as `VkBuffer`s (`73f4cac`)**: the copy engine faulted (kernel `Xid 31`, CE0, `FAULT_PDE`) with no device loss reported, so the queue's timeline never moved and every title thread parked behind it (the "single-threaded" CPU picture). Both sides now resolve to real buffers. `VICTORY_SKIP_PIPELINES` now works on the Vulkan path (it was a silent no-op there).
5. **GPU-only memory in reserved ranges (`af02af3`)**: the title places render targets and buffers straight into a 24 GiB `XMemVirtualAlloc` reservation (protection `0x801`) it never commits from the CPU. As `PROT_NONE` it could not be imported, and the GPU hung (`Xid 109`, CTX SWITCH TIMEOUT). Reservations are now mapped read-write with `MAP_NORESERVE` (`671` → `1,034` frames in 40 s, 0 hangs, blank → this screen).

### What is next
- **Intermittent GPU timeline freeze under load**: a run under `--parallel 8` with no VRAM bound can freeze on submission 82 (a `draw(3x1)` fullscreen blit) whose timeline value never signals; the title's own watchdog then aborts (`0xc0000005` at `+0x2215c35`). Reproduced 1 of 8; 0 of 8 with `--vram 2048`. The harness now warns on over-subscription and names the freeze.
- **Untranslated shaders**: `v_bfi_b32`, `v_cmpx_gt_u32` and `v_cmpx_lt_f32` have no SPIR-V form yet, which drops two compute and two pixel pipelines on this screen.
- **Queue lock across GPU waits**: `record::shared()` is held while a timeline value is awaited, so one slow submission stalls every submitting thread.
- **PC-grade UX (planned)**: inject a native video settings menu into the title and wire up the controller-to-keyboard texture remapper (`victory-remap`).


---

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
nix develop --impure --command ./target/debug/victory-soak \
    --for 20 --stall 8 --vram 1024 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/boot \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

### Key flags

| Flag | Purpose |
|---|---|
| `--for S`, `--stall S` | Wall-clock limit and silence threshold before declaring a stall |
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
| `--stop-on TEXT` | Exit `0` (`PASSED`) the moment a target milestone line appears |
| `--disasm` / `--no-disasm` | Auto-disassemble top fault or stalled guest frames using `.pdata` + IAT + `.rdata` annotations |

### What a report gives you

- **`overrides`**: lists every active `VICTORY_*` probe, `VK_*` layer, and non-default harness flag — or `none (plain run)` — so a validation or probe run is never misread as a baseline.
- **`picture` & `picture stats`**: sampled colour breakdown plus a full-image RGBA scan (`R/G/B/A` min/max, exact non-background pixel count and percentage, and tight bounding box) so even a tiny 0.2% UI element is never missed.
- **`frame dump`**: grouped pass/draw/dispatch table for the presented frame with parameter offsets, shader hashes, topologies, and dumped `.spv` binaries for only the pipelines that touched the presented target.
- **Deduplicated `last output` & `message classes`**: collapses repeating log lines with `(xN)` and aggregates WARN/ERROR shapes with counts and time spans.
- **Bounded teardown**: every wait — including reaping a dead child — is bounded, so a soak never hangs.

---

## Building, inspecting, and testing

Run every build, test, and soak inside `nix develop --impure`, because the Vulkan loader and NVIDIA ICD live on the dev shell's path. Outside it, `victory` falls back to a headless recorder with no Vulkan device.

```sh
# Build the title runner and soak harness
nix develop --impure --command cargo build -p victory -p victory-harness

# Static reverse-engineering (runs with or without the dev shell)
./target/debug/victory inspect /path/to/game_scarlett_master.exe --disasm 0x2215c35:0x80
./target/debug/victory inspect /path/to/game_scarlett_master.exe --xrefs CreateCommittedResource
./target/debug/victory inspect /path/to/game_scarlett_master.exe --find-string "Scaleform"

# Run unit & integration tests (isolated per-process via nextest)
nix develop --impure --command cargo nextest run -p victory-spirv-emit
nix develop --impure --command cargo nextest run -p victory-harness
nix develop --impure --command cargo nextest run

# Shader translation gate and workspace lint/line-cap gate
nix develop --impure --command cargo xtask shaders --strict
bash scripts/gate.sh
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
4. **Always run inside `nix develop --impure`**, execute titles through `victory-soak`, and run tests through `cargo nextest run`.
5. **Respect file size caps** (prefer under 400 lines, max 500–600 lines for `.rs` files; 400 lines max for `.luau`), use `parking_lot` instead of `std::sync::Mutex`, and use `victory inspect` instead of external disassemblers.

---

## Credits and licence

Bloody descends from [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) and carries [readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound) as its Windows base; both are **GPL-3.0-or-later**, as is this repository. No game assets, title binaries, or NVIDIA SDK binaries are included in or will ever be committed to this repository.
