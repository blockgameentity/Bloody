# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its `report.json` on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Vulkan 1.4.357, Xbox Series build v1.0.2.1.

Command:

```sh
nix develop --impure --command ./target/debug/victory-soak \
    --for 20 --stall 8 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/readme \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

| Metric | Measured |
|---|---|
| Images mapped, imports bound | 8 title DLLs + main exe, **1,186 HLE imports**, 0 missing |
| Console services up | `xgameruntime`, GameInput, XUser (offline local user), DirectStorage (`.rpf` streaming), display (SDR), audio (XAPU/DSP) |
| Vulkan 1.4 in use | `hostImageCopy` (texture upload & readback), `maintenance5` (inline shader modules, `A8_UNORM` for DXGI 65), `maintenance6` (null index buffer), `pushDescriptor` (root parameters), `geometryShader` (rectangle lists). Enabled for later use: `dynamicRenderingLocalRead`, `indexTypeUint8`, `shaderSubgroupRotate`, `pipelineRobustness`, `vertexAttributeInstanceRateDivisor` |
| Frame graph (`--frame-dump`) | **3 render passes, 21 draws, 1 compute dispatch** per frame: offscreen 4K `R8G8B8A8_UNORM` + `D32_SFLOAT_S8_UINT` (`pass #0`: 1 full-screen draw; `pass #1`: 1 full-screen draw + 18 `draw_indexed` UI batches of 60..4,596 indices) composited onto the swapchain target (`pass #2 [PRESENTED]`: 1 full-screen draw) |
| Frames presented | **532 in 20 s** (`--min-frames 5: PASSED`), 11/11 screenshots written, 0 refused |
| Memory & stability | **3,593 MiB peak RSS**, 0 crashes, runs cleanly until `--for` ends it |
| Validation | **0 VUIDs, 0 lost devices** (`--fail-on-vuid: PASSED`) |
| Picture | **4K loading screen UI**: dark charcoal `#2c2020ff` background + bottom-right loading prompt, Xbox `(Y)` button icon, and white loading spinner (`20,243` non-background pixels in `bbox (2461,2044)..(3761,2104)`) |

### The status picture

![Frame 532: 4K loading screen background with bottom-right loading text, Xbox (Y) prompt, and white loading spinner](docs/status/frame-532-loading-ui.png)

*Frame 532 of `target/loop/readme`: the title now renders real 4K Scaleform UI geometry — dark charcoal `#2c2020ff` background, the bottom-right prompt with the Xbox `(Y)` button icon, and a crisp white `#f9f9f9ff` loading spinner on the far right (`20,243` non-background pixels, `0` VUIDs, `0` lost devices). **What is still blocking:** most letter glyphs in the bottom-right prompt fill black (`#000000ff`) while two vertical strokes and the spinner render white, and the center boot/legal text is not yet visible.*

```text
overrides     none (plain run)
ran           20.154s
rss           4 MiB at start, 3593 MiB at end, 3593 MiB peak
milestones    first draw yes · first capture frame 228 · first VUID never · 532 presented
picture       3840x2160 drawn: 5 colours (#2c2020ff 100%, #000000ff 0%, #f9f9f9ff 0%) of 4096 sampled pixels
picture stats R[0..249] G[0..249] B[0..249] A[88..255] · 20243 non-bg pixels (0.24%) bbox (2461,2044)..(3761,2104)
capture       --screenshot last: 11 written, 0 refused
frame dump    frame=513 shown=0x7ff250a500c0 passes=3 draws=21 dispatches=1
gate          --fail-on-vuid: PASSED (0 validation error line(s))
gate          --min-frames 5: PASSED (532 presented)
```

### What moved since the last Status

1. **Harness diagnostics (`fe0cd6b`)**: added `--frame-dump` (per-frame pass/draw/dispatch table + presented shader `.spv` dump), `--bisect-blank` (4-stage automated blank-screen ladder), full-image `picture stats` (exact channel ranges, non-background pixel count, bounding box), deduplicated `last output`, and an `overrides` banner so probe/layer runs are never confused with plain runs.
2. **Smooth float varyings (`d2fd01f`)**: stopped decorating `vec4` float varyings `Flat` in `victory-spirv-emit`, moving the 4K picture from solid `#000000ff` blank to real interpolated output (`1 -> 13` colours, `2,880` non-bg pixels).
3. **Per-PSO input layouts (`c8af919`)**: parsed `INPUT_LAYOUT` chunks per pipeline stream and packed 4-component colour attributes to fit the bound vertex stride (`13 -> 20` colours, `50.16%` non-bg coverage).
4. **MUBUF `idxen` stride scaling (`4ed46a6`)**: scaled `idxen` buffer offsets by element width (`n * 4` bytes) in `victory-spirv-emit` (`20 -> 345` sampled colours).
5. **Packed BGRA8 vertex colour & UI alpha blending (`30e3c23`)**: mapped 1-dword packed D3DCOLOR attributes to `B8G8R8A8_UNORM` and enabled `SRC_ALPHA / ONE_MINUS_SRC_ALPHA` blending for `stride=16` UI draws (`345 -> 1,103` colours, `A[36..255]`).
6. **16-bit index buffers (`c6864c4`)**: matched `DXGI_FORMAT_R16_UINT` (57) on index buffer views, turning scrambled UI triangles into legible bottom-right loading text, the Xbox `(Y)` prompt, and a crisp white spinner (`20,243` non-bg pixels, `0` VUIDs, `0` lost devices).

### What is next

- **Glyph shading & center boot text**: diagnose why most Scaleform glyphs in `pixel:e370f602fa0db9b2` fill black while the spinner and two strokes render white, and bring up the center boot/legal text.
- **Title menu & 3D scene**: advance past the loading screen into interactive menu and 3D world rendering.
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
