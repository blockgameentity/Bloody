# Bloody (Victory)

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** is a cross-platform Xbox Series X|S (Scarlett) compatibility layer running native x86-64 console titles directly on Linux through Vulkan 1.4.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs natively on the host CPU, its console D3D12, GDK/XDK, Win32, and DirectStorage imports land in a Rust HLE layer (`victory-hle`), its RDNA2 shaders translate directly to SPIR-V (`victory-spirv-emit`), and every draw and compute dispatch executes on a portable Vulkan 1.4 backend (`victory-gpu` and `victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — workspace crates keep the `victory-*` prefix — built around a Linux-first Vulkan backend, a measurement-driven soak/validation harness (`victory-soak`), and a 100%-coverage RDNA2-vs-SPIR-V differential fuzzer.

---

## Quick Start

Enter the Nix dev shell (provides the Vulkan loader, NVIDIA ICD, `spirv-tools`, and native runtime libraries), build the release binary, and launch directly into an interactive desktop window:

```sh
nix develop --impure
cargo build --release -p victory
./target/release/victory run /path/to/game_scarlett_master.exe --execute
```

### Runtime Features & Controls

- **Uncapped FPS by default**: windowed presentation defaults to uncapped (`IMMEDIATE -> MAILBOX -> FIFO`). Set `VICTORY_VSYNC=1` or toggle V-Sync live inside **PC Settings**.
- **Native PC Settings (Title Screen & In-Game `Esc` / `Menu` Pause Menu)**:
  - Open **PC Settings** directly from the native bottom prompt bar on the **Title Screen** or inside the in-game **Pause Menu (`Esc` / `Menu`)** (click with the mouse, press `O` on keyboard, or press `LB + RB` on controller).
  - Zero-overhead Vulkan 2D overlay plane (`victory-vulkan::overlay`) — emits zero GPU work during gameplay.
  - Persists user settings in `victory.toml` with backup & automatic crash-revert guarding (`victory-settings`).
  - **Real-time Xbox controller <-> keyboard glyph swapping**: prompts switch instantaneously between Xbox glyphs (`(A)`, `(B)`, `(D-Pad)`) and keyboard keycaps (`[Enter]`, `[Esc]`, `[Arrows]`) on live keyboard or gamepad input (with stick/trigger deadzone filtering).
  - **`F2` frame-time sparkline** (rolling 120-frame graph + p50/p99), **`F12` PNG screenshot**, top-right toasts, and automatic **20 s before/after live setting delta measurement**.
- **PC Graphics Settings** (no Series X / Series S console toggle):
  - **Ray Tracing** (`Off` | `On`), **LOD Quality** (`Low` | `Medium` | `High` | `Ultra`), **Shadow Quality** (`Low` | `Medium` | `High` | `Ultra`), **Reflections** (`Low` | `High` | `RT`), and **Volumetrics** (`Low` | `Medium` | `High`), patched via hash-guarded retail hooks and RT compute shader gates while preserving full Series X memory pools and frame pacing.
  - **Live Vignette** (`On` | `Off`): switches the 6 `*WithVignette` post-process pixel shaders to their stock non-vignette twin shaders with **zero restart**.
- **Linux Audio**: shared `cpal` mixer supporting XAudio2, WASAPI, and 7.1.4 Spatial Audio (`ISpatialAudioClient`), with live volume/mute-when-unfocused/output-device switching and `VICTORY_AUDIO_DUMP=<file.wav>`.
- **Linux DLSS SR, 2x Frame Generation + Reflex, & HDR10**:
  - On-demand resumable SHA-256 downloader for NVIDIA NGX (`dlopen("libnvidia-ngx.so.1")` — zero static NVIDIA libraries), portable FidelityFX capture routing, and `VK_NV_low_latency2` Reflex latency markers/sleep.
  - HDR10 presentation via `VK_EXT_swapchain_colorspace`, real CTA-861 EDID HDR Static Metadata luminance parsing (`/sys/class/drm/card*-*/edid`), read-only Wayland `wp_color_manager_v1` probing, and `A2B10G10R10_UNORM_PACK32` + `HDR10_ST2084_EXT` swapchain with `VK_EXT_hdr_metadata` (honest SDR fallback when the display has no HDR).
- **Shader Warm-Up**: in-process `Lane::Warm` (`SCHED_IDLE`, efficiency cores, p99 frame-time paced), default-on portable pipeline book (`VICTORY_PIPELINE_BOOK=0` disables), and async `pipeline.cache` prefetch.
- **Saves & config**: set `VICTORY_DATA_DIR=/path/to/data` to choose where profile saves and `victory.toml` live.

#### Controls

- **PC Settings & Overlay**: Open **PC Settings** from the Title Screen or in-game Pause Menu (`Esc` / `Menu` -> click **PC Settings**, `O`, or `LB + RB`) · `F2` Frame-time Sparkline · `F12` Screenshot
- **Gamepads**: standard USB/Bluetooth controllers work plug-and-play via `gilrs` while the window is focused.
- **Default keyboard map** (physical key positions when focused):
  - **Left stick**: `W` `A` `S` `D` (`F` press) · **Right stick**: `I` `J` `K` `L` (`H` press)
  - **Triggers (LT / RT)**: `Z` / `C` · **Bumpers (LB / RB)**: `Q` / `E`
  - **Face buttons**: `Enter` (A), `Backspace` (B), `X`, `Y`
  - **D-Pad**: Arrow keys · **Menu / View**: `Esc` / `Tab`

---

## Current Status

Measured 2026-12-20 on an i7-14700K, 31 GiB RAM, RTX 4090 (driver 620.85.02), warm shader cache, windowed 80 s loads
of the intro cutscene at 3840x2160, ray tracing off (`target/loop/w153-ab/0-plain` for the numbers, `target/loop/p4-hair`
for the picture).

![The intro cutscene at night: two lit characters with raised hands; her hair is a flat yellow-olive](docs/status/p4-hair-night-street.jpg)

*The presented frame at 64 s. Skin, cloth, the cap, the beard, the street lamp, bokeh and the chromatic vignette are
lit and resolved. **Her hair is wrong**: flat yellow-olive instead of brown. The hair shader reads a 2560×1440 R8
render target at `table0+0x1400`. All 3,686,400 texels were zero in the p3 capture. The old dump always printed
`gpu_written=false` for committed images, so that flag could not establish whether the texture had a writer.
The cause of the colour difference remains open.*

- **Stability**: no Xid, no device loss, no GPU timeline freeze in the last 14 loads. The guest crash in
  `vcruntime140.dll` (a double release of shadow trap counts) is fixed (`VICTORY_SHADOW_TRAP_ONCE`); 1 load in the
  last 14 died in the older title-side crash at `+0x4e9b54a`. All 921 pipelines a run asked for were made, 0 refused.
- **What's drawn**: the cutscene plays as a lit 3D scene: G-buffer 91 %, lit 91 %, final 86 % of the frame. The black
  road of 2026-12-17 is fixed.
- **What's wrong in the picture**: hair lighting (above). Red pupils in some shots may be the title's retroreflective
  eye material; unverified.
- **Frame time**: **10.8 fps steady** (95 ms per frame), up from 4.72 fps on the w92
  baseline (2026-12-17), still far from the 300 fps target. CPU-bound (GPU busy 62 %, 59.6 ms of GPU work per frame): the
  title's five job threads spend most of their time in our descriptor-table stamping (`table_stamp` 52.7 ms per frame
  summed over threads). The top GPU program is a screen-probe ray binning pass at 2.5-3.2 ms per frame; four of the top
  five compute kernels compile to the driver's 168-register cap with spills.
- **Run-to-run spread**: identical loads land at ~10-12.5 fps or at ~5.5 fps. The slow mode is the same work done
  slower, with other processes on the P cores (30 % in one slow run). `scripts/gpu` now moves other jobs' builds to the
  E cores during a GPU run (`scripts/quiet-host`); not measured yet.
- **Memory**: host PSS peaks at 19.2 GiB, VRAM at 8.75 GiB, over the long-term budgets (13.5 GiB Series X, 6 GB GTX 1060).
- **Ray tracing**: opt-in (`VICTORY_HOST_RT=1`), not tested in a full game load.

Per-run measurements: `docs/status/w136-w137-h3-2026-12-19.md` (w142-w153), `docs/status/hair-p3-2026-12-20.md`,
`docs/status/w153-mode-spread-2026-12-20.md`, `docs/status/job-thread-hooks-2026-12-20.md`.

---

## Workspace & Architecture

Internal crates stay platform-independent; host-specific glue lives in `victory-linux` / `victory-windows`, and graphics is Vulkan 1.4 everywhere.

| Crate | Responsibility |
|---|---|
| `victory-core` | Shared types, XXH3-128 hashing, tracing, and low-level utilities |
| `victory-pe` | PE/COFF image parsing, sections, `.pdata`, imports, and exports |
| `victory-loader` | Maps title PE images, TLS, SEH, threads, and `dll!symbol` resolution |
| `victory-hle` | Console API HLE: D3D12, GDK/XDK (`xgameruntime`), Win32, DirectStorage, XUser, Bink2, `cpal` 7.1.4 spatial audio, portable FidelityFX capture, HDR display, live input |
| `victory-gpu` | D3D12.X objects & command recording onto Vulkan, NGX DLSS SR / DLSS-G 2x + Reflex, `Lane::GiantGraphics` & `Lane::Warm` compile lanes, PC graphics live shader gates, async uploads |
| `victory-vulkan` | Portable Vulkan 1.4 backend: instance/device/NGX extensions, zero-overhead 2D overlay plane, HDR10 (`VK_EXT_swapchain_colorspace` / EDID / PQ), dynamic rendering, async transfer, swapchain |
| `victory-settings` | `victory.toml` settings store, crash-revert `pending` guard, `FileWatcher`, overlay menu controller, and resumable SHA-256 NGX downloader |
| `victory-shader` | Console shader container unpacking, RDNA2/GFX10 decoding, CFG structurizer, and resource tracing |
| `victory-spirv` | Low-level SPIR-V binary builder, parser, and validator glue |
| `victory-spirv-emit` | RDNA2 -> SPIR-V emitter, guard/sanitizer passes, and differential fuzzer tests |
| `victory-shaders` | Shader archive (`shaders.rpf` / SGD5) discovery, hash->name index, and pre-compilation |
| `victory-isa-ref` | Portable CPU reference interpreter for RDNA2 ISA instructions used by the differential fuzzer |
| `victory-formats` | Console pixel format tables (`dxgiformat.h`), BCn decoders, and parallel texture detiling |
| `victory-pipeline` | Pipeline state stream parsing and shader/state metadata books |
| `victory-conformance` | Pure D3D12 -> Vulkan state translation conformance tables (samplers, depth/stencil, rasterizer) |
| `victory-game` | Title-specific metadata, paths, and bring-up hooks |
| `victory-remap` | Controller-to-keyboard prompt remapper with binding conflict detection and swap resolution |
| `victory-window` | Cross-platform windowing (`winit` Wayland/X11) |
| `victory-input` | Cross-platform live input (`gilrs` gamepads and keyboard events) |
| `victory-linux` | Linux host OS glue (active target) |
| `victory-windows` | Legacy Windows host OS glue inherited from the fork (unmaintained) |
| `victory-harness` | `victory-soak` bounded soak runner, crash/stall disassembler, visual differ, and regression gates |
| `apps/victory` | Main CLI binary (`run`, `inspect`, `translate`, `shader-names`, `config`, `census`), UX runtime, and hash-guarded PC graphics patches |
| `xtask` | Workspace tasks (`cargo xtask shaders --strict`, `tune`, `keys`) |

---

## Development & Testing

- `scripts/shell <cmd>` — cached Nix dev-shell wrapper (~0.05 s/call; `SHELL_REFRESH=1 scripts/shell true` refreshes) for CPU builds and tests.
- `scripts/gpu <cmd>` — acquires the cross-worktree GPU `flock` before running any GPU workload (one GPU run at a time).

```sh
# Build runner + soak harness
scripts/shell cargo build --release -p victory -p victory-harness

# 100%-coverage RDNA2-vs-SPIR-V differential fuzzer (CPU-only)
scripts/shell cargo nextest run -p victory-spirv -p victory-spirv-emit -p victory-isa-ref

# CPU-only Vulkan & GPU unit tests
VK_ICD_FILENAMES=/dev/null scripts/shell cargo nextest run -p victory-vulkan -p victory-gpu

# Full test suite & gates (always use cargo nextest run, never bare cargo test)
scripts/shell cargo nextest run
scripts/shell cargo xtask shaders --strict
bash scripts/gate.sh
```

### Bounded Soak & Validation (`victory-soak`)

Automated runs use `victory-soak` to enforce wall-clock, PSS, VRAM, and GPU timeline-freeze limits, capture HLE call traces (`calls-*.txt`), auto-disassemble crashes/stalls, and emit structured `report.txt` / `report.json` reports:

```sh
VICTORY_GPU_TIMESTAMPS=1 VICTORY_PASS_TARGETS=1 scripts/gpu ./target/release/victory-soak \
    --for 180 --stall 25 --frozen-after 25 --max-pss 20480 --vram 20000 \
    --seed-data /path/to/saved-profile --warm-from latest --vs latest \
    --screenshot last --frame-dump --out target/loop/run-1 \
    -- ./target/release/victory run /path/to/game_scarlett_master.exe --execute
```

Key flags: `--warm-from <path|latest>`, `--seed-data <dir>`, `--validate` (Khronos validation + deduplicated VUID summary), `--vs <dir|latest>` (3-line delta scoreboard), `--max-pss MiB`, `--window`, `--screenshot last`, `--frame-dump`, `--golden <ref.png>`, `--bisect-blank`, `--bisect-hidden`, `VICTORY_PASS_TARGETS=1` (`passes.md`), `VICTORY_GPU_TIMESTAMPS=1` (Top-10 slowest-shader triage), and `VICTORY_SKIP_SHADERS` / `VICTORY_STOP_AFTER_PASS`.

The soak report shows the five shaders or graphics stage sets with the most measured build work. The full ranking is in `report.json` under `shader_times`. To inspect an existing run, a soak warm, or a redirected warm log offline, use

```sh
target/release/victory-soak --shader-times target/loop/run-1 --top 20
target/release/victory-soak --shader-times target/loop/run-1/warm-shader-times.log --sort translate
target/release/victory-soak --shader-times warm.log --sort compile --json
```

The default `work` ranking sums fresh translation and compute driver time by shader hash. Slow graphics builds stay grouped by stage set (`--sort graphics`). Precompile waits and cache probes appear separately under `--sort queue`. Times accumulate across attempts and parallel workers, so they can exceed elapsed time. A dash means no measurement, and `~` marks rounded translations from older logs. A directory selects its newest run log, falling back to the warm log. An explicit `VICTORY_LOG_FILE` keeps its own destination. Timing events require INFO logging.

Static inspection:

```sh
./target/release/victory inspect /path/to/game_scarlett_master.exe --disasm 0x2215c35:0x80
./target/release/victory inspect /path/to/game_scarlett_master.exe --xrefs CreateCommittedResource
./target/release/victory shader-names /path/to/shaders.rpf <hash>
```

---

## Contributing & Ground Rules

See [`AGENTS.md`](AGENTS.md) for the full working contract (line caps, `parking_lot` over `std::sync::Mutex`, `rg`/`fd`, `victory inspect`, and memory-optimization discipline).

---

## Licence & Credits

Bloody descends from [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) and carries [readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound) as its Windows base. Several translation rules are ported from [skuza-oss/vodka](https://github.com/skuza-oss/vodka) (a GPL-3.0 D3D12 layer for the same title; see `docs/vodka-rules.md` and the attribution in each ported file); all are **GPL-3.0-or-later**, as is this repository. The ultrawide output (`VICTORY_OUTPUT`, `docs/ultrawide.md`) is ported from [outcome/VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) (**MIT**, Copyright (c) 2026 PicaroDL; the notice is in each ported file). No game assets, title binaries, or proprietary SDK binaries are included in or will ever be committed to this repository ([asset policy](docs/asset-policy.md)).
