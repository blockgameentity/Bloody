# Bloody

> Mirror: http://ndsobjvy3nbvs6i7qsjgk44p2badh6mqwbuao47viqwbdhbz2ma2hiid.onion

**Bloody** is a native x86-64 Xbox Series X|S (Scarlett) compatibility layer for Linux, translating console graphics directly to **Vulkan 1.4** and accelerating hot CPU, memory, shader, texture, and audio kernels with an **in-tree patched Blood v0.0.25 compiler fork** (`blood/fork/`).

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs natively on the host CPU; console D3D12.X, GDK/XDK, Win32, DirectStorage, and audio imports land in a Rust HLE layer (`victory-hle`); RDNA2/GFX10 shaders translate directly to SPIR-V (`victory-spirv-emit`); Vulkan 1.4 draws them (`victory-gpu`, `victory-vulkan`); and 25+ proven AVX2/F16C **Blood** kernels (`blood/kernels/`, `victory-blood`) handle descriptor scanning, memory tracking, SPIR-V parsing/DCE, texture detiling/BCn/BCPack, XMA2 audio, and hashing.

Bloody descends from [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — workspace crates retain the `victory-*` prefix — with a Linux-first Vulkan 1.4 backend, an automated soak/validation harness (`victory-soak`), a 100%-coverage RDNA2-vs-SPIR-V differential fuzzer, and a self-contained Blood compiler fork.

---

## Quick Start

### 1. Build Bloody's in-tree Blood compiler fork (once)

`victory-blood` builds `blood/kernels/` using Bloody's patched Blood v0.0.25 toolchain (`~/.blood/toolchains/v0.0.25-bloody/blood`, preferring Clang 23.1.7 + lld 23.1.7 to match `rustc`'s LLVM 23):

```sh
# Requires a bootstrap Blood 0.0.25 binary (`~/.blood/bin/blood`) or BLOOD_BOOT
blood/build-toolchain.sh
```

### 2. Enter the Nix dev shell, build, and run

```sh
nix develop --impure
cargo build --release -p victory
./target/release/victory run /path/to/game_scarlett_master.exe --execute
```

---

## Current Status

Measured 2026-12-26 on an i7-14700K, 31 GiB RAM, RTX 4090, warm shader cache, windowed 120 s loads of the intro cutscene at 3840×2160, ray tracing off (`target/loop/w335-nodict` for frame times, `target/loop/w352-hair` for picture).

![The intro cutscene at night: a police officer and the lead, both lit red by the patrol car](docs/status/w352-at90.jpg)

*Presented frame at 90 s: facial geometry, badge, shoulder patch, tattoos, skin, and hair resolved cleanly.*

- **Stability:** zero Xids and zero device losses across the 2026-12-26 loads; all 1,615 requested pipelines built, 0 refused.
- **Frame time:** **32.1 fps steady** (31.0 ms/frame, 1% low 22.3 fps, up from 10.8 fps on 2026-12-20). GPU-bound at 29.4 ms GPU/frame (light shots ~15 ms, heavy shots ~37 ms).
- **Long-term performance targets:** 300+ fps natively on RTX 4090, ~120 fps on GTX 1060 6 GB (Pascal fallback kept fast), and a solid 60 fps on Steam Deck (16 GB unified memory), keeping combined host RAM + VRAM within the Series X's ~13.5 GiB title budget.
- **Known visual/memory items:** minor square artefacts on the patrol car in some shots; one missing exterior wall panel in ultrawide (`VICTORY_OUTPUT=3440x1440`); 90 s memory currently ~15 GiB host PSS + 12.1 GiB VRAM.
- **Ray tracing:** opt-in (`VICTORY_RAYTRACING=on`) and off in the figures above.

Per-run logs and switch reference live in `docs/status/` and [`AGENTS.md`](AGENTS.md).

---

## Blood Compiler Fork & Native Kernels (`blood/`)

Bloody ships its own patched fork of **Blood v0.0.25** in [`blood/fork/`](blood/fork/BLOODY_PATCHES.md) (5 commits on top of upstream `219f79e`), with [`blood/build-toolchain.sh`](blood/build-toolchain.sh) to build and seal `~/.blood/toolchains/v0.0.25-bloody/`.

### Key compiler patches in `blood/fork/`

- **64-bit integer SIMD:** `std.simd.{u64x2, u64x4, i64x2, i64x4}`.
- **Zero-overhead trusted C ABI (`@c_fn(..., trusted_abi: true)`):** `noalias nocapture noundef nonnull [readonly]`, `range(i64 0, 2^48 / elem_sz)` on slice lengths, call-site `alwaysinline` (zero wrapper thunks / stack copies), zero-trap `StructPtr`, and `attributes #7` `"frame-pointer"="none"` (recovers `%rbp`, all 15 GPRs).
- **Direct x86 AVX2 lowering:** `vptest` for `ZeroTest` (`w == 16, 32`), `vmovmskpd`/`vmovmskps` for `w == 4`, branchless `select_*`/`prefetch_read_*`, and loop-invariant SIMD span checks.
- **Bounded `f32 -> i32/u32` & vector shuffles:** sound same-block `F32VecBounds` elides dead `vcmpleps`/`vcmpordps`/`vxorps`/`vandps` around `vcvttps2dq` (with LLVM 23 `range` return metadata), and `maybe_push_vec_shuffle_array` folds 1/2-source `from_array` permutations into LLVM `shufflevector` (cutting 4×4 `f64` transposes from 22 → 8 instructions).

### Wired Blood kernels (`blood/kernels/`)

Every Blood port is 100%-safe Blood (`signal_safe: true, trusted_abi: true`, 0 inner-loop bounds traps verified via `objdump -d -r`), kept only when it beats live Rust and ties/beats matched safe AVX2 Rust in `--release`, and carries a runtime `=0` escape hatch back to Rust:

| Area | Kernel(s) | Measured `--release` speedup | Escape hatch |
|---|---|---|---|
| **GPU descriptor & root tables** | `heap_scan`, `root_scan`, `view_memo`, `walk_memo`, `stamp_memo`, `taint_tail` | `heap_scan` **1.6–1.8×**; `root_scan` **5.3–18.3×** lookup (**1.6–5.8×** flush); `view_memo` **1.2–1.94×**; zero-trap audit **-7–31%** | `VICTORY_BLOOD_{HEAP_SCAN,ROOT_SCAN,VIEW_MEMO,STAMP_MEMO}=0` |
| **GPU memory, taint & sanitize** | `taint_scan`, `range_scan`, `vk_sanitize` | `taint_scan` **1.1–4.6×** (**112–172×** Eytzinger miss); `uav_memory` **1.8–2.2× 1T / 12.5–13× 4T**; `vk_sanitize` **2.5–25.5×** | `VICTORY_BLOOD_{TAINT_SCAN,UAV_MEM,VK_SANITIZE}=0` |
| **Targets & hashing** | `content_hash`, `rgba_scan`, `mapped_diff`, `core_fast` | `content_hash` **+8–27%** over `unsafe` AVX2 Rust; `rgba_scan` **7.7–12.5×**; `mapped_diff` **17.5–19.0×** @ 4 KiB; `core_fast` XXH3-128 **~2×** P-core | `VICTORY_BLOOD_{CONTENT_HASH,RGBA_SCAN,MAPPED_DIFF,CORE_HASH}=0` |
| **Device memory & paging** | `bitmap_scan`, `dirty_fold`, `span_flips` | `bitmap_scan` **4.2–36.0×**; `dirty_fold` **2.6–9.1×** (`merge` **1.15–1.76×** vs matched Rust); `span_flips` **2.4–103.9×** | `VICTORY_BLOOD_{BITMAP_SCAN,DIRTY_FOLD,SPAN_FLIPS}=0` |
| **Textures & DirectStorage** | `raw` (`detile_fast`), `tile_fast`, `bcpack`, `bcn_decode`, `bc6h_decode`, `bc7_decode`, `pixel_conv` | `tile_fast` **1.1–2.5×**; `bcpack` **2.39×** whole decode; BC1–BC5 **1.9–3.8×**, BC6H **5.7–7.8×**, BC7 **12.9–39.7×**; 7× `pixel_conv` **1.1–150×** | `VICTORY_BLOOD_{XG_TILE,BCPACK}=0` |
| **Shaders & SPIR-V** | `gfx10_decode`, `spirv_scan`, `spirv_cost`, `spirv_dce` | `gfx10_decode` **13.0–53.6×** CFG; `spirv_scan` **1.8–2.7×** (**+6–13%** vs matched Rust); `spirv_cost`/packfile **4.0–6.3×**; `spirv_dce` **4.5–7.9×** | `VICTORY_BLOOD_{GFX10_DECODE,SPIRV_SCAN,SPIRV_COST,SPIRV_DCE}=0` |
| **Audio & tooling** | `xma_imdct`, `probe_reduce` | XMA2 IMDCT/window/PCM **4.3–15×** (0 `vblendpd`, 0 traps); `probe_reduce` **1.2–25×** (**2.5–3.6×** less CPU) | `VICTORY_BLOOD_{XMA,PROBE_REDUCE}=0` |

Full benchmark tables and build notes: [`blood/README.md`](blood/README.md).

---

## Runtime Features & Controls

- **Uncapped FPS by default:** windowed presentation prefers `IMMEDIATE -> MAILBOX -> FIFO` (`VICTORY_VSYNC=1` or toggle inside **PC Settings**).
- **Native PC Settings Overlay (`victory-vulkan::overlay`):**
  - Open from the Title Screen or Pause Menu (`Esc` / `Menu` -> **PC Settings**, `O`, or `LB + RB`). Emits zero GPU work during gameplay.
  - Persists to `victory.toml` with backup & automatic crash-revert guarding (`victory-settings`).
  - Live Xbox controller <-> keyboard glyph swapping, `F2` frame-time sparkline (120-frame p50/p99), `F12` PNG screenshot, and 20 s before/after live delta measurement.
  - **PC Graphics Settings:** Ray Tracing (`Off` | `On`), LOD / Shadow / Reflections / Volumetrics quality tiers, and zero-restart Live Vignette toggle.
- **Linux Audio:** `cpal` mixer supporting XAudio2, WASAPI, 7.1.4 Spatial Audio (`ISpatialAudioClient`), Blood AVX2 XMA2 decoding, live device/volume switching, and `VICTORY_AUDIO_DUMP=<file.wav>`.
- **DLSS SR, 2× Frame Generation + Reflex, & HDR10:** on-demand SHA-256-verified NVIDIA NGX loader (`dlopen("libnvidia-ngx.so.1")`, zero static NVIDIA deps), `VK_NV_low_latency2`, and `VK_EXT_swapchain_colorspace` + EDID HDR10 (`A2B10G10R10_UNORM_PACK32` + `HDR10_ST2084_EXT`) with SDR fallback.
- **Shader Warm-Up:** `Lane::Warm` (`SCHED_IDLE`, efficiency cores, p99-paced), portable pipeline book (`VICTORY_PIPELINE_BOOK=0` disables), and async `pipeline.cache` prefetch.
- **Saves & config:** set `VICTORY_DATA_DIR=/path/to/data` to pick the profile/settings directory.

### Controls

- **Overlay & tools:** `O` / `LB + RB` (PC Settings from Title/Pause) · `F2` Frame-time Sparkline · `F12` Screenshot
- **Gamepads:** plug-and-play USB/Bluetooth via `gilrs` while focused.
- **Default keyboard map:** Left stick `W A S D` (`F` press) · Right stick `I J K L` (`H` press) · Triggers `Z` / `C` · Bumpers `Q` / `E` · Face `Enter` (A), `Backspace` (B), `X`, `Y` · D-Pad Arrows · Menu / View `Esc` / `Tab`.

---

## Workspace & Architecture

Internals stay platform-independent; host-specific glue lives in `victory-linux` / `victory-windows`, and graphics is Vulkan 1.4 everywhere.

| Path / Crate | Responsibility |
|---|---|
| `blood/fork/` | In-tree patched Blood v0.0.25 compiler & stdlib fork + `blood/build-toolchain.sh` |
| `blood/kernels/` | 25+ 100%-safe AVX2/F16C Blood kernels compiled into `libvictory_blood_kernels.a` |
| `victory-blood` | Rust FFI wrappers, runtime feature guards, parity suites, and benchmarks for `blood/kernels/` |
| `victory-core` | Shared types, Blood-accelerated XXH3-128 hashing, tracing, arenas, and profiling utilities |
| `victory-devmem` | Device memory page tracking, VRAM tile placement, Blood `bitmap_scan` / `dirty_fold` / `span_flips` |
| `victory-pe` | PE/COFF image parsing, sections, `.pdata`, imports, and exports |
| `victory-loader` | Native PE mapping, TLS, SEH, threads, and `dll!symbol` resolution |
| `victory-hle` | Console HLE: D3D12.X, GDK/XDK, Win32, DirectStorage (Blood `bcpack`), XG texture copies (Blood `tile_fast`), XMA2/cpal 7.1.4 audio, Bink2, HDR, input |
| `victory-gpu` | D3D12.X objects & command recording onto Vulkan, descriptor/root/taint/target Blood kernels, NGX DLSS/Reflex, `Lane::GiantGraphics` & `Lane::Warm` |
| `victory-vulkan` | Portable Vulkan 1.4 backend: dynamic rendering, Blood `vk_sanitize`, 2D overlay plane, HDR10, async transfer, swapchain |
| `victory-settings` | `victory.toml` store, crash-revert `pending` guard, `FileWatcher`, overlay controller, SHA-256 NGX downloader |
| `victory-shader` | Console shader containers, Blood `gfx10_decode` RDNA2 decoder, CFG structurizer, resource tracing |
| `victory-spirv` | Low-level SPIR-V builder, Blood `spirv_scan` parser, and validator glue |
| `victory-spirv-emit` | RDNA2 -> SPIR-V emitter, guard/sanitizer/unswitch/hoist passes, Blood `spirv_dce`, differential fuzzer |
| `victory-shaders` | Shader archive (`shaders.rpf` / SGD5) discovery, Blood `spirv_cost` & `packfile` batch lookup, pre-compilation |
| `victory-isa-ref` | Portable CPU reference interpreter for RDNA2 ISA instructions used by the differential fuzzer |
| `victory-formats` | Console pixel formats, BCn/XMA2/BCPack codecs, and parallel texture tiling/detiling |
| `victory-pipeline` | Pipeline state stream parsing and shader/state metadata books |
| `victory-conformance` | Pure D3D12 -> Vulkan state translation conformance tables |
| `victory-game` | Title-specific metadata, paths, and bring-up hooks |
| `victory-remap` | Controller-to-keyboard prompt remapper and Blood `probe_reduce` signature scanner |
| `victory-window` | Cross-platform windowing (`winit` Wayland/X11) |
| `victory-input` | Cross-platform live input (`gilrs` gamepads and keyboard events) |
| `victory-linux` / `victory-windows` | Host OS glue (Linux active; Windows legacy) |
| `victory-harness` | `victory-soak` bounded soak runner, crash/stall disassembler, visual differ, regression gates |
| `apps/victory` | Main CLI (`run`, `inspect`, `translate`, `shader-names`, `config`, `census`) |
| `xtask` | Workspace tasks (`cargo xtask shaders --strict`, `tune`, `keys`) |

---

## Development, Testing & Verification

- `scripts/shell <cmd>` — cached Nix dev-shell wrapper (~0.05 s/call; `SHELL_REFRESH=1 scripts/shell true` refreshes).
- `scripts/heavy <cmd>` — runs heavy builds/loads inside `victory-heavy.slice` (24 GiB cap so the desktop never OOMs).
- `scripts/gpu <cmd>` — acquires the cross-worktree GPU `flock` (one GPU workload at a time).

```sh
# Build runner + soak harness
scripts/shell cargo build --release -p victory -p victory-harness

# Blood kernel parity tests + release benchmarks
scripts/shell cargo nextest run --release -p victory-blood
scripts/shell cargo bench -p victory-blood --bench bc7_decode

# RDNA2-vs-SPIR-V differential fuzzer (CPU-only)
scripts/shell cargo nextest run -p victory-spirv -p victory-spirv-emit -p victory-isa-ref

# CPU-only Vulkan & GPU unit tests
VK_ICD_FILENAMES=/dev/null scripts/shell cargo nextest run -p victory-vulkan -p victory-gpu

# Full test suite & gates (always use cargo nextest run)
scripts/shell cargo nextest run
scripts/shell cargo xtask shaders --strict
bash scripts/gate.sh
```

### Bounded Soak & Inspection (`victory-soak`, `victory inspect`)

```sh
VICTORY_GPU_TIMESTAMPS=1 VICTORY_PASS_TARGETS=1 scripts/gpu ./target/release/victory-soak \
    --for 180 --stall 25 --frozen-after 25 --max-pss 20480 --vram 20000 \
    --seed-data /path/to/saved-profile --warm-from latest --vs latest \
    --screenshot last --frame-dump --out target/loop/run-1 \
    -- ./target/release/victory run /path/to/game_scarlett_master.exe --execute

# Offline shader build-time ranking from a soak run or warm log
./target/release/victory-soak --shader-times target/loop/run-1 --top 20

# Disassemble title PE code (always use victory inspect, never objdump)
./target/release/victory inspect /path/to/game_scarlett_master.exe --disasm 0x2215c35:0x80
./target/release/victory inspect /path/to/game_scarlett_master.exe --xrefs CreateCommittedResource
./target/release/victory shader-names /path/to/shaders.rpf <hash>
```

---

## Contributing & Ground Rules

See [`AGENTS.md`](AGENTS.md) for the full working contract (`.rs` ≤ 600 lines, `.luau` ≤ 400 lines, `parking_lot` over `std::sync::Mutex`, `rg`/`fd`, `victory inspect`, `scripts/heavy`, and memory-optimization rules).

---

## Licence & Credits

Bloody descends from [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) and carries [readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound) as its Windows base. Several translation rules are ported from [skuza-oss/vodka](https://github.com/skuza-oss/vodka) (GPL-3.0; see `docs/vodka-rules.md` and per-file attribution); all are **GPL-3.0-or-later**, as is this repository. Ultrawide output (`VICTORY_OUTPUT`, `docs/ultrawide.md`) is ported from [outcome/VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) (**MIT**, Copyright (c) 2026 PicaroDL). The in-tree Blood compiler fork (`blood/fork/`) carries its own licence in [`blood/fork/LICENSE`](blood/fork/LICENSE). No game assets, title binaries, or proprietary SDK binaries are included in or will ever be committed to this repository ([asset policy](docs/asset-policy.md)).
