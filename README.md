# Bloody (Victory)

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** is a cross-platform Xbox Series X|S (Scarlett) compatibility layer running native x86-64 console titles directly on Linux through Vulkan 1.4.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs natively on the host CPU, its console D3D12, GDK/XDK, Win32, and DirectStorage imports land in a Rust HLE layer (`victory-hle`), its RDNA2 shaders translate directly to SPIR-V (`victory-spirv-emit`), and every draw and compute dispatch executes on a portable Vulkan 1.4 backend (`victory-gpu` and `victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — workspace crates keep the `victory-*` prefix — built around a Linux-first Vulkan backend, a measurement-driven soak/validation harness (`victory-soak`), and a 100%-coverage RDNA2-vs-SPIR-V differential fuzzer.

---

## Capabilities & Performance Architecture

- **Native RDNA2 → SPIR-V compiler (`victory-shader`, `victory-spirv-emit`, `victory-isa-ref`)**:
  - Translates graphics, compute, amplification, and mesh shaders (`VK_EXT_mesh_shader` / `SPV_EXT_mesh_shader`), `ExecuteIndirect` (`Draw`, `DrawIndexed`, `Dispatch`, `DispatchMesh`, counted and uncounted), and full `image_store` variants.
  - Fast-path `DONT_INLINE` `ptr_check` helpers, `VK_KHR_pipeline_binary` caching, and a **100%-coverage RDNA2-vs-SPIR-V differential fuzzer** checking scalar, vector, bitfield, 16-bit/packed, double, compare, SDWA, and DPP/cross-lane instructions against `victory-isa-ref`.
- **Multi-threaded Vulkan 1.4 backend (`victory-gpu`, `victory-vulkan`)**:
  - **Parallel `ExecuteCommandLists` recording**: per-slot `VkCommandPool`s with race-free cross-stream `Stream::plan_layouts` and a dedicated recording thread pool.
  - **Async `VK_QUEUE_TRANSFER` uploads**: dedicated transfer queue with monotonic timeline-semaphore bridging and 128 MiB staging ring into 256 MiB placed image blocks (eliminating BAR1 exhaustion).
  - **Parallel CPU detiling & descriptor-heap scanning**: rayon-parallelised texture detiling (`victory-formats`), coalesced dirty-range descriptor-heap sweeps, and 64-way sharded descriptor stamping.
  - **Scoped D3D12 Enhanced Barriers**: exact `d3d12.h` sync/access translation to `Barrier::MemoryScoped` with `DRAW_INDIRECT` guards.
  - **Uncapped default presentation**: windowed mode defaults to `IMMEDIATE → MAILBOX → FIFO` (`VICTORY_VSYNC=1` for vsync) with live gamepad (`gilrs`) and keyboard input.
  - **Host memory & VRAM discipline**: aggressive host PSS and VRAM overhead reduction (reclaiming freed/dead allocations and shrinking driver/metadata overhead without crippling live title streaming pools).
- **Roadmap**: UX, visual bring-up, and next-stage performance milestones are tracked in `PLAN_UX.md`.

---

## Workspace Layout

Internal crates stay platform-independent; host-specific glue lives in `victory-linux` / `victory-windows`, and graphics is Vulkan everywhere.

| Crate | Responsibility |
|---|---|
| `victory-core` | Shared types, hashing, tracing, and low-level utilities |
| `victory-pe` | PE/COFF image parsing, sections, `.pdata`, imports, and exports |
| `victory-loader` | Maps title PE images, TLS, SEH, threads, and `dll!symbol` resolution |
| `victory-hle` | Console API HLE: D3D12, GDK/XDK (`xgameruntime`), Win32, DirectStorage, XUser, Bink2, audio, input |
| `victory-gpu` | D3D12 objects (devices, queues, command lists, descriptors, targets, pipelines) mapped onto Vulkan |
| `victory-vulkan` | Portable Vulkan 1.4 backend: instance, device, queues, dynamic rendering, staging, swapchain, readback |
| `victory-shader` | Console shader container unpacking, RDNA2/GFX10 decoding, CFG structurizer, and resource tracing |
| `victory-spirv` | Low-level SPIR-V binary builder, parser, and validator glue |
| `victory-spirv-emit` | RDNA2 → SPIR-V emitter, guard/sanitizer passes, and differential fuzzer tests |
| `victory-shaders` | Shader archive (`shaders.rpf` / SGD5) discovery, hash→name index, and pre-compilation |
| `victory-isa-ref` | Portable CPU reference interpreter for RDNA2 ISA instructions used by the differential fuzzer |
| `victory-formats` | Console pixel format tables (`dxgiformat.h`), BCn decoders, and parallel texture detiling |
| `victory-pipeline` | Pipeline state stream parsing and shader/state metadata books |
| `victory-conformance` | Pure D3D12 → Vulkan state translation conformance tables (samplers, depth/stencil, rasterizer) |
| `victory-game` | Title-specific metadata, paths, and bring-up hooks |
| `victory-remap` | Controller-to-keyboard prompt texture remapper |
| `victory-window` | Cross-platform windowing (`winit` Wayland/X11) |
| `victory-input` | Cross-platform live input (`gilrs` gamepads and keyboard fallback) |
| `victory-linux` | Linux host OS glue (active target) |
| `victory-windows` | Legacy Windows host OS glue inherited from the fork (unmaintained) |
| `victory-harness` | `victory-soak` bounded soak runner, crash/stall disassembler, visual differ, and regression gates |
| `apps/victory` | Main CLI binary (`run`, `inspect`, `translate`, `shader-names`, `config`, `census`) |
| `xtask` | Workspace tasks (`cargo xtask shaders --strict`, `tune`, `keys`) |

---

## Quick Start

### 1. Dev Shell & GPU Serialization

Run all builds, tests, and GPU runs inside the Nix dev shell so the Vulkan loader, NVIDIA ICD, `spirv-tools`, and native runtime libraries are on `LD_LIBRARY_PATH`:

- `scripts/shell <cmd>` — cached `nix print-dev-env --impure` (~0.05 s per call; `SHELL_REFRESH=1 scripts/shell true` refreshes). Use for all CPU builds and tests.
- `scripts/gpu <cmd>` — acquires the cross-worktree GPU `flock` and delegates to `scripts/shell`. Use for every GPU run (one GPU run at a time).

### 2. Build

```sh
scripts/shell cargo build --release -p victory -p victory-harness
```

### 3. Tests & Differential Fuzzer

Always run tests with `cargo nextest run` (never bare `cargo test`):

```sh
# 100%-coverage RDNA2-vs-SPIR-V differential fuzzer (CPU-only)
scripts/shell cargo nextest run -p victory-spirv -p victory-spirv-emit -p victory-isa-ref

# CPU-only Vulkan & GPU unit tests (no GPU touched)
VK_ICD_FILENAMES=/dev/null scripts/shell cargo nextest run -p victory-vulkan -p victory-gpu

# Full workspace suite & gates
scripts/shell cargo nextest run
scripts/shell cargo xtask shaders --strict
bash scripts/gate.sh
```

### 4. Running Titles via `victory-soak`

Always run titles through `victory-soak` — never bare `victory run`. `victory-soak` enforces wall-clock, PSS, VRAM, and GPU timeline-freeze limits, captures HLE call traces (`calls-*.txt`), auto-disassembles crashes/stalls, inspects screenshots, and writes structured `report.txt` and `report.json` files.

```sh
VICTORY_GPU_TIMESTAMPS=1 VICTORY_PASS_TARGETS=1 scripts/gpu ./target/release/victory-soak \
    --for 180 --stall 25 --frozen-after 25 --max-pss 24576 --vram 20000 \
    --seed-data /path/to/saved-profile --warm-from latest --vs latest \
    --screenshot last --frame-dump --out target/loop/run-1 \
    -- ./target/release/victory run /path/to/game_scarlett_master.exe --execute
```

#### Key `victory-soak` Flags & Diagnostics

| Flag / Env | Purpose |
|---|---|
| `--warm-from <path\|latest>` | Pre-warm the shader cache across all CPU cores from a previous run's `hot-shaders.txt` |
| `--seed-data <dir>` | Copy a saved profile into a clean temp `VICTORY_DATA_DIR` (keeps the seed untouched) |
| `--validate` | Enable `VK_LAYER_KHRONOS_validation` + `--fail-on-vuid` with deduplicated VUID summary |
| `--vs <dir\|latest>` | Print a compact 3-line progress scoreboard (verdict, VUIDs, PSS peak, VRAM peak, Top-1 shader) |
| `--max-pss MiB`, `--vram MiB` | Hard host PSS and GPU VRAM ceilings |
| `--for S`, `--stall S`, `--frozen-after S` | Wall-clock limit, log-silence stall timer, and GPU timeline-freeze watchdog |
| `--window` | Interactive run with a real desktop window/swapchain, frame-time stats, and live input |
| `--screenshot N\|first-drawn\|last\|all` | Capture `current.png` + display-composited `shown.png` and compute full RGBA pixel stats |
| `--frame-dump`, `--golden <ref.png>` | Dump presented-frame passes/draws/dispatches + `.spv` shaders; pixel-diff against a golden PNG |
| `--bisect-blank`, `--bisect-hidden` | Automated 4-stage visual bisection ladders for blank or missing draws |
| `--break RVA`, `--watch-write ADDR`, `--patch` | Zero-rebuild live `int3` probes, hardware write watchpoints, and guest code patches |
| `VICTORY_PASS_TARGETS=1` | Dump offscreen render-pass targets and generate `<out>/passes.md` (non-zero %, NaN/Inf/neg, min/max luma) |
| `VICTORY_GPU_TIMESTAMPS=1` | Populate `report.txt`/`report.json` Top-10 slowest-shader GPU triage |
| `VICTORY_SKIP_SHADERS`, `VICTORY_STOP_AFTER_PASS` | Zero-rebuild draw/dispatch isolation switches |

### 5. Static Reverse-Engineering

```sh
./target/release/victory inspect /path/to/game_scarlett_master.exe --disasm 0x2215c35:0x80
./target/release/victory inspect /path/to/game_scarlett_master.exe --xrefs CreateCommittedResource
./target/release/victory shader-names /path/to/shaders.rpf <hash>
```

---

## Contributing & Ground Rules

See [`AGENTS.md`](AGENTS.md) for the full working contract:

- Run builds/tests via `scripts/shell` and every GPU run via `scripts/gpu`; always launch titles through `victory-soak` and test with `cargo nextest run`.
- Search with `rg`/`fd`, disassemble with `victory inspect`, and use `parking_lot` rather than `std::sync::Mutex`.
- Respect line caps (prefer ≤ 400 lines, max 500–600 lines for `.rs`; max 400 for `.luau`).
- Memory optimizations must reclaim host/driver overhead or dead allocations and never shrink live title streaming/asset pools.

---

## Licence & Credits

Bloody descends from [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) and carries [readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound) as its Windows base; all are **GPL-3.0-or-later**, as is this repository. No game assets, title binaries, or proprietary SDK binaries are included in or will ever be committed to this repository ([asset policy](docs/asset-policy.md)).
