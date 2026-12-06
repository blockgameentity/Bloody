# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its report on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Xbox Series build v1.0.2.1.

**Current status: 120-second saved-profile world-load runs complete cleanly with 0 crashes, 0 Xids, 0 Vulkan validation errors, and an uncorrupted 3840x2160 picture.** The first-run flow, legal screens, Settings, key art, saved-profile load, and live 3D world entry all run without hitting the earlier `+0x23cf683` hang watchdog or Set 1 texture-card corruption. Playable 3D world rendering (bringing up live world lighting/culling/mesh passes and eliminating remaining stalls) is the active focus in `PLAN.md`.

Latest bounded 120 s release world-load run (`VICTORY_ONLINE=fake`, default asynchronous pipelines, `--for 120 --stall 20 --max-rss 32768`, `target/loop/world-rel-2`):

| Metric | Measured |
|---|---|
| Frames presented | **2,561** in 120.7 s (`world-rel-1` reached **4,246** frames into the live 3D world with 0 crashes) |
| How it ends | **`still running`** (ran cleanly to the 120 s bound; 0 crashes, 0 Xids, 0 VUIDs) |
| Picture | **3840x2160, 203 sampled colours, 6,898,799 non-bg pixels (83.17%)**, clean uncorrupted key art |
| GPU / descriptors | **5,129 submissions**, **23,474 texture binds**, **0 Set 1 overwrites**, **0 `ptr_check` refusals**, **0 dropped submissions** |
| Memory | **14,150 MiB peak RSS**, **10,919 MiB peak VRAM** (22,122 MiB budget) |
| Shaders | **16 pipelines built** (797 ms total compile, 14/14 pre-raster + 9/9 fragment GPL hits), **0 translation refusals**, **0 readback timeouts** |

### The status picture

![The game-load frame: the title's own picture, captured at 3840x2160 and shown at 1920x1080 (550 KiB) inside the asset policy's 640 KiB limit](docs/status/game-load.png)

*The last frame of `target/loop/world-rel-2` (saved-profile release load, default asynchronous pipelines, 120.7 s): **3840x2160, 6,898,799 non-bg pixels (83.17%)**, 0 crashes, 0 Xids, 0 VUIDs, and 0 Set 1 descriptor overwrites.*

### What moved since the last Status
1. **Guest `+0x23cf683` hang-watchdog crash fixed**: removing redundant per-slot `slot_readable()` calls in `stamp_slot_with` cut readability probes from 285M calls (18.3 s) to 189k (25 ms); 120 s release world-load soaks now complete with 0 crashes.
2. **Texture-card corruption fixed**: Set 1 `SAMPLED_COUNT` raised to **262,144** (131,072 placed slots), eliminating the 32k ring wrap (`0` overwrites in flight) alongside per-list `roots::Tables`, TOCTOU descriptor re-checks, and dynamic command-buffer ring growth (initial 64, `0` dropped `>16`-list submissions).
3. **3D world GPU features landed**: Linux `ExecuteIndirect` (`Draw`, `DrawIndexed`, `Dispatch`, `DispatchSingle`, `DispatchMesh`, counted and uncounted), `VK_EXT_mesh_shader` + `Stage::Mesh` SPIR-V (`SPV_EXT_mesh_shader`) + `DispatchMesh` / `DispatchMeshX`, and full `image_store` variants (`dmask`, `d16`, `_mip`/`_pck`, 1D/2D/3D).
4. **Shader compiler & SPIR-V wins**: `ptr_check` extracted into `DONT_INLINE` helpers (`CS_Tree_BatchCull` 2.12 MB → 1.13 MB, `OpLoopMerge` 560 → 2, `OpUDiv` 5,777 → 0), connected-component structurizer `Bools::meet`, `R5` differential oracle fixes (`v_bfm_b32`, `v_alignbit_b32`, `v_perm_b32`, `v_bfe`), `R6` 14-mode BC6H decoder & conformance tables, and `P11.1` `VK_KHR_pipeline_binary` export/publish.
5. **The BAR1 wall remains gone**: uploads use the 128 MiB staging ring (`23,454` uploads, `0` host copies, `0` waits, `0` refused) into P4 256 MiB image blocks; Gates G1, G2, G4, G5, and G6 pass.
6. **GPU safety**: `scripts/gpu` (`victory-soak gpu-check` + flock + per-boot kernel watch) remains mandatory; 0 card-level lines across all runs.

### Next: live 3D world visuals & unified optimization roadmap (`PLAN.md`)

1. **Verify live 3D world geometry & lighting**: run extended post-load world soaks with `ExecuteIndirect`, `VK_EXT_mesh_shader`, and full `image_store` active, using R3/R4 pass dumps and range probes to light up the 3D scene.
2. **Finish Part I memory homes (`PLAN.md`)**: P1 descriptor-heap translator (`heap_chain.rs` wired into `victory-spirv-emit`), P5(b) GPU detile + P5(c) residency feedback, P2 ReBAR WC-in-VRAM, P6–P9.
3. **Execute Part II deep optimizations (`PLAN.md` O0–O15)**: GPU timestamps/Perfetto (O0), zero-alloc arena recording & direct multi-threaded secondary command buffers (O1–O2), P-core/E-core pinning & HLE fast-path thunks (O3), 2 MiB hugepages & scatter VMA coalescing (O5), `io_uring` `O_DIRECT` coalescing & zstd packfile cache (O7–O8), irreducible CFG structurizer & SSA `mem2reg` (O9–O10), barrier coalescing & async compute/DMA queues (O11–O12), and transient RT aliasing / mip residency / low-latency pacing (O13–O15).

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
