# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its `report.json` on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Vulkan 1.4.357, Xbox Series build v1.0.2.1.

Command (`VICTORY_PAD` presses A at 4.5, 6 and 7.5 s, which is what walks the title past its title screen headlessly; the title takes input from about 4 s, and the later presses cover a slower boot under `--parallel`):

```sh
VICTORY_PAD=4.5:A,6:A,7.5:A scripts/shell ./target/debug/victory-soak \
    --for 20 --stall 10 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/readme \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

| Metric | Measured |
|---|---|
| Images mapped, imports bound | 8 title DLLs + main exe, **1,186 HLE imports**, 0 missing |
| Console services up | `xgameruntime`, GameInput (+ scripted pad, `VICTORY_PAD`), XUser (offline local user), DirectStorage (`.rpf` streaming, **`PAGE_DESTINATION` reads into physical pages**), display (SDR), audio (XAPU/DSP) |
| Vulkan 1.4 in use | `hostImageCopy` (texture upload & readback), `maintenance5` (inline shader modules, `A8_UNORM` for DXGI 65), `maintenance6` (null index buffer), `pushDescriptor` (root parameters), `geometryShader` (rectangle lists). Enabled for later use: `dynamicRenderingLocalRead`, `indexTypeUint8`, `shaderSubgroupRotate`, `pipelineRobustness`, `vertexAttributeInstanceRateDivisor` |
| Frame graph (`--frame-dump`) | **3 render passes, 22 draws, 1 compute dispatch** per frame: offscreen 4K `R8G8B8A8_UNORM` + `D32_SFLOAT_S8_UINT` (`pass #0`: 1 full-screen draw; `pass #1`: 20 draws, 19 of them `draw_indexed` UI batches) composited onto the swapchain target (`pass #2 [PRESENTED]`: 1 full-screen draw) |
| How far the title gets | **Past the title screen** to the first-run settings carousel (**SUBTITLES**, page 1 of 4, `CONTINUE (A)` / `BACK (B)`), reached **5.2 s after the pad starts** in a single soak (8.2–8.75 s for each of 4 under `--parallel 4`). Without `VICTORY_PAD` it waits on the loading UI's press-to-continue prompt (`46,440` non-bg pixels). |
| Load time | Boot to the loading prompt (its UI shader `5983e7a1cb6cacb2` bound, from the first log line) **4.35 s**; settings screen **5.34 s** (5.21 s after the pad starts). DirectStorage boot batch (~4,100 reads, 130 MiB in, 262 MiB out) in **59 ms** (785 ms serial, `VICTORY_DSTORAGE_SERIAL=1`). The 450-frame 4K intro movie is skipped on Linux (`VICTORY_SKIP_MOVIE`). Shader containers come from a store kept between runs (18,663, 186 MiB) and are told apart by XXH3-128, so no title thread unpacks or BLAKE3-hashes one. What is left is the title's own work: one single-threaded loop (~1 s) and a real-time wait to the prompt (`scripts/perf-boot`) |
| Shader translation | `cargo xtask shaders --strict`: **109 files translated, 0 refused** over the whole title (224 GB read); 32 pipelines built in the boot, 0 refusals |
| Frames presented | **499 in 20 s** (`--min-frames 5: PASSED`), 20 screenshots written, 1 refused |
| Memory & stability | **4,243 MiB peak RSS**, **322 MiB peak VRAM** (this process, `nvidia-smi` per-process, peak at 6.2 s, 19 of 20 samples), 0 crashes, 0 lost devices; the GPU timeline freeze 0 of 72 runs on this tree (see What is next) |
| Validation | **0 VUIDs, 0 lost devices** (`--fail-on-vuid: PASSED`) |
| Picture | **SUBTITLES settings page**: diagonal purple gradient, heading, carousel arrows, page dots, help line, `CONTINUE (A)` / `BACK (B)` (`7,785,107` non-background pixels, 110 colours, `bbox (0,0)..(3839,2159)`) |

### The status picture

![SUBTITLES settings page: heading, arrows, page dots and CONTINUE (A) / BACK (B) render; the option value between the parentheses is empty and the help line drops letters](docs/status/first-run-settings.png)

*The last frame of `target/loop/readme` (the 4K frame scaled to 1280x720). What blocks now is **missing text**: the carousel's option value between `(` and `)` is empty, and the help line reads "More options a ailable in the Settings men ." -- the `v` and the `u` are not drawn. The heading, the arrows, the page dots and both button prompts render cleanly, so the font atlas is bound and most glyphs sample; some glyph quads, and the whole value string, do not reach the target.*

```text
overrides     VICTORY_PAD=4.5:A,6:A,7.5:A
ran           20.196s
rss           8 MiB at start, 4243 MiB at end, 4243 MiB peak
vram          322 MiB at end, 322 MiB peak (at 6.2s) · this process tree, 19 of 20 samples on the card
milestones    first draw yes · first capture frame 2 · first VUID never · 499 presented
picture       3840x2160 drawn: 110 colours (#915187ff 7%, #432b4fff 3%, #503359ff 2%) of 4096 sampled pixels
picture stats R[0..255] G[0..255] B[0..255] A[255..255] · 7785107 non-bg pixels (93.86%) bbox (0,0)..(3839,2159)
capture       --screenshot last: 20 written, 1 refused
frame dump    frame=499 shown=0x20003820800 passes=3 draws=22 dispatches=1
gate          --fail-on-vuid: PASSED (0 validation error line(s))
gate          --min-frames 5: PASSED (499 presented)
```

### What moved since the last Status

1. **The dev shell, evaluated once (`e6aeb74`)**: `scripts/shell <command>` sources the cached `nix print-dev-env` output (same `LD_LIBRARY_PATH`): 1.8 s → 0.05 s per soak, test or build.
2. **Shader containers kept between runs (`3d9a3f3`)**: what a boot unpacks from `shaders.rpf` (18,663 containers, 186 MiB) is written beside the native index and mapped by the next run. Boot to the prompt 4.32 → 4.23-4.26 s alone, **11.0 → 9.55 s** with 4 in parallel.
3. **XXH3-128 everywhere, BLAKE3 gone (`1183bdc`, `28b2d63`)**: shaders are told apart by XXH3-128 (~0.45 CPU-s of BLAKE3 left the title's threads), and every content hash goes through `victory_core::hash`. Shader names, the build ID (`4b1a9744c15d0a5c2630f542452b4f81`), patch-site hashes and the 44 names in code and docs were recomputed from the old values; the manifest, replay and pipeline-book formats were bumped; translations were re-keyed (the shader gate above re-translated the title).
4. **`--stop-on` matches through colour codes (`e17aa4c`)** and **a frozen GPU timeline ends a run (`ecf5070`)**: `--frozen-after 8` stops a run whose submission never completes as `stalled: GPU timeline frozen`, cut at 11.8 and 15.8 s instead of `--for 30` on the build that still froze.
5. **Asset policy (`01b559f`)**: status screenshots under `docs/status/` are allowed; the policy test, failing on 22 violations before, passes. **`scripts/perf-boot`** (`9a885db`) tables where a boot's CPU goes.

### What is next
- **Missing text on the settings screen**: the option value string and some glyphs of the help line (`v`, `u`) never reach the target while the rest of the line does -- the first thing the status picture shows wrong. `--frame-dump` lists the 19 `draw_indexed` UI batches of `pass #1` to start from.
- **GPU timeline freeze, hidden but not explained**: submission 82 (three full-screen draws, ~2.3 s into boot) sometimes never completes -- the kernel logs `NVRM: Xid 109, CTX SWITCH TIMEOUT` (a channel that never finished), and under `--parallel` every other run stalls 2-4 s behind it. In one hour, 4 in parallel: `3d9a3f3` 3 of 16, `1183bdc` 1 of 16, `HEAD` **0 of 72**. Ruled out: stale cached translations (old and new byte-identical), shader-name keys, the title's memory waits (all met), the prepared image. The rate fell as CPU work left the title's and the submission path's threads, so the race is likely hidden rather than fixed. If it returns, the soak now ends the run at `--frozen-after` (8 s) as `stalled: GPU timeline frozen` instead of burning `--for`.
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
