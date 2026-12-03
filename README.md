# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its report on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Xbox Series build v1.0.2.1. Revision `a6da596`.

Command — a plain run, nothing set. On Linux `VICTORY_PAD` defaults to A every 1.2 s from 2.8 s to 14.8 s (`DEFAULT_PAD` in `crates/victory-hle/src/modules/gameinput.rs`), which walks the first-run flow headlessly; `VICTORY_PAD=off` leaves the title at its prompt, and any other value is a script of its own (`4.5:A,6:B,7-8:DOWN`):

```sh
scripts/shell ./target/debug/victory-soak \
    --for 20 --stall 8 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/readme \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

| Metric | Measured |
|---|---|
| Images mapped, imports bound | 8 title DLLs + main exe, **871 HLE imports** bound across the 8 images (log `imports bound`), 0 missing |
| Console services up | `xgameruntime`, GameInput (+ scripted pad, `VICTORY_PAD`, on by default), XUser (offline local user), DirectStorage (`.rpf` streaming), display (SDR), audio (XAPU/DSP) |
| How far the title gets | Through the first-run flow to the **LEGAL NOTICES** screen (prompt → SUBTITLES → BRIGHTNESS → FINISH SETUP? → legal), where it stays: it never asks to start the game (see What is next) |
| Load time | Not re-measured this round; 2.39 s p50 boot to prompt at `be9c7f6` |
| Frame graph (`--frame-dump`) | **5 render passes, 39 draws, 1 compute dispatch** in the presented frame |
| Frames presented | **11,601 in 20 s** (uncapped; `--min-frames 5: PASSED`). Down from 16,121: the drop came with drawing the title's own blend for stream pipelines (`d100681`); not yet profiled |
| Determinism | `--repeat 6`: **6 of 6 final frames pixel-identical** (one SHA-256), 0 flat or black (was: body missing in 1 of 6, black frames in up to 4 of 6) |
| Memory & stability | **3,965 MiB peak RSS**, **335 MiB peak VRAM** (this process, peak at 10.2 s), 0 crashes, 0 lost devices |
| Validation | **0 VUIDs** (`--fail-on-vuid: PASSED`) |
| Picture | **LEGAL NOTICES drawn complete**: magenta-to-plum background, building illustration, menu (Copyright / Photosensitivity Health Warning / Next), COPYRIGHT panel with its full © text, `BACK (B)`; opaque everywhere (alpha 255) |

### The status picture

![LEGAL NOTICES drawn complete: gradient background, building, menu and the full copyright text; the title stops here](docs/status/legal-screen.png)

*The last frame of `target/loop/readme` (the 4K frame scaled to 1920x1080, alpha ignored as a display does). The screen itself is now right; **what blocks is that the title never leaves it**: no A press or time moves it on, only B (back to FINISH SETUP?).*

```text
overrides     none (plain run)
revision      a6da596f541c44623a501261288424a3a42d2613
ran           20.138s
rss           8 MiB at start, 3965 MiB at end, 3965 MiB peak
vram          335 MiB at end, 335 MiB peak (at 10.2s) · this process tree, 19 of 20 samples on the card
progress      871 imports bound, 0 tls callbacks, 4096 traced calls
milestones    first draw yes · first capture frame 10374 · first VUID never · 11601 presented
picture       3840x2160 drawn: 538 colours (#915187ff 5%, #4c2e55ff 3%, #3e264bff 2%) of 4096 sampled pixels
picture stats R[0..253] G[0..249] B[0..249] A[255..255] · 7941973 non-bg pixels (95.75%) bbox (0,0)..(3839,2159)
frame dump    frame=11671 passes=5 draws=39 dispatches=1
gate          --fail-on-vuid: PASSED (0 validation error line(s))
gate          --min-frames 5: PASSED (11601 presented)
```

### What moved since the last Status

1. **Background (`d100681`)**: a D3D12 pipeline *stream*'s blend and depth-stencil subobjects were never read on Linux, so those pipelines drew opaque; the legal screen's overlay wiped the background to transparent black. They are now translated into the console's register words and decoded as described pipelines are.
2. **Draw state per command list (`89bbd8c`)**: the bound pipeline, topology, stride, blend, depth and pass formats were process-wide, so one list re-bound another's pipeline (~3% of re-binds; every submission injected the recorder's latest bind). Now kept per list and dropped at `Reset`: the copyright body flake and the black frames are gone.
3. **Pass opens with the bind of that moment (`a6da596`)**: a pass re-inserted the list's *final* pipeline and vertex bind, so the cached-glyph draws (pixel `e075e00d08c6acfb`, stride 20) ran under the composite's pipeline (stride 24) and drew nothing -- the copyright body's lower-case letters. The state is now snapshotted at each pass open.
4. **`VICTORY_SKIP_PIPELINES` really skips (`e30131a`)**: topology, stride and queue re-binds had restored a skipped pipeline.
5. **Tools**: a readable `report.txt` (last output by shape, Xid of the run's own window), `shown.png`, picture diffs under `--diff`, per-run captures under `--repeat`, `--bisect-hidden`, `victory descriptions`, `VICTORY_FRAGMENT_TEST_ONLY`, per-draw binds and pipeline state in the frame dump, `VICTORY_SKIP_DRAW`.

### What is next
- **The game is never asked to start**: the front-end loop (`+0x21b7530`) leaves only when a start request (`+0x7134ab8` / `+0x7134ab0`) is set, and the only writer is a user-state event handler (`+0x2206150`) that saw one event, state 0, at 1.5 s, and nothing after. What feeds the title's user/profile state machine (XUser change callbacks the HLE never calls, a profile or save load) is the open question.
- **Frame rate**: 16,121 → 11,601 frames in 20 s since the stream blend change; profile before it grows.
- **Draw state edges**: a list with no pipeline of its own still inherits the previous list's (warned, counted); a pass with no recorded bind at its opening falls back to the list's final state. Giving such a list no pipeline (`9ea96a42`, reverted) left the legal screen's lower-left light panel black: something draws through the inherited state.
- **Render loop parked during loading**: it is the title's audio engine (`+0x1e95040`). Our `CoCreateInstance(MMDeviceEnumerator)` fails, and a worker then leaks the queue lock on its no-stream early-out (`+0x5267cfb`), so title-main's per-frame 100 ms wait times out (the `frame-sync` boot patch hides the cost). Needs an audio endpoint with `ISpatialAudioClient`; see the AGENTS.md row.
- **PC-grade UX (planned)**: a native video settings menu and the controller-to-keyboard texture remapper (`victory-remap`).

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
