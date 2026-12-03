# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its report on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Xbox Series build v1.0.2.1. Revision `3c55039`.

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
| Frames presented | **16,121 in 20 s** (uncapped; `--min-frames 5: PASSED`) |
| Memory & stability | **3,986 MiB peak RSS**, **335 MiB peak VRAM** (this process, peak at 10.2 s), 0 crashes, 0 lost devices |
| Validation | **0 VUIDs** (`--fail-on-vuid: PASSED`) |
| Picture | **LEGAL NOTICES** drawn whole: menu (Copyright / Photosensitivity Health Warning / Next), COPYRIGHT panel with its © text block, the purple building illustration, `BACK (B)`. The copyright body is missing most lower-case letters. |

### The status picture

![LEGAL NOTICES: menu text and the COPYRIGHT header draw in full; the copyright body below it is missing most lower-case letters](docs/status/legal-screen.png)

*The last frame of `target/loop/readme` (the 4K frame scaled to 1920x1080, alpha ignored as a display does). **What blocks here: the copyright body's lower-case letters.** "© 1997-2026 Rockstar Games..." reads "© 1997  2026 R  k t  G ...": `e`, `o`, `r`, `n`, `s`, `a`, `c`, `u`, `v` are not drawn while `T`, `h`, `i`, `t`, `d`, `g`, `k`, `p`, `y`, `l`, `f` are. The menu text on the left, from the same glyph cache, now draws in full. **The title never leaves this screen** either: only B (back) changes it.*

```text
overrides     none (plain run)
revision      3c550398b692c0a3968f0c9e08a3a1249aefc11b
ran           20.183s
rss           8 MiB at start, 3986 MiB at end, 3986 MiB peak
vram          335 MiB at end, 335 MiB peak (at 10.2s) · this process tree, 19 of 20 samples on the card
milestones    first draw yes · first capture frame 13110 · first VUID never · 16121 presented
picture       3840x2160 drawn: 188 colours (#00000000 5%, #4c2e55ff 3%, #00000010 2%) of 4096 sampled pixels
frame dump    frame=16212 passes=5 draws=39 dispatches=1
gate          --fail-on-vuid: PASSED (0 validation error line(s))
gate          --min-frames 5: PASSED (16121 presented)
```

### What moved since the last Status

1. **Passes load their targets (`7997f28`, `ab57f02`, `cd34a62`)**: a pass keeps what earlier passes drew instead of clearing from `UNDEFINED`, and title clears are recorded where the title made them. The legal screen's layers (background gradient, illustration, menu) now composite.
2. **Glyph cache written in place (`3f4b83d`)**: Scaleform rasterises new glyphs straight into its mapped 2048x2048 `A8` cache; the image was made once at first bind, so later glyphs never drew ("Photosensiti ity", "N t"). Once a frame the rows that changed are copied into the same image (`VICTORY_GLYPH_REFRESH=0`: off).
3. **The title's depth and stencil state (`3c55039`)**: `DB_DEPTH_CONTROL` / `DB_STENCIL_CONTROL` / `DB_STENCILREFMASK` are read from each pipeline description and built into the Vulkan pipeline, with a stencil attachment and `OMSetStencilRef`. Scaleform's stencil-masked panels (the COPYRIGHT body) draw; before, a fixed depth test rejected them.
4. **Tools**: revision bisects in the harness (`253aa3b`..`5e3ca0c`), frame-time percentiles on Linux (`2c05fad`).

### What is next
- **Copyright body glyphs**: the body text is missing most lower-case letters, although the menu text drawn from the same cache is now whole.
- **The game is never asked to start**: the front-end loop (`+0x21b7530`) leaves only when a start request (`+0x7134ab8` / `+0x7134ab0`) is set, and the only writer is a user-state event handler (`+0x2206150`) that saw one event, state 0, at 1.5 s, and nothing after. What feeds the title's user/profile state machine (XUser change callbacks the HLE never calls, a profile or save load) is the open question.
- **Render loop parked during loading**: the render thread's frame loop (`+0x1e95040`) waits on a lock another thread holds for the whole run; the `frame-sync` boot patch works around its cost.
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
