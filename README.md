# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its report on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Xbox Series build v1.0.2.1.

Command — a plain run, nothing set. On Linux `VICTORY_PAD` now defaults to A every 1.2 s from 2.8 s to 14.8 s (`DEFAULT_PAD` in `crates/victory-hle/src/modules/gameinput.rs`), which walks the first-run flow headlessly; `VICTORY_PAD=off` leaves the title at its prompt, and any other value is a script of its own (`4.5:A,6:B,7-8:DOWN`):

```sh
scripts/shell ./target/debug/victory-soak \
    --for 20 --stall 8 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/readme \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

| Metric | Measured |
|---|---|
| Images mapped, imports bound | 8 title DLLs + main exe, **1,186 HLE imports**, 0 missing |
| Console services up | `xgameruntime`, GameInput (+ scripted pad, `VICTORY_PAD`, on by default), XUser (offline local user), DirectStorage (`.rpf` streaming, `PAGE_DESTINATION` reads into physical pages), display (SDR), audio (XAPU/DSP) |
| How far the title gets | **Through the whole first-run flow** to the legal screen: press-to-continue prompt → SUBTITLES carousel (A 1–3) → BRIGHTNESS (A 4) → FINISH SETUP? (A 5) → **© legal screen** (A 6, 8.8 s after input starts). It stays there: the screen takes only B (back to FINISH SETUP?), and the game is never asked to start (see What is next). |
| Load time | Boot to the prompt (its UI shader `5983e7a1cb6cacb2` bound): **2.39 s** p50 / 2.39 s p95 (`--repeat 5`; 3.91 / 4.38 s with `VICTORY_BOOT_PATCHES=0`); **4.68 s** p50 / 4.95 s p95 with 4 in parallel (was 9.55 s). DirectStorage: 16,384 reads by 4.5 s, 409 MiB in, 761 MiB out, 0 failed. The 4K intro movie is skipped on Linux (`VICTORY_SKIP_MOVIE`). |
| Boot patches | Three hash-checked patches of the title's own slow steps (`crates/victory-loader/src/boot_patches.rs`, `VICTORY_BOOT_PATCHES=0` for none): its O(N² M²) page-overlap pass answered from an index (0.85 s → ~0; 642 of 642 lists equal to the title's, `VICTORY_BOOT_PATCH_CHECK=1`), its 100 ms per-frame wait for a parked render-side consumer, and its 33 ms loading-loop sleep |
| Frame graph (`--frame-dump`) | **5 render passes, 39 draws, 1 compute dispatch** in the presented frame |
| Frames presented | **16,310 in 20 s** (uncapped; `--min-frames 5: PASSED`) |
| Memory & stability | **3,935 MiB peak RSS**, **335 MiB peak VRAM** (this process, peak at 10.3 s), 0 crashes, 0 lost devices |
| Validation | **0 VUIDs** (`--fail-on-vuid: PASSED`) |
| Picture | **Legal screen**: © text block on black and `BACK (B)` (`71,449` non-background pixels, 18 colours, `bbox (1988,512)..(3759,2101)`) |

### The status picture

![Legal screen: the copyright text block renders with most lower-case letters missing; only BACK (B) is offered and the title never moves on](docs/status/legal-screen.png)

*The last frame of `target/loop/readme` (the 4K frame scaled to 1920x1080). Two things block here. **The title never leaves this screen**: no A press, no time, nothing but B (back to FINISH SETUP?) changes it. **Missing glyphs**: "© 1997-2026 Rockstar Games..." reads "© 1997 2026 R k t G ..." -- `e`, `o`, `r`, `n`, `s`, `a`, `c`, `u`, `v` and others are not drawn while `T`, `h`, `i`, `t`, `d`, `g`, `k`, `p`, `y`, `l`, `f` are, the same defect as on the settings pages (BRIGHTNESS: "Adj st the  al e  ntil...").*

```text
overrides     none (plain run)
ran           20.147s
rss           8 MiB at start, 3935 MiB at end, 3935 MiB peak
vram          335 MiB at end, 335 MiB peak (at 10.3s) · this process tree, 19 of 20 samples on the card
milestones    first draw yes · first capture frame 13517 · first VUID never · 16310 presented
picture       3840x2160 drawn: 18 colours (#000000ff 99%, #e6e6e6ff 0%, #2e2e2eff 0%) of 4096 sampled pixels
picture stats R[0..249] G[0..249] B[0..249] A[255..255] · 71449 non-bg pixels (0.86%) bbox (1988,512)..(3759,2101)
frame dump    frame=16377 passes=5 draws=39 dispatches=1
gate          --fail-on-vuid: PASSED (0 validation error line(s))
gate          --min-frames 5: PASSED (16310 presented)
```

### What moved since the last Status

1. **Uncapped frame rate and the 16 MiB seam (`d62f6c2`)**: the title's ring buffer crossing a 16 MiB host-import chunk hung the card (Xid 109) at uncapped rates; 64 MiB chunks, and no cap by default.
2. **Boot host work (`7ba8534`, `d401862`)**: guest threads pinned to P-cores, zero-allocation CRT number parsing and physical-page remaps, less trace and PSO overhead.
3. **Boot patches (`737f1fa`)**: prompt **3.91 → 2.39 s**. The "1.24 s idle splash timer" was not a timer (`--speed 8` left it at 1.17 s): title-main waited 100 ms each frame for a render-side consumer parked during loading, so its loop ran at 7.5 Hz for the whole run.
4. **Past the settings carousel**: the default pad script walks SUBTITLES, BRIGHTNESS and FINISH SETUP? to the legal screen (was: SUBTITLES page 1).
5. **Tools**: `victory inspect --xrefs` also scans leaf code `.pdata` does not list (`5980ec8`), and `--xrefs disp:<hex>` finds an object field (`[rsi+0x3ced0]`); every `--break` hit is in `<out>/run-*.log.probes` with time and thread; `VICTORY_TRACE_CALLS=dll:<part>,...` traces only those DLLs' imports.

### What is next
- **The game is never asked to start**: the front-end loop (`+0x21b7530`) leaves only when a start request (`+0x7134ab8` / `+0x7134ab0`) is set, and the only writer is a user-state event handler (`+0x2206150`) that saw one event, state 0, at 1.5 s, and nothing after. After the prompt the title makes no runtime-API calls at all but networking-hint polls, so the missing step is the title's own user/profile state machine not advancing past state 0 -- what feeds it (the XUser change callbacks the HLE never calls, a profile or save load) is the next question.
- **Missing glyphs**: many lower-case letters never reach the target on every text screen, while the rest of each line does.
- **Render loop parked during loading**: the render thread's frame loop (`+0x1e95040`) waits on a lock another thread holds for the whole run; the `frame-sync` boot patch stops title-main from paying 100 ms a frame for it, but who holds it, and whether a console does the same, is open.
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
