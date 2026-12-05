# Bloody

> Mirror: https://git.desu.re/desu/Bloody

**Bloody** runs the Xbox Series build of the title natively on Linux through Vulkan.

There is no CPU emulator and no virtual machine. The title's x86-64 machine code runs directly on the host CPU, its console D3D12, XDK, and Win32 imports land in a hand-written HLE layer (`crates/victory-hle`), its console shaders translate to SPIR-V (`crates/victory-spirv-emit`), and every draw and compute dispatch executes on Vulkan 1.4 (`crates/victory-gpu` and `crates/victory-vulkan`).

Bloody is a fork of [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — the crates keep the `victory-*` prefix — grown into a Linux-first native bring-up with a measurement-driven test harness (`victory-soak`), cross-platform Vulkan rendering, fast Rust crates in place of hand-rolled FFI, shader translation optimisations, and a controller-to-keyboard texture remapper (`victory-remap`).

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its report on this machine — **Intel Core i7-14700K** (20 cores, 28 threads), **31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Xbox Series build v1.0.2.1. Revision `2bc90ef` (2026-12-05) for the game-load run below.

**Where it stops: the game loads, streams its textures and draws its own
picture for 20 s; at ~38 s a single GPU submission never completes and the
driver reports Xid 31 (see below).** The first-run flow, the legal screens,
Settings, the loading key art and the game load all render; with a saved
profile the title goes on into the game load, streams its textures through
DirectStorage and presents the title's own frame at 3840x2160. The old BAR1
exhaustion and the GPU timeline freezes that followed it are gone, and so is
the black frame. It has not yet reached gameplay.

Game load (saved-profile copy, default pad, `--for 20 --max-rss 16384`, staging uploads + P4 image blocks + the Set 1 slot-mask fix, `target/loop/main-load-fix`):

| Metric | Measured |
|---|---|
| Frames presented | **6,243** in 20.6 s, still running at the cap |
| Picture | **3840x2160 drawn**: 2,185 colours of 4,096 sampled; **6,915,806 non-bg pixels (83.38%)**, bbox (0,146)..(3839,2159) |
| How it ends | **still running** at 20 s: no `GPU TIMELINE FROZEN`, no Xid, no kernel lines |
| BAR1 | **Fixed.** Uploads go through a 128 MiB staging ring into plain VRAM; P4 suballocates images in 256 MiB blocks. P4B: 256 x 4 MiB images cost 1.2 MiB of BAR1 (4 KiB/image) vs 1,024 MiB dedicated. No more `can't alloc VA space` |
| Textures | 32,936 staging uploads, 0 host copies; 22 pipelines built, 0 translation refusals, 0 readback timeouts |
| Memory | **11.4 GB peak RSS**, **12.1 GB VRAM** (this process) |
| Validation | 0 VUIDs; the dynamic color-write-mask VUID was fixed in `5c221bb` |

**A 60 s run does not get further.** With the same build, the saved-profile game load stops at ~38 s: the GPU never completes one submission and the device is lost (the last captured frame is black). Two suspects are ruled out: `VICTORY_SKIP_PIPELINES=682e3ecc7c05a276` still faults (39.1 s), and the fault address is nowhere near the resource heap (`0xF4700000..0xF6D00000`, 1,245,184 descriptors) or our device addresses (`0x53f0_40000`). The address in an Xid 31 line is a page index in its low dword — proved against the fault probe's own store, see AGENTS.md — so `0x1813f8_009262ff` is the page `0x9262ff`, the bytes at `0x9262ff000`: a title word used as a pointer. So the title has **not** passed the loading screen; the 20 s numbers above are where it is proven.

**Where the current investigation stands (2026-12-05).** Twelve more game loads this session put the stop at **Xid 109 `CTX SWITCH TIMEOUT`** after 6.5-6.8k presented frames, and five switches changed nothing: `VICTORY_PTR_CHECK=1` (its guard refuses 0 accesses), `VICTORY_ASYNC_PIPELINES=0`, `VICTORY_TEX_LAZY=0`, `VICTORY_LOOP_LIMIT=1024`, and reads inline (`VICTORY_DSTORAGE_SERIAL=1`, which presented the **most** frames of the session, 7,684). A stack dump taken during the stall shows the shape: the GPU and every job thread idle, and the title's own thread **inside our `read` of an event it created itself** — `handle 0x14ac`, an auto-reset event at count 0 that had been signalled 47 times (`VICTORY_WAIT_TRACE=1`). So the hunt is now for the producer of the 48th signal, not for a bad GPU address.

The black frame was a slot-index bug, not a black texture: the emitter masked the Set 1 texture slot with `& 255`, but Set 1 has 65,536 entries and the texture rings use slots 128 and up. The full-screen composite (`331104cb50a9654b`) sampled slot 319 and read slot 63 — a different texture. The mask is now `SAMPLED_COUNT - 1` (`2bc90ef`).

Boot (fresh data dir, `--for 20`, the README command below with `VICTORY_HOST_IMAGE_COPY` off, `target/loop/readme`): 871 HLE imports bound across 8 DLLs + exe, **4,528 frames in 20 s**, 0 VUIDs, 0 Xid, 0 NVRM kernel lines, 8.0 GB RSS, 7.8 GB VRAM. The frame was **blank (#00000000)**: with host image copy off, mapped textures (glyph cache, UI) are never refreshed (1,988 x "mapped texture's written rows did not reach its image ... no host image copy"), so host copy stays the default. The last boot with it on drew LEGAL NOTICES complete (7.94M non-bg px, [legal screen](docs/status/legal-screen.png)).

```sh
scripts/shell ./target/debug/victory-soak \
    --for 20 --stall 8 --screenshot last --frame-dump \
    --fail-on-vuid --min-frames 5 --out target/loop/readme \
    -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

### The status picture

![The game-load frame: the title's own picture, captured at 3840x2160 and shown at 960x540 to stay inside the asset policy's 640 KiB limit](docs/status/game-load.png)

*The last frame of `target/loop/main-load-fix` (saved-profile game load, 20.6 s, revision `2bc90ef`): **3840x2160, 2,185 colours, 6,915,806 non-bg pixels (83.38%)**. The full-screen composite (`331104cb50a9654b`) draws the title's own scene; the black frame was the Set 1 slot mask, not the texture path.*

### What moved since the last Status
1. **The black frame is fixed**: the composite was never sampling a black texture. The emitter masked the Set 1 slot with `& 255` while the texture rings use slots 128 and up, so the title's full-screen composite read a different texture. The mask is now `SAMPLED_COUNT - 1` (`2bc90ef`), and the game load draws 2,185 colours / 83.38% non-bg pixels at 3840x2160.
2. **The BAR1 wall is gone**: uploads now go through a mapped staging ring into plain VRAM, and P4 suballocates images in 256 MiB blocks. P4B measured BAR1 charged per memory object (4 KiB per image in blocks vs 4 MiB per image dedicated), and 3/3 saved-profile loads ran clean to 30 s where every host-copy run used to run BAR1 out at ~26k textures and freeze.
3. **Gates G4, G5 and G6 pass** (RTX 4090): descriptor-heap images without `VkImageView` objects (no remap table needed: the title's 341,410 high-water fits), BC block-texel views for GPU detile, and shared-memfd host-pointer imports. **P5(a) lazy textures is on by default** (`VICTORY_TEX_LAZY=0` for the inline path): with the slot mask fixed, 3/3 runs made 31,513-33,461 images off-thread with `stored_zero_address = 0` and no Xid.
4. **P0 of `PLAN.md`** (memory homes and stall-free textures): always-on counters in `report.json` (per-texture stage times, title memory by cache class, our reads of it, heap high-water), `VK_KHR_device_fault` reports, gate tests G1 (placed map of ReBAR memory, PASS) and G2 (unmap RESERVE, PASS).
5. **GPU safety**: `victory-soak gpu-check` reads this boot's kernel log and the strike ledger and reports what it finds; the in-run watch stops a child at the first card-level line. The boot-wide lock that refused every run after two faulting runs was removed on request (`11312f9`), and gate tests are opt-in; G3 (dma-buf alias of ReBAR) is disabled: it faulted the card.

### The tooling this session added

Switches the next GPU session gets, each with the CPU-side measurement or test
that proved it.

- **Shader names** (PLAN §24 R2): `victory shader-names [rpf] [hash...]` builds a
  hash -> name table beside the shader cache, and a run installs it on a thread
  of its own, so a frame dump or a refusal prints `5983e7a1cb6cacb2(PS_IntegrateEnvBRDF)`
  instead of bare digits. `cargo xtask shaders` prints its refusals a second time,
  by effect.
- **A clock worth diffing** (PLAN §24 R1): `VICTORY_PAD` takes `f120:A` beside
  `2.8:A`, and four HLE time readers that measured the host's clock (both wait
  families, `Sleep`, `user32`'s message time) now read the same virtual instant --
  without them a locked frame step was a half-measure.
- **An oracle** (PLAN §24 R5): `victory-isa-ref`, written from the ISA manual and
  never from the emitter. Writing it found three bugs in ops we translate.
- **Dumps and probes** (PLAN §24 R3, R4): the per-pass file plan, the format
  classes a NaN count means something for, and the report table are done and
  tested; the device readback is a named, unwired seam.
- **Our own overhead** (PLAN §16 P10): `VICTORY_ARENA_MAX` caps the glibc arenas
  that held 1.5 GiB, and every `std::sync::Mutex` behind an `into_inner` recovery
  is now `parking_lot`.
- **The shader gate, 21,513 -> 373 refusals of 26,503.** Two of them were not
  missing instructions: `victory-spirv`'s operand spill kept only the tail past
  eight operands (so `OpSwitch` lost its selector), and a barycentric operand was
  matched by the value in its register instead of the register. What is left is
  dominated by one `Gs` program whose user-data dwords name no binding
  (`docs/findings.md`).
- **Five measured CPU wins**: the SPIR-V module walk 55.3 -> 21.4 ns/module, soak
  admission 0.89 -> 0.01 ms per 200, a virtual reservation 2.59 us -> 119 ns, the
  soak's line reader 75.0 -> 65.4 ms per 200k lines, and the builder's per-instruction
  operand `Vec` 68.1 -> 66.3 us/module.
- **CPU-only groundwork, no card touched** (a fan-out of eight agents after the
  GPU guard's strikes were spent; every number below is a test count, not a
  frame): the reference interpreter gained the `v_pk_*` packed faces and the f16
  rules (`58` tests), lane width became the wave's rather than 32's with
  `docs/decisions/0009-wave64-lane-width.md` listing every site that assumed it
  (`74` ISA + `98` emit tests), `victory-vulkan` gained a 256 MiB block image
  allocator behind a seam, and the D3D12 depth-bias translation plus the
  comparison-sampler tables now exist as tested functions. Guest threads also
  start in the console's FP state (MXCSR `0x9FC0`) with `VICTORY_FP_STATE=1`
  reporting each distinct value.

The GPU half of the plan is unchanged: G4-G6 first, one at a time, behind
`victory-soak gpu-check`.


### Next: memory homes and stall-free textures

The present crawl and the BAR1 exhaustion came from one place, the texture path; the black frame turned out to be a slot-index bug in the emitter, fixed in `2bc90ef`. Today every streamed texture becomes a Vulkan image eagerly, inline on the title's own threads, with its own host import (~1.7 ms each, ~8.4k per load), its own `VkDeviceMemory` and its own BAR1 mapping, and the CPU detiles and uploads every texel, whether or not a draw ever samples it.

The idea behind the next phases: **the title already tells us where its memory belongs.** A console title marks each allocation cached, uncached or write-combined, and keeps GPU data (textures, meshes, constant uploads) in write-combined memory because CPU reads of it are slow there too. That is the same contract a PC's ReBAR VRAM has. So write-combined title memory will live **in VRAM, mapped at the title's own address**: the title writes straight into video memory, DirectStorage decompresses into it, the GPU reads it at full bandwidth, and RAM stops holding GPU data at all.

What the first measurements say (phase 0, done this week):
- **92 % of texture bytes** are in write-combined memory, so VRAM homing covers almost all of them.
- Placed maps work on this driver: memory placed below 2^40 is byte-exact CPU to GPU and back, CPU writes stream at 5.8–10.7 GB/s, and an unmapped range stays reserved (gates G1, G2).
- But CPU reads of that memory run at **52 MB/s**, and our own code reads ~13 GiB of it per load (descriptor parsing, detile, upload). Those readers have to go first, which sets the order below.

In order, starting now:
1. **Finish the gates**: `VK_EXT_descriptor_heap` (G4), BC block-texel views for GPU texture compression and detile (G5), host-pointer imports of shared memory (G6), one at a time and behind the new GPU guard.
2. **Image suballocation**: 256 MiB blocks instead of one allocation per image. If the driver then maps BAR1 per block, the BAR1 exhaustion and the freezes after it end here.
3. **Lazy textures**: worker threads make an image only when a draw samples it, and the GPU detiles straight into the final image. No title thread waits on the driver again; this targets the present crawl and the black frame.
4. **The descriptor heap as a Vulkan descriptor heap**: descriptor writes become plain byte writes (µs instead of up to 4 s per publish).
5. **Write-combined memory in VRAM**, then a VRAM budget with priorities and sparse binding for the largest textures, and **DirectStorage decoding on the GPU** (BCPack in a compute shader, straight into VRAM).

The target for all of it: presents keep pace with the title's submissions through the game load, no guest thread inside our code, and tens of imports per run instead of thousands.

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
