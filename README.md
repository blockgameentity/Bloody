# Bloody: the title running on Linux, through Vulkan
In case the repo gets taken down: https://git.desu.re/desu/Bloody

**Bloody** is a fork of
[VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) — that is
where it comes from, and the crates keep the name — but the project is Bloody,
and it has grown into something else: **the Xbox Series build of the title is
executed on Linux**, with the console's D3D12, XDK and Win32 surface replaced by
a hand-written layer that maps every call onto Vulkan and the host's own
libraries. No emulator, no box: the title's own machine code runs on this CPU,
and its console API calls land in `crates/victory-hle`.

It is a bring-up in progress. It boots, presents frames, and then stops in the
title's own wait — see [Status](#status), which is the part of this file that
changes.

## What is done

- the test harness: `victory-soak` runs many scenarios, bounds each one, and
  drives the performance loop that has produced everything else here (the
  `perf-loop` plugin is built on it);
- Vulkan, cross-platform — tested on Linux only so far;
- dependencies swapped out for fast Cargo crates instead of hand-rolled FFI and
  slow crates;
- shader pre-compiler optimisations;
- a keyboard remapper that swaps controller textures out for keyboard textures
  (written, not yet tested);
- and much more to come — not least a README that is more than notes.

## Planned

- inject code into the title, so it can have a real-looking video settings menu
  and the port feels like a PC port.

---

## Status

Measured, not assumed: every number below comes from `victory-soak` and its
`report.json` on this machine — **Intel Core i7-14700K** (20 cores, 28 threads),
**31 GB RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Vulkan
1.4.357, the title's Xbox Series build v1.0.2.1. Where a number is unmeasured it
is not in the table.

| | |
|---|---|
| Images mapped, imports bound | 8 title DLLs + the exe, **1186 HLE imports**, 0 missing |
| Console services up | `xgameruntime`, GameInput, XUser (offline local user), dstorage (`.rpf` streaming), display (SDR), audio (XAPU/DSP) |
| Rendering passes | **80 opened** on the title's own render targets |
| Draws issued | **588 draws issued** in a 20 s run, 3 of the first 3 taken |
| Frames presented | **19 in a 20 s run**, until `--for` ends it |
| Screenshot | **`current.png`, 166 KB**, written by `--screenshot` from the title's own colour target |
| Validation | **0 VUIDs, 0 lost devices** under the Khronos layer |
| Where it stops | nowhere: it runs until the soak's clock ends it (`stopped: ran past --for`), 3.2 GB RSS, 16.5 s CPU of 20 s |
| Crashes | **none** in the current runs |

### The status picture

![the title's last presented frame, read back from its own render target](./current.png)

**`current.png` is a presented frame of a 20 s soak, and it is black**, and the
harness now says so in words rather than leaving it to a reader:

```
picture       3840x2160 blank (every sampled pixel is black): 1 of 4096 sampled pixels, common #000000ff
milestones    first draw yes · first capture frame 2 · first VUID never · 19 presented
```

That line is the whole of this section's work: a frame is decoded and sampled on
a 64×64 grid, so "the picture is blank" is a number in the report and an
`--assert-picture not-blank` gate a run can fail.

### What is proven sound, by its own experiment

Three switches bracket the remaining fault, and each is a run:

| probe | result | what it proves |
|---|---|---|
| `VICTORY_CLEAR_TEST=1,0,0,1` | `common #ff0000ff` | the pass opens, the attachments transition, the copy runs, the readback reads the image it names |
| position program in `report.txt` | `(x, y, z, 1.0)` from `(-1, 1, 0)`, `offen=true` | the vertex shader fetches per-vertex bytes and computes a real clip position |
| `VICTORY_FRAGMENT_TEST=0,1,0,1` | `common #000000ff` | the fragment never reaches the target — the pixel shader's arithmetic is not what is wrong |
| `VICTORY_DEPTH_TEST=off` | unchanged | the depth compare is not what rejects it |
| viewport / scissor / topology | `0,0,3840x2160`, `0,0,3840x2160`, `TRIANGLE_LIST` | every state the title or the pass states is correct |
| `VICTORY_SPIRV_DUMP=…` + `spirv-val` | clean, `OpStore %30 %70` | the emitted pixel shader validates and writes its output |

**What that leaves, fixed or not fixed today:** nothing in the title's numbers,
nothing in the pass's state, nothing in the shaders' text. The vertex module
declared `gl_VertexIndex` and never loaded it, so every vertex of a draw
computed one address; it is now seeded into `v0` (the console's own vertex
index). That seed then broke three vertex modules outright — the registers it
first named were declared *after* the seed's own stores, which is
`spirv-val`'s "all `OpVariable` instructions in a function must be the first
instructions in the first block" — so `no Vulkan pipeline for a title pipeline`
was reported six times over three modules, and every draw ran a module that
was not the one it asked for. The declaration point now precedes the seed: the
same 20 s soak reports **no translation refusal at all**, on modules that read
`v0` through `OpLoad %uint %gl_VertexIndex` → `OpBitcast` → the `OpIMul` that
builds `S4 + S5 * vertexIndex` (`target/loop/fix1` vs `target/loop/spv-check`).
The frame is still blank,
so at least one more defect sits between the vertex fetch and the target, and
the report's `picture`/`milestones`/`words` lines are what will show it.

What does not, yet:

- **the picture is still one flat colour**: every candidate named above is
  disproved by its own measurement, and the remaining one is inside the draw the
  command tail prints (`begin_target bind_pipeline bind_descriptor_sets
  bind_vertex_buffers draw(3x1)`), not in any number the title states;
- **the title presents 19 frames and then loads**; the parked threads are the
  load, not a hang;
- **`image_sample` is translated now**, but the pixels that would paint come
  through draws that do not cover anything.

### What this instrument now holds

The harness gained, in this tree, the things a bring-up needs to be argued with:
`picture` (a decoded frame and its blankness), `device lost` and a `BLIND`
verdict, `message classes` (the WARN/ERROR tail collapsed to shapes with
counts), `--assert-picture` / `--fail-on-vuid` / `--min-frames` as gates a run
can fail, `--diff <report.json>` for the before/after a commit message needs,
`--screenshot first-drawn` and `last` for frames nobody can number in advance,
and — on the child's side — the commands in flight when the card goes away, with
the handles each draw reads through. `AGENTS.md` documents all of it, including
the bisect switches and which of them have already been ruled out.

## How it is put together

| Crate | What it is |
|---|---|
| `victory-loader` | maps the title's PE images, TLS, SEH, threads, and answers `dll!symbol` lookups |
| `victory-hle` | the console API: D3D12, XDK (`xgameruntime`), Win32, dstorage, XUser, Bink, audio, input |
| `victory-vulkan` | the Vulkan side: instance, device, queues, recording, pipelines, memory |
| `victory-gpu` | the D3D12 *objects* a title talks to, mapped onto `victory-vulkan` |
| `victory-shader` | translates the console's DXBC/DXIL to SPIR-V |
| `victory-harness` | `victory-soak`, the instrument this project is measured with |
| `apps/victory` | the binary: `run`, `inspect`, `play`, `config`, `census` |

The shape is deliberate: **the internal crates are platform-independent** and a
host-specific thing lives in `victory-linux` or `victory-windows`. The graphics
stack is Vulkan everywhere, on both hosts.

## The instrument: `victory-soak`

Bring-up is a search, and this is the thing that does the searching. It runs a
program with no window, bounds it in wall-clock time, RSS and VRAM, samples
CPU/disk/RSS, and when the run ends it writes a report that says what happened
rather than an exit code that says something happened:

```sh
nix develop --impure --command ./target/debug/victory-soak \
    --for 20 --stall 5 --max-rss 24000 --out target/loop/boot \
    --vram 1024 -- ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

| Flag | What it is for |
|---|---|
| `--for S`, `--stall S` | how long to run, and how long a silence is a stall |
| `--max-rss MiB`, `--vram MiB` | ceilings: a run past one is killed, not left to swap |
| `--speed N` | the title's own clock, N times faster (streamers, timers, `Sleep`) — see below |
| `--skip-movie all\|1` | skip the title's Bink *movies* (the decoder stays loaded); `all` is the default |
| `--break RVA[:n]`, `--hle-ret X=hex`, `--patch RVA:old:new` | live probes, return-value overrides and code patches, with no rebuild |
| `--repeat N --parallel N --baseline DIR` | N runs at once, with a fault-site diff against the last batch |
| `--stop-on TEXT` | pass the moment a milestone line appears |
| `--disasm`, `--no-disasm` | auto-disassemble the fault or stall site |

A report is a verdict (`ran` / `faulted` / `stalled` / `passed`), the fault site
with its call frames, the last traced HLE calls with their arguments, the stall
stacks, RSS and CPU against time, and the last output lines. **A run never
hangs**: every wait in it is bounded, including the reap of a child that died.

### `--speed N`: the title's clock, not the CPU

A soak's unit is a title state, and the title reaches those on its own clock —
a streamer's budget, an animation's frame, a timeout. `--speed 8` multiplies
that one monotonic clock (`QueryPerformanceCounter`, `GetTickCount64`) and
divides `Sleep` by the same factor, so minute twenty of gameplay arrives in
minute two and a half. Nothing about the host gets faster: a
`WaitForSingleObject` timeout still expires in real time, and GPU work still
takes as long as the GPU takes.

```sh
victory-soak --speed 8 --for 120 -- ./target/debug/victory run title.exe --execute
```

## Running it

Everything runs inside the Nix dev shell, because the Vulkan loader and the
NVIDIA ICD are only on its path:

```sh
nix develop --impure --command cargo build -p victory
nix develop --impure --command ./target/debug/victory run /path/to/game_scarlett_master.exe --execute
```

`victory inspect <exe> --disasm rva:len`, `--xrefs rva` and `--find-string text`
read an image without running it — the reverse-engineering half of the work.

```sh
nix develop --impure --command cargo nextest run -p victory-hle
nix develop --impure --command cargo xtask shaders --strict
bash scripts/gate.sh          # line cap + cargo check --workspace
```

The Windows path the fork came from is still here and still builds:
`scripts\play-nvidia.ps1`, `Get-NVIDIA-DLSS.cmd`, the F1 menu, DLSS and frame
generation through NVIDIA Streamline. It is not what this tree is being
developed against.

### Reporting a problem

Attach **both** logs from the run that went wrong, or the report `victory-soak`
wrote (`report.txt` and `report.json`). Without them the diagnosis is a guess:

1. the run's own output, which the harness keeps in `<out>/report.txt`;
2. `<out>/calls-*.txt` — the last 4096 HLE calls, with their arguments.

Also say the GPU, the driver version and the CPU: `nvidia-smi` and `lscpu` print
all three, and a bring-up's result is a fact about a machine.

## Contributing, and what this project asks of a change

`AGENTS.md` is the contract, and its rules are all the same rule:

1. **Prove it.** A change is kept when a number moves in a report — the frame
   the boot reaches, a fault site gone, a stall reason changed.
2. **Commit when the number moves**, not at the end of a session, with the
   measurement in the message.
3. **Every tenth local commit, rewrite this file's [Status](#status) and push.**
   A README that lags the tree is a README that lies about how far the project
   gets, and that is the one thing a bring-up cannot afford.
4. **Run everything in the Nix shell**, never outside it: outside, there is no
   Vulkan device at all and every symptom is a lie.
5. **Fan out** to subagents for big independent jobs, and fix the stalling
   things first: a hang costs a session, and a session is what the work is
   made of.

## Credits and licence

Bloody's ancestry is the VIctory ecosystem, and the tree carries
[readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound) as its
Windows base; both are GPL-3.0-or-later, as is this. The title, its files and
NVIDIA's SDKs are not here and never will be: this repository contains no game
data and no NVIDIA binaries.
