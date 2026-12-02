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
`report.json` on this machine — **Intel Core i7-14700K** (28 threads), **32 GB
RAM**, **GeForce RTX 4090** (24 GB), NVIDIA driver 620.73.04, Vulkan 1.4.363,
the title's Xbox Series build v1.0.2.1. Where a number is unmeasured it is not
in the table.


| | |
|---|---|
| Images mapped, imports bound | 8 title DLLs + the exe, **1186 HLE imports**, 0 missing |
| Console services up | `xgameruntime`, GameInput, XUser (offline local user), dstorage (`.rpf` streaming), display (SDR), audio (XAPU/DSP) |
| Host pipelines | **60 bound** in a 12 s run, made from the title's own shaders; 3 translated on the first frame, up from 0 |
| Rendering passes | **90 opened** on the title's own render targets, each transitioned per pass |
| Frames presented | **160 in a 12 s run**, until `--for` ends it |
| Screenshot | **`current.png`, 166 KB**, written by `--screenshot` from the title's own colour target |
| Where it stops | nowhere: it runs until the soak's clock ends it (`stopped: ran past --for`), 2.9 GB RSS, 9.5 s CPU of 12 s |
| Crashes | **none** in the current runs |

### The status picture

![the title's last presented frame, read back from its own render target](./current.png)

**`current.png` is a presented frame of a 12 s soak, and it is black.** The
readback is not at fault -- measured, a single capture completes with the
device healthy before and after, and writes a correct PNG of the title's own
colour target. The frame is black because it carries **no issued draw**
(`drawn=0`): the pixel shaders that would paint it sample a texture, the
emitter refuses `image_sample`, so their pipelines are never made and
`can_draw` gates the draws away.

Measured A/B on the same soak: with `--screenshot` the title presents 160
frames, without it 2. Capturing is not what breaks the run; it is what gives
the title enough wall time to keep presenting.

What the frame line does show working: **90 rendering passes opened** on the
title's own targets and **60 title pipelines bound**, over 160 presented
frames. Those are real; the picture is empty because the draws behind them
are not.

What does not, yet:

- **`Offscreen` draws are still refused** (`vkCmdDraw-None-08600` and
  `-08914` under validation): the pipeline and its pass still disagree about
  one attachment, and the vertex shader declares an `Input` location the
  pipeline has no vertex input state for;
- **`image_sample` has no translation**, so every shader that samples a
  texture is refused by name;
- **the title stops presenting after its first frames** and spends the rest of
  a soak loading; the 33 parked threads are the load, not a hang.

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
