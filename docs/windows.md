# VIctory on Windows

Windows runs the same Vulkan 1.4 path as Linux: the title's D3D12.X is recorded and drawn through
`victory-gpu` / `victory-vulkan` (shaders translated to SPIR-V), with no host Direct3D 12. The host
D3D12 backend, its shader cache and its pipeline warm were deleted; what is Windows-specific is the
platform under the title's code (`victory-windows`: loader, SEH, probes, TLS, thread tuning) and the
host halves of memory, DirectStorage, devmem and the soak.

Related: `docs/windows-tuning.md` (process and thread tuning), `docs/windows-memory.md` (commit limit).

## Building

Requirements: Rust nightly (`rust-toolchain.toml` pulls it, with the `x86_64-pc-windows-msvc` target),
the MSVC build tools (VS 2022 Build Tools, "Desktop development with C++") and the Windows SDK.
The Vulkan loader and your GPU driver are needed to *run*, not to build.

Native, in a Developer PowerShell:

```powershell
cargo build --release -p victory -p victory-harness     # target\release\victory.exe, victory-soak.exe
cargo nextest run -p victory-core -p victory-windows    # CPU-only tests; GPU tests skip without a driver
```

Cross, from WSL (what the project's agents use; `~/.cache/victory/winsdk` holds a copy of the SDK and
MSVC headers/libs, see the header of `scripts/wincheck`):

```sh
scripts/wincheck check --workspace --all-targets        # type-check everything for Windows
scripts/wincheck build -p victory --release             # links target/x86_64-pc-windows-msvc/release/victory.exe
scripts/wincheck build -p victory-harness --release     # victory-soak.exe
scripts/wintest -p victory                              # build the tests for Windows, run them on the host (no GPU)
```

On a 15 GB WSL VM wrap cargo as `HEAVY_MAX=12G HEAVY_NEED=3G scripts/heavy <cmd>` with `CARGO_BUILD_JOBS=6`.
`scripts/wintest` hides the Vulkan driver from the Windows process on purpose; only the GPU runner
sets `WINTEST_GPU=1`.

## Running a title

Never run `victory run` bare (AGENTS.md): use `victory-soak`, which gives a verdict, a report, stack
dumps and the memory/VRAM guards.

```powershell
$env:VICTORY_DATA_DIR = 'D:\victory-data\run1'          # empty folder outside the repo, Windows path
.\target\release\victory-soak.exe --window --for 20 --stall 8 --max-rss 16384 `
    --out D:\victory-out\probe -- .\target\release\victory.exe run 'D:\Games\Title\game_scarlett_master.exe' --execute
```

`run` accepts the executable or its folder. Output goes to `--out` (`report.txt`, `report.json`,
`run-*.log`, with `--screenshot` the pictures). `--window` opens a real window; without it the child
gets `VICTORY_HEADLESS`.

Folders: cache and data resolve to `%LOCALAPPDATA%\victory\cache` and `...\data` (`victory_core::Config`);
`VICTORY_HOME=<dir>` moves both (`<dir>\cache`, `<dir>\data`); `VICTORY_CACHE_DIR` / `VICTORY_DATA_DIR`
override each one, any Windows path (drive letters and `\\?\` forms are fine). They may not be inside
a VIctory checkout (policy check). The Vulkan pipeline cache, `images\` (the patched title image,
~115 MB, written on the first run), `shaders\`, `native-index\`, the UI font/glyph overrides
(`%LOCALAPPDATA%\victory\fonts\ui.ttf`, `ui-glyphs\`) and `crashes.log` live under them.
`victory config` prints what was resolved; every `run` prints a `data` line first.

## What the startup log shows on Windows

One line each, so a run's log says what was applied:

| line | from |
|---|---|
| `tune ecoqos-process: ...`, timer resolution, `tune large-pages: ...` | `victory_windows::tune::init_process` (main.rs) |
| `the Rust heap arena: not used on Windows` | main.rs (the sparse mimalloc arena is Linux-only) |
| `tune role: TitleMain: prio 1, cpus P(n), ecoqos off` | the `title-main` thread (`victory-windows/src/windows.rs`) |
| `tune role: Present: ..., mmcss Games` | the window event-loop thread (`windowed::host`) |
| `tune role: Render: ..., mmcss Games` | the title thread that calls `Present`, on its first present |
| `tune role: ...` for Worker/Background/Audio | victory-hle's own pools (task queue, DirectStorage, XMA) |
| `watching the soak's stop event` | `victory-gpu` (`vk_cache_term`), when the pipeline cache starts |
| `probes         --break / --watch-write installed` | `run_host::install_probes` |
| `audio rows ...: not wired on this host` | `audio_ux.rs`, once |

Graceful stop: the soak creates a named manual-reset event (`VICTORY_SOAK_STOP_EVENT`) and sets it;
the child writes both pipeline caches (bounded to 2 s, skipped if the GPU is hung) and leaves with
`TerminateProcess`, exactly as SIGTERM does on Linux. Ctrl-Break, window close, logoff and shutdown take
the same path (`vk_cache_term.rs`). Ctrl-C stays a plain interrupt.

## Soak features: Windows-native vs Linux-only

Windows-native (same flags, a Windows implementation behind them; from the winharness/wingpu merges):

- Process tree in a **Job Object**: tree kill, kill-on-close, a hard commit ceiling at 150 % of `--max-rss`.
- Memory is the **working set** (`rss`) and a proportional working set (`pss`: private + shared pages divided
  by their share count; **not Linux PSS**, ShareCount saturates at 7). `report.txt` prints a `memory` note
  saying so. `--max-rss` / `--max-pss` judge this figure; the `footprint` section uses `VirtualQuery` +
  `QueryWorkingSetEx` instead of smaps.
- Per-thread CPU via Toolhelp + `GetThreadTimes` (thread names from `SetThreadDescription`: threads must be
  created with `Builder::name`), stalls classified from that.
- Stack dumps on stall / `--stacks-at`: a SuspendThread / `GetThreadContext` / stack-scan sampler (the
  ptrace stand-in). `--profile-threads` rides on the same sampler.
- GPU trouble: `nvlddmkm` / TDR events from the System event log replace `journalctl -k | rg NVRM`.
- `--break` (int3 probes) and `--watch-write` (Dr0-3 hardware watchpoints) via `victory_windows::{probes,watchpoints}`.
- `--window`, `--screenshot`, `--capture`, `--frame-dump`, `--ab-live`, `--warm-from`/`--warm-auto`
  (the warm is the Vulkan one on every host), `--validate` (needs the Khronos layer installed), `--vs`.
- Pipeline-cache lock: `LockFileEx` (Linux: flock). Memory pressure: commit headroom + the low-memory
  resource notification. `VICTORY_PHYS_IMPORT` chunk imports use section views + `VK_EXT_external_memory_host`;
  `VICTORY_DEVMEM` uses `WaitOnAddress`, `VirtualProtect` and `GetWriteWatch` (the devtrap hook registers itself).

Linux-only or different:

- `scripts/*` (`heavy`, `gpu`, `shell`, `gate.sh`) are bash + systemd + flock. On Windows there is no
  24 GB slice and no cross-worktree GPU lock: check free RAM yourself and run one GPU job at a time.
  Windows memory troubleshooting is `docs/windows-memory.md`.
- `ptrace`-based `--profile-threads` overhead figures, `/proc` smaps classes (`--idle-probe`'s
  anon/glibc/mimalloc split), cgroup stats: no equivalent; the fields are blank or labelled.
- The sparse Rust heap arena, glibc arena/`malloc_trim` tuning (`VICTORY_ARENA_MAX`): glibc concepts.
  mimalloc's purge hook still works.
- `VICTORY_UI_FONT_CAPTURE` (the stream tee) and the Linux audio mixer controls (device, volume, mute,
  latency rows in the settings menu): not wired; Windows audio leaves through WASAPI's default device.
- `VICTORY_NO_ASLR` (`personality`): the Windows loader maps the image where it can; the preferred base is
  tried first.
- Wine/Proton: not a target of this path (it has its own doc, `docs/linux-proton.md`).

## Defaults that differ from Linux

- HLE host policy: Windows passes imports the runtime does not serve through to the real system DLLs
  (`--strict` turns that off); Linux has none and takes every other DLL from the title's folder.
- Image: Windows maps a patched copy it writes to `<cache>\images` through the OS loader (debuggers and crash
  dumps see a real module); Linux maps the file itself and caches its hash. Both apply the known build's code
  patches and `VICTORY_TITLE_PATCH`.
- Crash handler: vectored/SEH report in `crashes.log` beside the title's `temp` folder (Linux: SIGSEGV
  handler, file under `<data>\00000000`). `use_console_timers` (timer resolution 1 ms, no EcoQoS) is applied
  on Windows at the crash-handler step.
- `Sleep`/`SleepEx` go through `tune::precise_sleep`; `Role::*` priorities and P/E-core CPU sets apply
  (hybrid CPUs only; `VICTORY_THREAD_ROLES=0`, `VICTORY_PIN_CORES=0` opt out).
- Late `LoadLibrary` of title DLLs (the upscaler behind its FidelityFX loader) is mapped, bound and run under
  an emulated loader lock (`run_late.rs`); Linux has no equivalent.
- Not carried over from the old D3D12-host `run`: Streamline/DLSS startup, the 1440p/"native" image patches
  (`native_1440p.rs`, `pc_graphics.rs` are compiled but not applied on either host), `save_share`.
  DLSS/frame generation, if wanted, is `victory-gpu`'s NGX path.
- Title threads are created by the title with native `CreateThread`. They get no `Role::Worker` from us:
  the plan for Worker is "normal priority, any core, no EcoQoS change", i.e. what Windows already does,
  and the only hook (`DLL_THREAD_ATTACH` in `victory-windows/src/threads.rs`) runs under the loader lock
  before the thread's own state is set up, where allocating or formatting for a log line is not safe.
