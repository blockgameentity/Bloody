# Windows tuning

Windows-host equivalents of what Linux gets from the kernel or from our Linux-only code.
Code: `crates/victory-windows/src/tune/` (process/thread tuning, one `Status` line each) and
`crates/victory-core/src/{winhost,topology,compile_boost,compile_boost_win}.rs` (CPU topology,
E-core pinning, compile governor). Nothing here pins or trims the title's memory
(AGENTS.md memory rule): `SetProcessWorkingSetSizeEx` is deliberately never used.

## Switches

| piece | switch | default | Linux counterpart | report line it should move |
|---|---|---|---|---|
| EcoQoS off, process (`tune::process_throttling_off`) | `VICTORY_POWER_THROTTLE_OFF` | on | none (no EcoQoS) | `perf` fps p50 / 1% low of an occluded or unfocused `--window` run; log `tune ecoqos-process: ok` |
| EcoQoS off, thread (`thread_throttling_off`, also done by `apply_role` for TitleMain/Render/Present/Audio) | same | on | none | busy-thread ms/frame in `perf` |
| `precise_sleep(Duration)` (high-resolution waitable timer + 400 us spin tail) | `VICTORY_PRECISE_SLEEP` | on | `clock_nanosleep` | frame-time p99/max in the `window` section; `GuestWait` stage counter |
| `timeBeginPeriod(1)` guard (`init_process`) | `VICTORY_TIMER_RESOLUTION=auto\|1\|0` | `auto`: only if no high-resolution timer exists (Windows < 10 1803) | none | same as above |
| MMCSS "Games" guard (`enter_mmcss`, used by `Role::Render`/`Present`) | `VICTORY_MMCSS` | on | nice/`SCHED_*` | frame-time p99, `perf` per-thread ms/frame of `guest-*` render thread |
| Thread roles (`apply_role`): priority, CPU sets, name | `VICTORY_THREAD_ROLES` (placement also `VICTORY_PIN_CORES=0`) | on | `topology::pin_background_worker`, `tune::preferred_cpus` | `perf` busy threads; compile/dstorage on E-cores |
| E-core pinning of workers (`victory_core::topology`) | `VICTORY_PIN_CORES=0` opts out | on | the Linux code, same switch | unchanged |
| Compile governor (`VICTORY_COMPILE_CORES=auto\|e\|shared`) | same as Linux | `auto` | `compile_boost` | log `compile workers spread over every core`; `warm`/first-lit seconds |
| Large-page probe (`tune::large_pages`) | `VICTORY_LARGE_PAGE_PROBE` | on, report only | THP | log `tune large-pages: ...`; nothing is allocated |

Roles (`tune::role::plan`): TitleMain, Render, Present = above-normal priority, P-cores, EcoQoS off
(Render/Present also MMCSS "Games"); Audio = above-normal, any core; Worker = normal, scheduler's
choice; Background = below-normal, E-cores (the Win32 stand-in for nice +10).

Placement uses `SetThreadSelectedCpuSets` (CPU sets), a hint the scheduler may widen, never a hard affinity
mask. P/E split comes from `GetSystemCpuSetInformation` `EfficiencyClass` (highest class = P; a single
class means homogeneous: no E-cores, nothing is pinned). On the 14700K: 16 P logical + 12 E.
The compile governor reads CPU time of threads named `guest-*`/`title-*` (Toolhelp walk +
`GetThreadTimes`, every 500 ms), so threads must be created with `Builder::name` (std sets the
thread description on Windows).

Fallbacks: no hybrid CPU / no CPU-set API answer = the placement parts do nothing and priority,
name, MMCSS still apply; no high-resolution timer = `std::thread::sleep` plus `timeBeginPeriod(1)`;
MMCSS refused = the status says so and the thread runs unboosted. No Windows piece is
NVIDIA-specific, and none is needed to be correct, only to be steady.

## Where to wire it (follow-up agents)

Line numbers at this branch:

- `apps/victory/src/main.rs:505` (next to `limit_arenas`): `victory_windows::tune::init_process()`, keep the returned
  `TimerResolution` guard alive for `main`; log the statuses (it already `tracing::info!`s them).
- `crates/victory-windows/src/windows.rs:396-397` (`spawn_main`, the `title-main` thread, first line of the closure):
  `let _role = tune::apply_role(Role::TitleMain, None);` (the thread is already named).
- `crates/victory-hle/src/linux/w32_thread.rs:162-163` and its Windows counterpart (guest worker threads, `guest-N`): `Role::Worker`; the
  thread that records/submits command lists (`victory-gpu/src/record*`, the lane that calls `queue_submit`): `Role::Render`.
- The presenter: `apps/victory/src/windowed.rs:72` (`present`) runs on the title's thread; the swapchain/blit
  thread, wherever it ends up, gets `Role::Present`. Keep the returned `Applied` for the thread's life (it holds the MMCSS registration).
- Sleep HLE: `crates/victory-hle/src/linux/w32_base.rs:378-393` (`Sleep`) and its Windows twin: replace
  both `std::thread::sleep` calls by `victory_windows::tune::precise_sleep(...)`. Also the frame pacer in
  `victory-core/src/frame_clock.rs` if it sleeps.
- Background workers: already covered, because `victory_core::topology::pin_background_worker` and
  `pin_compile_worker` now have Windows halves: `victory-gpu/src/pipeline/async_make.rs:555`,
  `bg_precompile.rs:129,174`, `boot_warm.rs:297`, `list/tex_lazy.rs:453`, `phys/prewarm.rs:230`. DirectStorage
  workers (`victory-hle/src/modules/dstorage.rs:781`, `:1193`) should call `apply_role(Role::Background, None)` first thing
  (they set their own priority from `VICTORY_DSTORAGE_PRIORITY`; keep that override after the role).
- Audio engine threads (`victory-hle/src/modules/audio.rs:696`): `Role::Audio`.

## Not done / Windows has no equivalent

- `victory-devmem` is a unix design (uffd, `park`, `dirty`): it compiles and its portable tests pass on Windows,
  but a Windows write-tracking backend (`GetWriteWatch` / `MEM_WRITE_WATCH`) is a separate piece.
- `arena.rs` (glibc arenas, `malloc_trim`) and `heap_sample.rs` glibc numbers are glibc concepts: on Windows
  they report nothing; the mimalloc purge hook (`register_heap_purge`) still works.
- Large pages are probed, not used (need `SeLockMemoryPrivilege`, pin physical memory up front).
