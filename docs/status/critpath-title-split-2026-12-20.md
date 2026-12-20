# Critical path: splitting "job title" (2026-12-20, CPU-proved only)

w207 (`target/loop/w207-critpath-pdefer`, 12.2 fps, frame 81 ms, GPU 51 ms) put 82.3 ms/frame on the critical
path. The biggest bucket was **job title, 33.3 ms/frame**: time on the job and render threads outside every
recorded hook. It could be the title's own code, a runnable thread waiting for a CPU, a block we do not record,
or one of our HLE imports. This change adds what is needed to tell them apart. Nothing here has run on the
title yet: proof is unit tests on synthetic streams, a stub-trampoline test and the cost rows below.

## What was added

**Scheduler checkpoints (`victory-core/src/critpath`).**
- `Kind::Sched` (8): written at the end of every recorded wait and sleep (`wait_checkpoint`). It holds the
  thread's cumulative cpu ns and runnable-delay ns (`/proc/thread-self/schedstat`) at the wait's begin and end.
  `wait_begin` takes the first reading; a wait shorter than `MIN_WAIT_NS` takes none.
- Exact stage spans now carry their begin readings (`span_flags::CUM`: `c`,`d` are cumulative cpu/delay at
  span begin; `e`,`f` stay deltas), so a span is a checkpoint pair too.
- The analyzer keeps per-thread checkpoints and interpolates linearly: for a title stretch between two
  checkpoints it reports **run** (cpu delta), **runnable** (delay delta) and **blocked** (the rest of the wall
  time: sleeping or waiting outside a recorded wait). A stretch outside the checkpoints is "no CPU data".

**HLE import spans (`critpath/hle.rs`, `victory-loader/src/trace.rs`, `trace_crit.rs`).**
- Every HLE import is wrapped by the existing trace trampoline when the recorder is on, including the hot
  ones the call trace leaves alone (malloc, critical sections, TLS, QPC). `hle_begin`/`hle_end` record the call
  under family `hle.<Import>` (ids from 1024). The call ring of `VICTORY_TRACE_CALLS` is untouched.
- Three tiers by cost:
  1. **Aggregated**: a per-thread 64-slot table keyed by (import family, caller site) adds the call's ns and a
     count; it is flushed as an apportioned `HLE` span at the same cuts the other bursts use (200 us gap, any
     wait or exact event).
  2. **Long** (>= 20 us): its own exact span.
  3. **Exact**: imports that can block (`can_block`: file, memory-management, handle, D3D12/DXGI, `WaitOnAddress`,
     `SwitchToThread`, GDK `X*`) take schedstat readings at both ends (`CPU|CUM|HLE`).
- A call that contained a recorded wait counts only from the wait's end (`last_wait_end`), so a wait is never
  charged twice. The part of such a call before the wait stays with the title (a limit, below).
- Caller sites are 32 bits: image index (top 4 bits, from `register_image`, file tag 5) and offset in the image
  (low 28). The loader registers every image it binds, so the analyzer prints `+0xRVA` for the exe and
  `name+0xRVA` for DLLs.
- `VICTORY_CRIT_HLE`: unset or `all` = every import; `cold` = only the imports the call trace already wraps
  (no hot-import cost); `0` = none. Read once at bind time.

**Analyzer (`victory-harness/src/critpath/split.rs`)**: `perf crit` lines after the sched lines:
```
perf crit     job title (the title's own code) on the path, ms/frame: title 33.3 (run A + runnable B + blocked C); by the wait it followed: ...
perf crit     job title sites: +0x4d9f0c4 ms (run/runnable/blocked) ...        # top 6 sites, top 4 roles, roles under 0.2 ms left out
perf crit     job hle imports on the path, ms/frame, X in all, top 10: Sym ms (N calls/frame, us each; from +0x..; single calls: run+runnable+blocked)
```
The same two lines exist for the `submit` role and any named thread. `Cat::Hle` is also a category of the
frame table (class "hle") and of the path's top segments.

## Overhead

`cargo bench -p victory-core --bench critpath` (release, this machine), plus the `#[ignore]` loader test
`trace_crit::cost::trampoline_cost`:

| row | off | on |
|---|---|---|
| wait / span hook | 1.3 ns | unchanged from the earlier recorder |
| recorded wait (2 schedstat reads + Sched event) | 1.3 ns | 557-569 ns |
| exact span with schedstat | | 576 ns |
| HLE call, aggregated (one site) | 6.3 ns incl. `black_box` (the loader skips the call: family 0) | 45-47 ns |
| HLE call, every call a new site (eviction path) | | 49 ns |
| HLE call, exact + schedstat | | 578-581 ns |
| trampoline, direct call 0.5 ns | stub with no ring and no family 4.6 ns | stub + aggregated recorder call 63.5 ns, stub + exact 576 ns |

Reading it: with `all`, a hot import (malloc, CS enter/leave, TLS, QPC) now costs ~64 ns instead of ~1 ns.
Call counts of hot imports are large (the w207 profile shows lock/unlock and atomics among the top host
leaves), so a diagnostic load will be slower than a plain recorder load; read the **ratios** and use
`VICTORY_CRIT_HLE=cold` as the A/B for "how much is the recording itself". Exact-tier imports pay 0.58 us per
call, which only matters for the few that block. The trace file grows (45 MiB after the bench's on rows).
The dump thread is unchanged.

## What to read on the next diagnostic load

Run as in `critpath-2026-12-20.md` (`VICTORY_CRIT_PATH=1`, plain otherwise; add `--profile-threads
guest-23,guest-19` to cross-check). Then:
1. `job title ... (run + runnable + blocked)`. **Runnable** high = we are short of cores (title workers, our
   threads and the builders compete: this is the case for the quiet-host work); **blocked** high = a wait we do
   not record (an `mwaitx` or spin loop in the title, a futex inside HLE we do not hook, a page-fault stall);
   **run** high = the title's own CPU.
2. `job title sites`: the top RVAs by wall time, with their run/runnable/blocked. Look them up with
   `victory inspect <exe> --disasm <rva>`.
3. `job hle imports`: which imports the path spends time in, calls per frame and us per call. A cheap import
   with a huge call count (`RtlEnterCriticalSection`-class) is the recorder's own bill: compare with a
   `VICTORY_CRIT_HLE=cold` load.
4. `submit title` and `submit hle imports` for the submit thread, the same way.

## Limits

- Aggregated HLE spans know calls and wall ns but not run vs blocked; only the exact tier splits. A blocking
  import not in `can_block` shows as wall time (still in the table, with no split). Extend the list in
  `trace_crit.rs` if a top-10 row looks like a wait.
- Interpolation is linear between checkpoints: a long stretch with a short burst of running inside it is smeared.
  Checkpoints come at every recorded wait/sleep and every exact span, so stretches are mostly short.
- A call that contained a recorded wait is charged from the wait's end only.
- Thread-cpu accounting is per thread (schedstat), so a title thread migrated between cores is fine; SMT
  contention shows as run, not as runnable.
- w207 predates these events: `victory-soak --critpath w207-critpath-pdefer` prints "(no CPU data)" for the
  split. (That trace also lost 321,599 of 3.44 M events to ring wraps.)

## Estimate from the w207 data (noisy; scan-derived frames; unconfirmed until the next load)

Sources: the old `--critpath` run (job title 33.4 ms/frame; 9.2 waker jumps per frame, so the job title is
about nine stretches of ~3.6 ms each, "up to the signal or the present"), and the folded wall-clock profiles
(199 Hz) of `guest-23` (job thread) and `guest-19` (render thread) in the same directory.

- **`guest-23`: 55 % of samples are a wait** (`WaitForSingleObject`/futex), 2750 running samples. In the
  title, the running PCs are concentrated: `+0x4d9f059` (226 samples) and `+0x4d9f117` (194), 15 % of its
  running samples. Disassembly: both are the 32-byte `vmovups [rcx+rsi],ymm0` store after a `vmovups ymm0,[rax]`
  load in **`+0x4d9efd0..0x4d9f1f0`**, a descriptor copy: the function walks a list of indices, looks up a
  descriptor in tables at `rbx-0x12740`/`-0xd240`, and copies 32 bytes (a descriptor) to
  `dest + ((index >> 11) & 0x7fe0)`. This is the title's own `CopyDescriptors`-class code. A sample lands on the
  instruction after a stalled one, so the loads (a pointer chase through tables the title and our stamping
  keep rewriting) are what cost: it is the same cold dependent-load chain AGENTS.md describes for the slot stamps, now on
  the title's side. Other title leaves: `+0x4d9f369`, `+0x4d9de06` (the same cluster), `+0x4fd2bdd` (52),
  `+0x32472`, `+0x248cbc1`. Host leaves: `lock`/`unlock` 83, `atomic_*` ~100, `mi_page_malloc_zero` 49,
  `memmove` 58, `syscall` 373.
- **`guest-19`: 73 % waiting.** Of its running samples, ~830 are one small loop at **`+0x4fb0bd7..c27`**
  (function `+0x4fb0ad0..0xe84`): it is `monitorx` / `mwaitx` on `[rdi]` with a timeout (a hardware-wait spin
  on a value, `cmp [rdi],-1`), i.e. the title's own waiting for a value to change, not work. It is outside any
  wait we record, so on the critical path it is "job title" *blocked* (or running if the CPU executes it as a
  spin). Plus `__sched_yield` 106 (`SwitchToThread` / `Sleep(0)` spin), and `+0xf2cc86` (152), `+0xe8950`
  (111), the `+0x4e8aa70..ad0` cluster.
- **Best estimate of the 33 ms:** about a third to a half is the render/job threads **waiting in title code we
  do not record** (the `mwaitx` value wait, `SwitchToThread` spins, futex parks behind `WaitForSingleObject` on
  our own semaphores when the wake comes from a thread outside the chain): that part will show as *blocked*.
  The running remainder is mostly the title's job code with the descriptor copy at `+0x4d9efd0` the single
  biggest named piece, then our HLE traffic (locks, atomics, allocation, memmove ~10 % of running samples). The
  runnable share is unknown: the w207 load ran with the builders active, so it may be large.
- What would falsify it: `job title` shows run >= 70 %; or `job hle imports` has one import above ~5 ms/frame.
  First check the `mwaitx` guess: if the title takes that path on Intel through a trap (the CPU has no
  `MWAITX`), the cost is a signal per iteration and shows as host `syscall`/kernel time rather than title time.
  Look at whether `+0x4fb0bd7` ever shows in the profile with kernel frames, and at the CPUID the HLE answers.

## Files

- `victory-core/src/critpath/{event,mod,hle,dump,file}.rs`: events, hooks, HLE tiers, image table (tests
  `tests_hle.rs`, `file::image_tests`).
- `victory-loader/src/{trace,trace_crit}.rs`, `linux/image.rs` (`bind_imports`): the trampoline path and the
  `can_block` list.
- `victory-harness/src/critpath/{model,walk,render,split}.rs`: checkpoints, interpolation, `Cat::Hle`, the lines.
- Bench `crates/victory-core/benches/critpath.rs`.
