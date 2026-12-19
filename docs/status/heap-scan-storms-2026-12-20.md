# Heap-scan storms: what they were and what changed (2026-12-20)

Source: live A/B `target/loop/w144-ab` (5 sides, `0-plain`, `2-plain` fast at 11.3-11.8 fps; `1-*`, `3-*`, `4-*` slow at
4.3-10.6 fps), cross-checked on `w143-ab`. CPU-only analysis; nothing here ran on the GPU.

## What the numbers say

- **Not more stamping: each stamp is slower.** Steady-window `frame stamp`: side 0 28 ms/frame over ~6900 calls
  (~4 us each); side 4 247 ms/frame over ~6400 calls (~39 us each). Whole-run `t.stamp.all`: side 0 45.7 s over 4.77M
  calls, side 4 76.9 s over 2.33M. `stamp_memo.*`, `stamp_witness.*`, `table_shared.*`, `tex_prep.*`,
  `heap_transient.*` all scale with the frame count; no counter shows a storm of work.
- **The time is blocking, not computing.** Side 4 `heap-scan-2`: stamp wall 89 ms/frame against 16 ms/frame of thread
  CPU (7 % of a core). Its max single stamp was 7.08 s (`heap-scan-3` 4.26 s, `heap-scan-1` 2.56 s; fast side 0: 726 ms).
  The sub-timers of those threads (texture, detile, upload, import, image_create, readable, timeline_wait) add up to
  1-2 s, so the stuck time sits in code with no timer.
- **One stuck job = one long publish.** `heap-publish` logs for side 4: n=8689 7.19 s (1886 jobs), n=8690 6.17 s,
  n=8688 2.37 s; also a 0.69 s publish of 7 jobs. `t.publish.heap-publish` max 7.19 s with p99 7.3 ms.
  Side 1: n=14486 4.5 s, a 3.2 s publish of 39 stamped, n=14485 1.09 s.
- **The long frames coincide with those publishes.** Side 4: frames stop 34:52.43 and resume 35:02.61, exactly when
  publish n=8690 ends (35:02.50); `t.guest_wait` max of `title-main` and `guest-1..13` is 9.54 s (side 4) and 11.18 s
  (side 1), i.e. the freeze (`window-stats duration_max_ms` 10179). Job threads' own whole stamps stay at 15-136 ms max.
- **Not the cause (measured):** texture making (`tex_prep.wait_us` 64-120 ms a run), `HEAP_LOCK` (`lock.heap_roots` max
  66-90 ms), the stamp memo/witness/table layers, heap-sized imports (26-43 a run in *every* side, fast ones too),
  the descriptor mirror (off), CPU contention (job threads were fine; sides not ordered by time).

## Mechanism (inferred from the code and the timing, not observed live)

`publish_once` took `PUBLISH` for its whole length: gather, the import (under `HEAP_LOCK`), the entire stamp phase
(`stamp_jobs` on the 8 `heap-scan-N` threads) and the commit, and stored `FAST_DEV_ADDR` only at the very end.
An import that overlaps the heap range `0xf4700000..` is retired or replaced 26-43 times a run (a coalesced import,
a tile demotion): `on_import_retired` zeroes `FAST_DEV_ADDR`. With the address 0, every `word()` caller (the record
thread and the five Subrender job threads, once per draw/dispatch) falls through to `publish_once(true)` and queues on
`PUBLISH` behind the worker. `PUBLISH` is not a `lockstat` lock, so the wait is invisible in `lock.*`. One heap-scan
job that blocks for seconds therefore stalls every title thread that needs the heap address, and `title-main` waits
for those. In steady state (address non-zero) `word()` already returns the cached address while the worker stamps
what the title wrote since, so the address never needed the stamps.

**Not proven:** *why* a single stamp job blocks for seconds on 16 ms of CPU. The run has no timer, lock counter or
stack inside it. Candidates: an mmap-lock reader/writer convoy (`prefault.rs`: import pin or smaps read against a
`vram-promote` mprotect), an import joiner or tile-ready wait (`vram_tiles_sync`, unbounded `tile.ready.wait()`), a
GPU wait. Side 1's freeze (31:03.73-31:15.57) is only half explained: publish n=14486 (4.5 s) covers 31:03.74-08.24,
the remaining ~7 s have no heap publish logged. Side 1 also logged `exec_phase pre_submit ms=789` just before. So the
heap-scan blockage is one of at least two stall sources; this change removes its effect on the title, not the blockage.

## What changed

1. **`VICTORY_HEAP_LIGHT_PUBLISH`** (default on, `=0` = old; runtime, no warm; `list/heap_light.rs`):
   - after the first (serial, as before) publish, the worker stores the heap's device address right after its import and
     gather and **releases `PUBLISH` before the stamp phase**, so a stuck stamp job holds nothing a title thread waits for;
   - a title thread that finds the address 0 (`light::publish_light`) takes `PUBLISH` only for the import (if the worker
     has not made it), stores the address, wakes the worker and returns; it gathers and stamps nothing. Slots whose
     buffer import was retired are still restamped synchronously by `heap_stamp::flush_urgent`, which every caller
     runs first, as before.
   - Semantics match the existing steady state (address returned while the worker stamps newer descriptors).
   - Counters `heap_light.{early,caller}`.
2. **`VICTORY_STAMP_STALL_WATCH`** (default on, `=0` off; `VICTORY_STAMP_STALL_MS`, default 300; `list/stamp_stall.rs`):
   every heap stamp job, heap import and publish stamp phase registers (kind, slot, tid, start); the `stamp-stall`
   thread polls every 100 ms and, for an entry past the limit, logs once
   `a heap stamp job has run past the stall limit kind= slot= tid= wall_ms= thread=state=S cpu_ticks= wchan= syscall=`
   (the `syscall` field gives the futex address or the blocking syscall). Counters `stamp_stall.{stuck,max_ms,reported}`.
   Cost on the stamp path ~50 ns a job. **This is the probe that names the blocker at the next live run.**

## Proof (CPU)

- `list::heap_roots::tests::light_publish_tests`:
  - a worker stand-in (`publish_once(false)`) held in its stamp phase by `STAMP_GATE` has published the address and
    released `PUBLISH`; with the address zeroed, `word()` on another thread returns the heap address at once;
  - same setup with the switch off: the address stays 0 and `word()` blocks until the gate opens (old behaviour);
  - the first publish stays serial and makes the light path active.
- Bench (`cargo nextest run -p victory-gpu bench_word_latency --run-ignored all --no-capture`), stamp phase stuck 400 ms:
  `=0` `word()` returned after 400.3 ms; on 52 us.
- `stamp_stall` unit tests (overdue entry, nested guard, `/proc` state read). `list::` nextest: 210 of 211 pass; the
  one failure is the known SIGSEGV `heap_sweep::tests::only_views_that_are_not_unordered_access_are_deferrable`.

## For the GPU runner (no warm; runtime switches only)

```
--ab-live 'plain,VICTORY_HEAP_LIGHT_PUBLISH=0' --ab-skip-warm
```
(the first side is the new default, the second the old). Run each at least twice (spread is the problem): read
`window-stats` `duration_max_ms`, `perf frame` publish/stamp/guest_wait, `t.publish.heap-publish` max,
`heap_light.*`, and every `a heap stamp job has run past the stall limit` log line: its `wchan`/`syscall`/`state`
tell what the stuck stamp job waits on. Expected: the 10-12 s freezes caused by a stuck heap stamp job vanish
(slow sides lose up to ~10 s per stall; the fast sides' steady state is unchanged: the light path is only taken at
address 0). The stuck job itself still costs heap-scan time, so `frame stamp` on the heap-scan rows may stay high;
what changes is that the frame no longer waits for it. If a freeze remains with no heap publish in its window, it is the
second source (side 1's unexplained 7 s) and the stall watch will not show it: look at `exec_phase` WARNs first.
