# Slot wait and submission pipelining (2026-12-19, CPU-proved only)

Input: `target/loop/w92-tiles-rw-cpuopt` (`queue-timeline-1-1.txt`, 214 steady frames, 203.4 ms/frame).
Nothing here ran on the GPU.

## 1. Where the starved gap comes from

The timeline now carries `C <enter_us> <call_us>` (how long the title's thread was inside
`ExecuteCommandLists`) and `head_us`/`turn_us` on each `S` line. `victory-harness/src/queue_timeline/anatomy.rs` joins
the title's clock to the GPU's (it infers the ring depth, 3 in w92, from the residuals of
`wake - last GPU mark(k-depth)`: IQR 0.26 ms at 3 against 5-15 ms at the others) and splits every
GPU idle gap backwards from the next submission's first GPU mark. It prints three `perf queue` lines
(anatomy, run-ahead, replay).

| ms/frame (steady half) | w92 |
|---|---|
| frame | 203.4 |
| GPU busy | 126.4 |
| GPU idle | 76.9 |
| idle: the title had not called yet (title late) | 58.8 |
| idle: our path (prep/hold/lane turn 8.0, slot wait ~0, record+submit 7.5) | 15.4 |
| idle: driver latency | 2.7 |

- The **slot wait is not what starves the GPU**. It is what the title's thread stands in: 128 ms/frame inside
  the submit call (slot wait 96.7), so it cannot start its ~60 ms CPU phase until the GPU is within 3
  submissions of the end of the burst.
- When the title's last call of a burst returns, ~1 submission is in flight (192 of 254 late gaps). Its next call
  comes p50 33 ms / p90 175 ms later; 17 frames over 400 ms are 21.5 % of the time (outliers 700, 419, 322 ms).
- The `prep` sum (501 ms/frame) is **not CPU time**: it includes hold/backlog time and lane-turn waits across
  threads (13.5k of 21.5k submissions were held and issued by `xqueue-release`, 5217 holds, `max_hold_us` 404 ms).
- Trace-driven replay with K submissions in flight (K=3 reproduces the run: 203.6 vs 203.4):
  K=1 225, K=2 211, K=3 204, K=4 200, K=6 197, K=8 189, K=16 175, unlimited ~129 (the GPU floor 126).
  A count-based ring is the wrong lever (a ~25-submission burst would have to be in flight). The replay is
  optimistic: it ignores the title's own fence waits.

## 2. Audit (ring depth, async fences, value waits)

`VICTORY_QUEUE_OVERLAP` default is already 3 (`aad7fa59`), with `fence_async` and held writes; w92 ran that.
Slices (`slice_carry`), banks, and `sanitize_publish`/`remap` margins already have model tests up to depth 4.
Hazards found:

1. **`devmem` retract / `vram_host::wait_gpu` read `issued()` without the xqueue backlog.** A list submitted
   before the retract that is held behind a `Wait` (or, with async issue, not issued yet) is in no lane's value, so a slot could be
   reused under it. Fixed (default on): `devmem/settle.rs` (the retract's `Mark` takes the issued values only once
   `xqueue::passed(gate())` after the drain), `devmem::issued_after_backlog()` (bounded 2 s) for `wait_gpu` and `Host::wait`.
   Unit tests in `settle.rs`.
2. **`fence_async::submitted` used `position()`**, which is `None` for a busy queue, and then wrote the held
   label values at once. Harmless while a queue is rarely busy, wrong when it always is. With async issue it
   runs as an ordered callback (`Live::run_after`).
3. **Unbounded backlog laps the slice ring.** Slices are allocated when the title records, the carrier is
   stamped at issue. A deferred backlog needs a cap (see below); the sim shows the lap without it.
4. Present stays synchronous (it waits for its queue's backlog to be *issued*, bounded), so the blit,
   vsync pacing and screenshots keep their order. Diagnostics that read state at the call (`framecap`,
   `frame_dump`, `isolator`, `fence_serial`) turn async issue off.
5. Not changed, noted: the single release worker also polls holds; with async issue its slot waits delay a hold
   poll by up to one slot wait (not a deadlock: the GPU progresses).

Memory rule: the title cannot overwrite what a fence protects before the GPU passed it (fences are told by
`fence_async` when the GPU passed the point), exactly as for lists that are held today. Unfenced rewrites of
title memory read at issue are the residual risk and the reason this stays opt-in.

## 3. Switches

| switch | default | meaning |
|---|---|---|
| `VICTORY_SUBMIT_ASYNC=1` | off | `ExecuteCommandLists` queues and returns; `xqueue-release` issues in order. Held writes run in queue order via `run_after`. |
| `VICTORY_SUBMIT_ASYNC_MAX_SUBS` | 64 (max 100, below `remap::MARGIN`/2) | unissued submissions the title may run ahead by |
| `VICTORY_SUBMIT_ASYNC_MAX_SLICES` | 16384 | their root-parameter slices (a quarter of the ring) |
| devmem backlog gate | on (no switch) | hazard 1; strictly more conservative |

Admission waits (2 s; 20 ms when a queue is held, because a later submission of the same thread may be what lifts the hold)
and is counted: `xqueue.async_{submits,admit_blocks,admit_block_us,admit_timeouts,max_unissued,max_unissued_slices,runs}`.
Batch merging (`xqueue/batch.rs`) works on the deferred tail too, which cuts submits where the title's order allows it.

## 4. Tests

`record::xqueue::sim_tests`: `deferred_issue_keeps_every_dependency_and_every_callback_in_order`,
`deferred_issue_without_a_cap_laps_the_ring_and_the_cap_prevents_it`, `deferred_issue_behind_holds_only_ever_loses_to_the_ring_rules`
(random programs, lagging worker, small ring; checks FIFO per queue, fences never told early, ordered callbacks after
their submission, weights balanced, cap respected). `model/async_issue.rs` unit tests (deferred issue order, cap, forget_queue, callbacks).
`devmem/settle.rs` (retract mark waits for the backlog). `queue_timeline::anatomy` tests (clock join, depth, replay).
`nextest -p victory-gpu -p victory-harness`: 1425 passed.

## 5. What the GPU runner should A/B

`VICTORY_SUBMIT_ASYNC=1` against plain on the w92 scene, `VICTORY_GPU_TIMESTAMPS=1`, warm cache (no translator change here,
no re-warm). Read the `perf queue` anatomy/run-ahead/replay lines, `xqueue.async_*` counters (`admit_timeouts` must stay ~0,
`max_unissued` below the cap), `slice_overwrites_inflight` (0), `fence_async.*`, and the title thread's `C` time per frame.
Expected: title-late idle falls toward the replay's K~8-16 figures (175-189 ms) only if the title's own waits allow it.
Also try `VICTORY_QUEUE_OVERLAP=4`. Watch for any Xid, a picture change, and `guest_wait`.
