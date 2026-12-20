# Cutting the title's GPU-completion latency (w195 read, 2026-12-20, CPU-proved only)

Source: `target/loop/w195-defer` (`perf publish`, `perf waits`, `counters-1-1.json`). Machine loaded, STAMP_DEFER on (ignore its stamping).
Branch `t3/cut-gpu-publication-latency`.

## What w195 said
* `fence-async told 52186`: queue delay (push -> picked up) mean 4229 us, max 99.1 ms; 31,418 of them were **already complete** when
  picked up (mean 4179 us). Cause: the worker was a FIFO that blocked on the GPU timelines for the *oldest* due's points
  (`wait_lane_value` graphics, then compute), so a due that finished first (other lane, other queue) sat behind one that had not.
* `xqueue` holds: 6679, 3418 ended by the 1 ms poll, 3838 ended holds picked up by the release worker 187 us mean, max 37.3 ms later.
  The poll ran on the release worker itself, which is also the thread that issues the backlog and sits in the slot wait (12.8 ms/frame):
  while it issues, no hold is read, so a hold that ended meanwhile is noticed after that submission was issued (the 37 ms max).
* 210 presents waited for a backlog, 14.4 ms/frame, max 381.5 ms (`Live::present` blocks the title's `Present` until the queue is idle).

## Changes (each a runtime switch, no warm)
| switch | default | what |
|---|---|---|
| `VICTORY_FENCE_ASYNC_OOO` | on (`=0` = FIFO order) | `fence_async/engine.rs`: one waiter on graphics, compute and a private wake timeline (`vkWaitSemaphores` ANY, `Timeline::wait_any`), waits for the smallest unmet point of each lane; every wake scans all pending dues and tells every one whose own points are done. A due is held back only behind an earlier due of the same fence or overlapping label bytes (a fence's values and a label's writes keep push order). A push wakes the waiter by a host signal of the wake timeline (`Timeline::signal_host`, raised only while the worker waits, under the engine lock so values only rise). A lost device tells everything. `tell_at_once` is now per key: a complete signal is told at the call unless an earlier due of the same fence/bytes is still pending (was: any due in the FIFO). |
| `VICTORY_XQUEUE_POLL_THREAD` | on (`=0` = worker polls at 1 ms) | `xqueue/live/poll.rs`: a `xqueue-poll` thread (started with the first hold, parked when nothing is held) reads every held fence/label every `VICTORY_XQUEUE_POLL_US` (default 250, 20..5000) whatever the release worker is doing, and wakes the worker when a hold ended. The worker's own wait is bounded to 20 ms as a net. Hold limit, force release and ordering are unchanged (same `poll`). |
| `VICTORY_PRESENT_DEFER` | **off** (`=1`) | `xqueue/live/present.rs`, `queue_present.rs`: a present on a queue that is busy (held / issuing / backlog) rides the queue (`run_after`, as the async-submit present does) and the title's `Present` returns at once. Needs no `VICTORY_SUBMIT_ASYNC`. Queued submissions are counted by slice weight under this switch (`Model::submit_weighted`), and a present is deferred only while the unissued backlog is under the async caps (`VICTORY_SUBMIT_ASYNC_MAX_SUBS` 64, `_MAX_SLICES` 16384) so the title cannot lap the root-parameter ring; over them it waits as before (`xqueue.present_defer_refused`). Off when a frame capture, dump, isolator or serial fences read state at the call. Default off because it moves the window blit/screenshot to the release worker (vsync paces it) and lets the title run ahead; it needs one live A/B. |

New counters: `fence_async.{scans,scan_us,scan_max_us,blocked_n,ooo_n,wakes_gpu,wakes_push}`; `xqueue.present_wait_{hold,issue,backlog}_{n,us}`
(why a present waited: queue held on a `Wait`, a submission being issued, or a backlog), `xqueue.present_deferred`, `xqueue.present_defer_refused`.
`perf publish` prints them.

## Evidence (CPU)
* `fence_async::engine_tests` (simulated timelines): told ahead of an unfinished earlier due; FIFO switch keeps the old order; one
  fence's values and one label's bytes stay in push order whichever point passes first; other labels do not wait; `at_once` refused only
  behind a due that must be followed; a push wakes a worker blocked on the GPU; a lost device tells everything; a random load
  (2 pushers x 600 dues, a mover advancing both lanes) never tells before the point, keeps each fence in order, tells all (ooo and FIFO).
* `record::xqueue::poll_tests`: with the release worker stuck in a submission (a slot wait), a hold on a label moved with no call is
  read and ended within 100 ms (period 250 us); a present is deferrable only on a busy queue; queued submissions count their slices
  until issued. Full `victory-gpu` nextest: 1567 passed.
* Bench `bench_tell_latency` (`--run-ignored all`; two lanes finishing at their own pace, dues naming one lane or both, time from the
  due's last point passing, or its push, to told; spin-waited mover, load ~10):

  | lanes | FIFO mean / p99 / max | own point mean / p99 / max |
  |---|---|---|
  | graphics 0.4 ms, compute 0.65 ms | 0.034 / 0.453 / 11.1 ms | 0.007 / 0.050 / 1.35 ms |
  | graphics 0.5 ms, compute 3 ms | 0.816 / 5.00 / 5.05 ms | 0.041 / 0.264 / 1.66 ms |

  The live gap is bigger (4.2 ms mean) because real lanes are 10s of ms apart and one submission holds the head of the FIFO.

## Expected effect on the title's critical path
* Told latency: mean 4.2 ms -> well under 0.1 ms plus the driver wake (~15 us, w152): at ~19 title polls/s (74 % behind the GPU) the
  title sees a fence 1-4 ms earlier on each poll that lands in the old window. The title's cycle is not directly gated by it
  (w152: ~2 polls/frame, no spin), so the win is bounded by what a fence told 4 ms sooner lets the title do: expect 1-3 ms/frame on
  the cycle, not 4.
* Holds: the poll thread cuts the 37 ms worst case and the ~0.5 ms average poll delay (3,418 poll-resolved holds, ~1.5-2 ms/frame of
  hold age shaved on the queue that is held; the held queue is the GPU's feed, so this lands on GPU idle).
* Presents: 14.4 ms/frame of title thread wait removed with `VICTORY_PRESENT_DEFER=1` where the wait was not also the throttle
  (the title then runs ahead up to the async caps); realistic fps effect depends on the A/B.
Sum on the title's critical path, honest: 3-8 ms/frame of ~92 (+0.3-1 fps) with the defaults, up to ~14 ms more with the present switch.

## Runner
Plain run with `VICTORY_GPU_TIMESTAMPS=1` for the defaults, then
`scripts/gpu ./target/release/victory-soak --ab-live 'plain,VICTORY_PRESENT_DEFER=1,VICTORY_FENCE_ASYNC_OOO=0;VICTORY_XQUEUE_POLL_THREAD=0' --ab-skip-warm ...`
(same flags as w195). Read `perf publish` (told mean delay, `ooo_n`, `blocked_n`; holds ended by the poll; present waits by cause;
`present_deferred` / `present_defer_refused`), `ring.in_flight_*`, and watch for `xqueue: a hold outlived its limit`.

Gate for the real `vkWaitSemaphores(ANY)` + host `vkSignalSemaphore` path (not CPU-testable; opt-in, 4000 short waits, no heavy memory):
`scripts/gpu env VICTORY_GATES=G23 cargo nextest run -p victory-vulkan g23_ --no-capture` (`GATE G23 PASS ...`: timeout, at-once, wake p50/p99).
Run it before the A/B. `VICTORY_FENCE_ASYNC_OOO=0` keeps the FIFO order but still runs on the new waiter (there is no switch back to the old blocking worker); if G23 fails, the wake path is the thing to suspect.
