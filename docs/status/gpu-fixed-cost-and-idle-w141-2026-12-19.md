# What is not kernel time in w141's 79.5 ms, why the ring runs dry, and `VICTORY_LABEL_POINTS` (2026-12-19, CPU-proved only)

Input: `target/loop/w141-ab/0-plain` (10.5 fps, frame 93.7 ms, GPU busy 82 %, `VICTORY_GPU_TIMESTAMPS=1`, 15,479 frames,
steady window 40-79 s = ~410 frames). Nothing here ran on the GPU.

## 1. GPU-in-submission time that is not kernel time: about 2.2 ms of 79.5 (2.8 %)

| piece | ms/frame | how read |
|---|---|---|
| GPU in submissions | 79.5 (timed 78.6) | `perf queue` |
| sum of per-pipeline intervals (steady window) | 76.3 (top 40 = 40.5: compute 26.1, graphics 13.6, none 0.8; the other ~36 ms is the tail of hundreds of pipelines; top 10 = 22.0) | `perf steady`, `perf gpu` |
| submission time outside any timed interval | 0.9 | 79.5 - 78.6 |
| `(no pipeline bound)` intervals | 0.79 (96.6 a frame, 8.2 us each: dropped dispatches 29.5, state 59, barriers 2.1 a frame) | `perf gpu`, `null_interval.*` |
| GPU gaps between submissions the queue already held | 0.47 (10,989 gaps of 17 us) | `queue-timeline` G lines |
| timestamp marks (profiling only, `ALL_COMMANDS` drain each) | ~0.5 (86.3 a frame, O7: ~5.5 us each) | `barrier_timestamp_marks` |

What the recorder emits per frame (`gpu-stats`, 15,479 frames): **55.9 `vkCmdPipelineBarrier2` calls** carrying 46.1 memory +
30.9 image entries; 7.1 pass opens; 7.7 clamp batches (a further 21.9 skipped on null binds, `clamp_skipped_null`); 34.0 submits.
Barrier scopes are not `ALL_COMMANDS -> ALL_COMMANDS`: stream_opt narrows by the stage domains worked since the last barrier, and only
1.4 calls a frame have an `ALL_COMMANDS` source (`barrier_drain_calls`; 0.8 of them the clamp's `all->compute` pre-drain). By class:
mixed->mixed 24.9, mixed->compute 7.3, compute->graphics 7.7 (= the clamp post barrier), compute->compute 1.7, graphics->mixed 1.9,
mixed->graphics 1.0, graphics->graphics 0.7. "Mixed" is graphics+compute+transfer worked since the last barrier, so it still drains the
queue: those 25 are real flushes. Images: 13.0 to GENERAL, 13.0 to attachment, 4.9 same-layout. Passes closed early: 5.0 (3.2 by a title
barrier, 1.7 by a clamp batch). The title's 1,900 barriers a frame of the older census are down to 56.

So ≥ 97 % of the GPU time is inside kernel intervals, and a barrier or submit lever has ~1 ms to give (0.9 + 0.8 + 0.5 is the whole
non-kernel pile, and part of it is the profiler). The drain tails a barrier causes sit *inside* the kernel intervals and cannot be
separated by timestamps (G16 measures the shape costs on the device).

## 2. Why 32 % of the records find the ring empty (depth 8 is available)

`ring.dry` 15,523 of 48,015 (32.3 %); in flight 0:32 % 1:21 % 2:16 % 3:3 % 4:2 % 5:3 % 6:5 % 7:11 % 8:6 %. Depth is not the limit.
Steady window, every GPU idle gap joined to the submission that ended it (G lines for the GPU clock, S lines for `behind`/hold/title time):
6.5 s idle in 39 s (16.7 %, the report's 15.9 ms/frame):

| what the next submission was doing | share | ms/frame of the 15.9 |
|---|---|---|
| called after the GPU had drained (`behind=0`), title thinking | 70 % | 11.1 |
| called after the drain, then held more than half the gap (value-wait hold) | 23 % | 3.7 |
| called while the GPU was busy, waited for its ring slot | 3 % | 0.5 |
| called while the GPU was busy, held / lane turn, then late | 4 % | 0.6 |

* **148 gaps of >= 10 ms (avg 25.1 ms) are 57 % of all idle, every one of them title-late**: the submission (10.7 lists, 3.2 ms of GPU)
  was called after the GPU was dry; title time since its previous call 9.5 ms, plan 3.4, hold 14.3 ms. These are the frame boundaries.
* The holds are the title's own cross-queue waits: `value_wait.unmet` 16,001 (one a frame; `other` queue 10,400, `none` 5,601), met
  later 70-85 ms in the logged samples (max 202 ms); `xqueue.holds` 10,791, `held_items` 40,140, `max_hold_us` 175,049,
  `resolved_by_cpu` 10,791 (all by the label write at issue or the poll), `resolved_by_force` 0. Not held writes, not the slice ring
  (`slice_waits` 0, `staged_ring_waits` 0).
* The ring and our path own ~1.1 ms/frame (serial gaps after a slot wait 1.4 ms/frame in the report, x3,304): that is all a better
  ring can recover. Of the submissions that arrive dry at the call (1,206 of 14k in the window) only 72 had a slot wait.

## 3. Lever: `VICTORY_LABEL_POINTS=1` (runtime, default off, no warm; changes nothing on a single lane)

The second Vulkan lane (`VICTORY_ASYNC_COMPUTE=1`, CPU-proved since 2026-12-12, never run live) is where GPU time can overlap: compute is
65 % of the top-40 GPU ms, and the title already orders its four compute queues against graphics with in-list value waits. Today a
submission that carries such a wait follows *everything the other lane has issued* (`Model::ticket`: `need = max(pos, issued)`), because
the label's writer was not tracked. A compute list released by a graphics label therefore also waits for graphics work issued after
the writer, and a graphics list for unrelated compute: the lanes serialise on exactly the dependencies the title did not ask for.

With the switch each label write records a point (lane + value of the issuing submission, as a `Signal` does, `Live::label_issued`
from `queue_issue`), and a wait follows the point of the write that meets it: a hold the write ends (`record_point` releases it with
the point), a hold the poll ends (`release_resolved`: recorded point, else the fence's floor), and a wait already met in memory or as
in flight, which `value_hold` used to skip and now joins (`SegmentSink::label_points`; never a hold: it is only joined when the
second read still shows the value). Lane timelines are in order, so the writer's value completing includes what it waited for.

Proof: `record::xqueue::label_tests` (6): a compute wait follows the writer (1) not graphics 3; a hold the write meets leaves carrying
the writer's point; the poll path gets the recorded point or the floor; compute-label to graphics wait; off = old rule and no points;
a 40-seed, 600-step random two-lane run asserting every value wait is ordered after the write that met it by its own wait or an earlier
one of its lane (mutating `label_issued` to record nothing fails it). `value_hold::tests` (+1): met waits join only with the switch.
52 other xqueue/queue_issue/fence tests unchanged.

Counters: `xqueue.label_points` (writes recorded), `label_released` (holds ended with a point), `label_joined` (met waits joined).
Expected: 0 ms without `VICTORY_ASYNC_COMPUTE=1` (single lane: `pos[other]` is 0, nothing to wait for). With it, the old rule is the
safe-by-construction baseline and the new rule is what lets compute overlap graphics; the upper bound is the compute share
of the frame that no title wait orders (unknown until the lane runs once; do not quote a number before the A/B).

## 4. A/B for the GPU runner (warm cache, no translator change, `VICTORY_GPU_TIMESTAMPS=1` default of `--ab-live`)

```
--ab-live 'plain,VICTORY_ASYNC_COMPUTE=1,VICTORY_ASYNC_COMPUTE=1;VICTORY_LABEL_POINTS=1' --ab-skip-warm
```

Read: log `async compute` / lane lines, `xqueue.cross_waits`, `waits_elided`, `label_*`, the third `perf queue` line (compute lane ms, ms beside
graphics), `slice_overwrites_inflight` 0, `slice_skips_pending`/`slice_forced_pending`, Xid, `GPU TIMELINE FROZEN`, hazards line, and the
lit-world line / `at-66` pictures unchanged (lit 91 %). The first side with a second queue ever to run live is the middle one: stop the
A/B at the first card-level sign (the harness does) and do not rerun it unchanged.
