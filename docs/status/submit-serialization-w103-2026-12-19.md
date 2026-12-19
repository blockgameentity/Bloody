# What is serialized per frame in w103 side 4 (2026-12-19, CPU-proved only)

Input: `target/loop/w103-ab/4-skip_bvh_skinning-1` (`queue-timeline-1-5.txt`, frames 7700-7860 = 160 frames, 198 ms/frame in
that slice; the report's steady half says 245 ms over 211 frames). Nothing here ran on the GPU.

## What was already true (so the premise "one in flight" is stale)

- Ring depth 3 + `fence_async` + held writes are the default (`VICTORY_QUEUE_OVERLAP`, `overlap.rs`; run log: `queue overlap: 3
  submissions in flight`; the clock join of `perf queue anatomy` finds depth 3). The 2026-12-11 `rr1` freeze was a depth > 1 ring with
  fences told at the call (title rewrote memory the GPU still read); depth 3 with fences told after the GPU has run in w88/w92/w103
  without a timeline freeze.
- `VICTORY_SUBMIT_ASYNC` (+ `_PRESENT`, `_MAX_SUBS`, `_MAX_SLICES`) exists, off, never run live (`queue-slot-wait-pipelining-2026-12-19.md`,
  `title-critical-path-2026-12-19.md`). w103 had no side with it (`xqueue.async_submits` 0).

## Per frame (steady slice), from `S`/`C` lines joined by entry time

| ms/frame | |
|---|---|
| wall | 198.5 |
| title thread inside `ExecuteCommandLists` (24.6 calls) | 89.3 |
| of it: 8.5 calls issued inline (the title's own thread issues them) | 86.1 |
| &nbsp;&nbsp;call-side head (streams, publish, inject, plan, injection) | 59.4 |
| &nbsp;&nbsp;lane-turn wait | 4.8 |
| &nbsp;&nbsp;ring slot wait | 6.2 |
| &nbsp;&nbsp;record + `vkQueueSubmit` | 15.5 |
| 16.1 calls queued behind a value-wait hold (return in 3.2 ms in all) | 3.2 |
| same 16 issued later by `xqueue-release`: backlog 469 (not CPU), slot wait 40.0, record 7.8 | off the title's thread |
| 4.8 calls/frame over 5 ms (one 10-list submission per frame: 26-29 ms head) | 81.7 |

- The 75.5 ms `slot_wait` of `perf frame` is not the title's: 45 of it is `xqueue-release`, and on the title's thread it is 6 ms. The
  title's thread is held by the call-side half (59 ms of head, concentrated in ~5 calls a frame), which an async issue does not touch.
- `guest-20` is 21 % of a core in a 112.9 ms/frame submit: most of its head is blocking, not computing (what blocks is what the new `H`
  line splits).
- GPU 99 ms busy, 150 idle: title thinking between calls 83, our path 65 (prep/hold/turn 39.6, record+submit 25.1), latency 3.
  `perf queue replay`: K=3 250 (the run, 245 measured), K=8 226, K=inf 202. The GPU floor is 99.

## Change in this commit: `H` timeline lines and a call-side split in `perf queue`

`queue_timeline::HeadClock` laps `submit_to_vulkan`'s first half (list-to-stream copy, root publish, per-list pipeline state, lane
+ value-wait plan) and writes `H <enter> <streams> <publish> <inject> <plan>` (us) next to the call's `C`; the harness
(`queue_timeline/head.rs`) prints `perf queue    call-side split ...: list streams a + root publish b + pipeline inject c +
lane/value-wait plan d | rest e (what VICTORY_SUBMIT_ASYNC moves) | N calls over 5 ms ...`. Always on with the timeline (4 `Instant`
reads per call). Tests: `head::tests`, `queue_timeline::tests::a_head_clock_...`.

## Expected saving of `VICTORY_SUBMIT_ASYNC=1` on this data

Removes from the title's thread: slot wait 6.2 + record 15.5 + lane turn 4.8 = 26.5 ms/frame of the 86 inline (the rest of the 8.5 inline
calls becomes the call-side head, which stays). Frame 245 -> ~220 (4.1 -> 4.5 fps) if the title's next work is not itself held by a
fence we tell late; upper bound = replay K=inf, 202 ms (4.9 fps, -43 ms). Anything beyond needs the 59 ms head cut: read the `H` split
first (a 10-list call a frame costs 26-29 ms there; per-list work is the lever: `VICTORY_PARALLEL_PREP=1` exists, off).
