# GPU completion -> title: does our publication path gate the title? (w148/w152, 2026-12-20, CPU only)

**Answer: no measured part of the 23 ms/frame "title-late" idle comes from us publishing GPU completion late.**
The title's CPU cycle is a serial chain (render thread -> job threads -> submit thread) of event waits; our hooks sit inside
each stage but the data does not show one of them gating it.

## Measured per mechanism (w152 `0-plain`, 78 s, plus a CPU microbench)

| mechanism | measurement | on the critical path? |
|---|---|---|
| fence value told (`fence-async` worker, `vkWaitSemaphores`) | driver wake ~0.5 ms/frame over ~33 submissions = ~15 us each | no |
| title `GetCompletedValue` polls | 1468 polls in 78 s (~19/s), 74 % behind the GPU | no: ~2 polls/frame, title does not spin |
| `SetEventOnCompletion` with an event | `fence.event_*` all 0: never used | n/a |
| queue holds (in-list value waits) | 9272 holds, all `resolved_by_cpu`; `value_wait.unmet` 12505 | title's own cross-queue ordering |
| present | `t.present.guest-20` 2.28 s / 78 s (3 %), p99 1.8 ms | no |
| our `SetEvent` -> `WaitForSingleObject` wake | round trip p50 13 us, p90 23.5 us, p99 33.8 us (load ~34), i.e. ~7 us one way | no |
| `VICTORY_SUBMIT_ASYNC=1` | `ExecuteCommandLists` 35.5 -> 11.7 ms/frame on guest-20, fps and idle unchanged | no |

Profile (w148, 99 Hz, scan-derived): `title-main` ~80 % parked at the frame hand-off with the render thread
(+0x23cf735 via wrapper +0x56a0d), `guest-19` ~79 % in the job system (+0x43c3d5d), job threads 45-64 % idle.

## What this change adds (diagnostics only; ms saved: 0)

* `VICTORY_WAIT_SITES` (default on, `=0` off): every blocking `WaitForSingleObject(Ex)` becomes an edge
  `wait_edge.<waiter>.<wrapper>_<caller>.<signaller>.<site>.*` with blocked time and signal-to-wake latency.
* `fence.poll_seen_*`, `fence.site.<site>.*`: how long after a fence was told the title looked, by call site.
* `fence_async.{told_n,queue_us,queue_max_us,late_n,late_us,wait_us,told_us,told_max_us}`.
* `xqueue.{poll_resolved,poll_resolved_age_us,release_n,release_lag_us,release_lag_max_us,present_wait_us,present_wait_max_us}`.
* `report.txt`: `perf waits` (ranked edges, woken by, wake mean/max) and `perf publish` lines.

## Next (runner)

Plain run with `VICTORY_GPU_TIMESTAMPS=1`, read `perf waits` / `perf publish`; rank the edges by blocked ms/frame and look
at the `woken by` of the top ones: a signaller that is one of our hooks (`guest-20` in `ExecuteCommandLists`) with a large
wake latency would be the first thing to fix. Then `--ab-live 'plain,VICTORY_SUBMIT_ASYNC=1' --ab-skip-warm`.
