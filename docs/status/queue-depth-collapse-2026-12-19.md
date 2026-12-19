# Why more submissions in flight "collapsed" live: stalls, not per-call cost (2026-12-19, CPU-proved only)

Inputs: `target/loop/w132-ab` (side 3 `VICTORY_QUEUE_OVERLAP=8`; plain sides 0 and 6), `target/loop/w134-shadow` (side 2 shadow SMALL; plain
sides 0 and 3). Nothing here ran on the GPU. All of these runs are `--dump-at 66` loads with VRAM tiles on, on a machine at load 20-30.

## 1. What grows in `execute` and `stamp`: a few multi-second stalls, in every thread at once

| | w132 plain 0 | w132 depth 8 | w134 plain 0 | w134 shadow SMALL (depth 3) |
|---|---|---|---|---|
| `execute` p50 / p99 | 122 us / 7.9 ms | 98 us / 8.4 ms | 114 us / 5.2 ms | 98 us / 7.3 ms |
| `execute` max | 1.15 s | **4.74 s** | 0.30 s | **4.50 s** |
| `execute` submissions > 100 ms | 7 = 3.6 of 13.5 s | **15 = 10.1 of 17.8 s** | 7 = 1.6 of 11.3 s | **11 = 18.0 of 24.2 s** |
| `stamp` p50 / p99 | 2 / 49 us | 2 / 90 us | 2 / 40 us | 2 / 90 us |
| `stamp` max (= `publish` max, heap-publish thread) | 1.6 s | **11.3 s** | 2.1 s | 1.2 s |
| `slot_wait` mean | 1097 us | **239 us** (the deeper ring waits less) | 747 us | 1017 us |

* The per-call cost does not depend on depth: medians and p99s are the plain run's. The sums (`stamp` 1691 ms/frame, `execute` 262 ms/frame)
  are 1-2 stalls: every stage timer of every thread peaks at the same 1-11 s (`import` 1.0 s, `texture` 1.1 s, `table_stamp` 0.8-4.1 s,
  `publish` 11.3 s) and each thread in the middle of a stage when the stall hit counts it, so one 11 s stall is ~100 thread-seconds in `stamp`.
* w134 side 2 had ring depth **3** and collapsed the same way, so depth is not the cause. w132 side 3 reached world 20 s later than its plain
  twin and ran its steady window through the stalls (53 frames in 38 s, p99 frame 11.3 s).
* The stalls are in the title's fault path, not in the queue: `devmem-svc: a fault answer is still running (the faulting thread stays parked)`
  1.0-2.5 s (guest-5, guest-27; phases `answering`/`readback`), `finished late ms=2531/2835/1875`, and
  `xqueue: a hold outlived its limit ... held_ms=2057/2136/4784` at frames 6548 and 6573; `heap_roots ... stamped us=11318325` (a heap publish
  of 11.3 s) and `us=5960889` end at the same moments (19:26:27.9, 19:26:42.4). Plain runs: `devmem.svc.slow_answers` 0, no hold over its limit.
  w134 side 2: `slow_answers` 1 (2.0 s), `xqueue.max_hold_us` 11.3 s, `holding_now` 1 at the end.

## 2. The mechanism (a cycle with a 2 s bound)

`devmem::issued_after_backlog` (fault answers via `Host::wait`, `vram_host::wait_gpu`, `vram_shadow::gpu_wait::idle`) waits until every
submission queued up to now has been *issued* (xqueue `gate`/`passed`), so the lane values it then reads cover submissions a title queue holds
behind a `Wait`. A hold ends when the label it waits for (`value=6548`, the next frame's compute list) is written. The thread that makes that
submission can be the one parked in the very fault being answered, so the answer waits for the backlog, the backlog waits for the title thread,
the title thread waits for the answer. Only the bounds end it: the answer's 2 s sleep loop and the hold's 2 s limit (polled by the one release
worker, so a worker inside a long `issue()` makes it longer: 4.8 s, 11.3 s). `record::xqueue::backlog_tests` builds exactly this state on the
model (hold, held submission, `gate` nonzero, `next()` empty, backlog does not move until the fence reaches its value).

The depth does enter once, and mildly: the answer then drains the whole issued lane (`Host::wait` -> `wait_lane_value`), so with 8 in flight
each answer waits for more GPU work: `devmem.svc.answer_us_sum / answers` excluding the slow ones 5.8 ms at depth 8 against 3.2 ms plain.
(Narrowing it to the submissions that can write the granule is `VICTORY_VRAM_TILES_WAIT_EXACT=2` for the tile mover; the devmem executor has no
ledger. Not changed here.)

What exactly inside one `execute` stood for 4.7 s is not provable from these runs (the stage is one timer): the candidates are the heap-publish
and sparse-queue locks taken in the flushes before the submit. New `exec_phase.*` counters name it next run.

## 3. Changes (all runtime switches, no warm)

| switch | default | effect |
|---|---|---|
| `VICTORY_DEVMEM_BACKLOG_STALL_MS` (`devmem/backlog.rs`) | **250** (`0` = the old plain 2 s bound) | the wait for the backlog ends early when a hold is open and the oldest backlog epoch has not moved for that long; a backlog that drains is waited for up to 2 s as before. What an early end gives up: the readback does not see writes of a held submission that has not run. Slots are still freed by `Host::reached`/`settle`, which polls the same gate with no bound, so no slot is reused under a held list. Counters `devmem.backlog.{waits,wait_us,max_us,cut,bound}`; log `devmem: the backlog stood still behind a hold` (first 8). Why default on: no plain run had a slow answer (max 285 ms incl. the GPU drain), so plain behaviour is unchanged, and every run that has the cycle loses 1.7-4.5 s per occurrence. |
| `VICTORY_EXEC_PHASE=0` (`record/exec_phase.rs`) | on | `exec_phase.{bank_wait,record,pre_submit,submit}.{count,sum_us,max_us}` and a log line (first 16) for a step over 500 ms. 4 `Instant::now()` per submission. |
| `VICTORY_DUMP_AT_LEAD_S` (`settled::timed_window_open`) | **8** (`0` = old: every submission walked) | with `--dump-at t:..` only submissions from 8 s before a dump time are recorded into the frame dump; the dump frame is unchanged. Without a `t:` list (settled, world, frame dump, bare `VICTORY_PASS_TARGETS`) nothing changes. Also gates the pass-target readback of periodic `--screenshot`s (stale metas outside the window). |

## 4. The 54 ms/frame "prep/hold before the lane turn" of plain w134 side 0

Of 7,590 queued submissions that waited > 1 ms for the release worker (339 s summed, steady half of the timeline), 87-88 % of that time
overlaps another submission's own issue work (head-of-line behind the single worker: the same in w134 plain 3 and w132 plain 6; script in the
scratchpad of this change): by phase of the issue that was ahead, **issue prologue 52 %**, slot wait 33 %, execute 17 %, lane turn 5 %. The prologue
(`issue()` entry to the lane-turn wait: `args_snap`, `frame_dump::record_submission`, `framecap`, `table_watch`) is ~0 in a run without
`--dump-at` (w123-ab: no `at-*` dir, mean 1 us) and mean 1.0-1.1 ms, 5 % of submissions > 5 ms (mean 15 ms), ~16 ms/frame in every `--dump-at`
run (w131, w132, w134): `--dump-at` sets `VICTORY_PASS_TARGETS`, which walks every submission's commands into the frame-dump state on the issue
path. That is our tooling serialising the path, not the title's order. `VICTORY_DUMP_AT_LEAD_S` removes it. The remaining 12 % of queued waiting
(hold/worker wake) and the slot wait are the title's order and the ring.

## 5. `--ab-live` sides for the GPU runner

Same env and flags as w134-shadow (`--window --seed-data ~/.cache/victory/data --max-rss 20480 --for 90`, `--dump-at 66`, warm, no re-warm;
`VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1 VICTORY_GPU_TIMESTAMPS=1 VICTORY_PIPELINE_STORE=binary VICTORY_RAYTRACING=off ...`):

```
--ab-live 'plain,VICTORY_DEVMEM_BACKLOG_STALL_MS=0,VICTORY_DUMP_AT_LEAD_S=0,VICTORY_QUEUE_OVERLAP=8,VICTORY_QUEUE_OVERLAP=8;VICTORY_DEVMEM_BACKLOG_STALL_MS=0,VICTORY_VRAM_SHADOW=1;VICTORY_VRAM_SHADOW_SMALL=1;VICTORY_VRAM_SHADOW_MIN_KIB=128,VICTORY_VRAM_SHADOW=1;VICTORY_VRAM_SHADOW_SMALL=1;VICTORY_VRAM_SHADOW_MIN_KIB=128;VICTORY_DEVMEM_BACKLOG_STALL_MS=0' --ab-skip-warm
```

Read: `devmem.backlog.{cut,bound,max_us}` (cut > 0 on the sides that had the cycle), `devmem.svc.slow_answers` and `answer_us_max` (expect 0 / < 300 ms),
`xqueue.max_hold_us` and the `a hold outlived` lines (expect none), `exec_phase.*.max_us` (names the step if a stall remains), `execute`/`stamp` p99 and max
(`t.execute.all.max_us` < 0.5 s), steady fps of the depth-8 side against plain (replay K=8 says -30 ms/frame of 182), `perf queue anatomy` prep/hold on
`plain` against `VICTORY_DUMP_AT_LEAD_S=0` (expect ~54 -> ~35 ms), the lit-world line and `shown.png` unchanged, `slice_overwrites_inflight` 0, no Xid.
