# `VICTORY_LABEL_JOIN`: holds on title labels end at the writer's issue, with a GPU wait on its point (2026-12-20, CPU-proved only)

Baseline: `target/loop/w198-plain-warm` (10.9 fps, GPU busy 56 %, idle = title 17.5 + our path 21.1 ms/frame, 20.1 of it "before the turn").
No GPU run was made for this change. Runtime switches only: no translator change, no warm.

## Cause: what was dead, and what was not the problem

1. **The label path was off.** `xqueue.label_points|label_joined|label_released` were 0 because `Model::precise` (the label-point
   path of `model/labels.rs`) was set only by `VICTORY_LABEL_POINTS=1`, default off since w141 ("changes nothing on a single lane").
   With it off `Live::label_issued` is a no-op, no point is ever recorded, `resolved_by_signal` stays 0 and a met wait is skipped.
2. **Holds were not waiting for the GPU or for a poll to see memory.** `crate::list::label_value` (what the poll reads) returns
   `fence_async::in_flight(addr)` first, and `queue_issue::issue` notes the writer's values in flight *before* it applies the writes. So
   a poll-ended hold ends within one poll period (250 us) of the writer's **issue**, not of its execution. The 2.1 ms mean age of the
   4,628 poll-ended holds is how long the title took to submit the writer's list (`value_wait.other` 8,480 + `none` 3,169 of
   11,649 unmet waits: the writer's list was not submitted yet). No change here can shorten that: the console runs the queues
   concurrently, the title submits them one after another.
3. **A real mismatch, found while reading the matching: label fences are keyed by address *and width*.** `ValueWait::hold()` names
   `label_fence(addr, wide)`; `queue_issue` told `label_fence(at, bytes == 8)`. Every sampled wait of w198 is 64-bit
   (86 of 86 `value wait unmet` lines `wide=true`), and the title's usual label write is `write32` (4 bytes; the logged `S@` events sit
   4 bytes apart). A 32-bit write never touched the 64-bit fence the waiter held on, so those holds could only end by the poll
   (`cpu_reached` matches by fence id). **Not proven from w198**: the log has no writer width; the new counters
   `label_writes_w32`, `label_holds_w64`, `label_cross_released` settle it on the next load.
4. **What the CPU poll costs, honestly:** a hold the poll ends instead of the issue ends at most 250 us late (mean ~125 us). The
   larger numbers are downstream of the hold's end: `release_lag` 1,784 us mean (the single `xqueue-release` worker picks the ended
   hold up, and it may be inside another submission's slot wait) and the title's own writer timing. This change cannot make the
   writer arrive sooner.

## What changed

* `VICTORY_LABEL_JOIN` (**default on**, `=0` = the old CPU release; `VICTORY_LABEL_POINTS=0` does the same, `=1` is now the default).
  * Every label write records the point (lane, timeline value) of the submission that carried it, at its issue
    (`Live::label_written`, called from `queue_issue::issue` for each `Written::Value`). A hold it meets ends at once, carrying that
    point (`resolved_by_signal`, `label_released`). A wait made later finds the point (`label_resolved_at_wait`) and never holds.
  * **Width-independent matching.** The write tells both fence ids of its address: its own width with its value, the other width with the
    value a wait of that width reads now (`label_value`: a 32-bit write seen by a 64-bit wait with memory's high half, a 64-bit write by a
    32-bit wait as its low half). `label_cross_released` counts holds ended through the other id.
  * **GPU wait on the writer's point, also on one lane** (`VICTORY_LABEL_JOIN_WAIT`, default on, `=0` off): `Model` keeps, per title
    queue, the part of its position that came from labels (`Queue::lbl`) and gives the next ticket `waits[own lane] = lbl[lane]` when the
    lane has not waited that far (`Lane::own_after`; Vulkan: a wait's second scope covers every later command in submission order, so one wait
    covers later submissions of the lane). `queue_issue::issue` already turned `waits[l]` of either lane into timeline semaphores
    (`wait_sem`). Before, `waits` held the *other* lane only, so on the default single lane nothing ordered the waiter's execution after
    the writer's bottom-of-pipe write except in-order submission. Counter `label_gpu_waits`.
  * `value_hold::submit_planned`: a wait whose writer is issued but not yet visible in memory (`label_known`) is joined, not cut and
    held (it used to flush a segment for it, then hold). Only with label points on.
  * Bounded: label fences are dropped when more than 65,536 exist (those nothing holds); a dropped label falls back to the CPU's value.
* Counters (`xqueue.*` in `counters-*.json`):
  `label_writes`, `label_writes_w32`, `label_points`, `label_cross_points`, `label_released`, `label_cross_released`, `label_joined`,
  `label_resolved_at_wait`, `label_gpu_waits`, `resolved_by_signal` (holds ended by a writer's point), and the holds that still fall to
  the poll, by reason: `label_hold_no_writer` (no write ever recorded for the label: a CPU write, or a list not issued yet),
  `label_hold_value_pending` (older writes seen, the wanted value not issued), `label_hold_label_off`, `label_hold_fence` (an
  ordinary fence `Wait`), plus `label_holds_w64` (holds on a 64-bit label). New in `release.rs`: `release_busy_n` / `release_busy_lag_us`
  (hold endings that found the release worker inside another submission, and their lag), beside `release_n` / `release_lag_us`.
* Files: `model/labels.rs` (point/join/GPU wait/classification, 172 lines), `live/labels.rs` (switches, `label_written`, counters),
  `live/release.rs` (release-lag counters, moved out of `live.rs`), `value_hold.rs`, `queue_issue.rs`; the model's inline
  `merge_tests` moved to `model/merge_tests.rs` (`model.rs` 594 -> 558 lines).

## Proof (CPU)

`record::xqueue::label_join_tests` (9) and `value_hold::tests` (+1); 1,582 `victory-gpu` tests pass (the two known flaky ones did not fire).
* a waiter carries a GPU wait on the writer's value on one lane (`[4,0]`), none with the wait switch or the label switch off;
  a wait an earlier submission made covers later ones and other queues; a later writer raises it;
* a hold ends at the writer's issue with the writer's point (`[2,0]`, not graphics 3) and is counted `resolved_by_signal`, not `_cpu`;
* a label with no known writer stays held until the CPU says so, joins no point, and is counted `no_writer` (`value_pending` for an older
  write, `fence`/`label_off` for the others);
* three queues, two lanes, three labels: each waiter is released by its own writer, in the writers' order, with its own point;
* **random title calls** (`random_title_calls_give_a_legal_order_in_every_mode`): 2 lane layouts x 3 modes (old CPU release, points,
  points + GPU wait) x 60 seeds x 500 steps of submits, label writes by queue 1-4 in order, CPU writes told or left to the poll, waits on
  planned writes not yet issued, worker steps and polls. Every mode: no waiter is issued before its label reached the value, queues
  issue in program order, every GPU wait names an issued value below the waiter's own, a waiter is ordered after its cross-queue writer
  (other lane always; own lane with the GPU wait), no deadlock. Requiring the own-lane wait in the modes that do not carry it fails the
  test (checked), so the check bites.
* `width::a_32_bit_write_ends_the_hold_a_64_bit_wait_made_at_the_writers_issue` (real `Live` + release worker): a 64-bit hold ended by a
  `write32` at the writer's issue, waits `[3,0]`, `poll_resolved` 0, `label_cross_released` 1; a 64-bit write ends a 32-bit hold.
* The earlier `label_tests` (6) and the 40-seed two-lane test still pass unchanged.

## Estimate for the w198 hold pattern (from its counters; not a replay: the log has no writer widths)

8,597 holds: 3,969 ended at a writer's issue by `cpu_reached`, 4,628 by the poll. Of the unmet waits, 27 % (`none`) had no recorded
writer, so about 2,300 of the holds are CPU-written or unknown labels and stay the poll's (`label_hold_no_writer`). The other ~2,300
poll-ended holds are the ones the width fix can move to the issue, **if** the writers are 32-bit (the counters say). Saving per moved hold:
the poll period, 125 us mean, 250 max, so **about 0.3 ms/frame at most** (2,300 holds over a few hundred frames). The
`waits[own]` GPU wait and the join of already-met waits do not shorten any hold either. **This change is not expected to recover the
21 ms/frame of idle or the 15 ms/frame of present waits.** What it does: removes the one place where a known writer was ignored, makes
the order a GPU fact (the semaphore) instead of an accident of submission order, and puts numbers on where the rest is. The remaining
levers are the title's writer arriving (not ours) and the release worker's pick-up (`release_lag` 1.78 ms mean x 5,172 endings):
read `release_busy_n`/`release_busy_lag_us` first; if most of the lag is endings that found the worker busy, a second release worker
(per lane order) or issuing a released ticket from the thread that ended the hold is the next experiment (not done: a title thread
would then take another queue's slot wait).

## Risk to check on the first run

* The GPU wait is a real ordering cost: a submission that waits for a label written by the previous submission of the lane cannot overlap it.
  If fps drops or `perf queue` gaps `serial` grow, `VICTORY_LABEL_JOIN_WAIT=0` isolates it (labels still join, no semaphore).
* Met waits are now joined through the model (a backlog item on a busy queue) instead of skipped: more model calls, none of them a hold.
* `VICTORY_ASYNC_COMPUTE=1` behaviour is the old `VICTORY_LABEL_POINTS=1` plus the own-lane wait.

## For the GPU runner (next single plain load, `VICTORY_GPU_TIMESTAMPS=1`, no warm)

```
--ab-live 'plain,VICTORY_LABEL_JOIN=0,VICTORY_LABEL_JOIN_WAIT=0' --ab-skip-warm
```
Read `xqueue.*` of the first side:
* `label_writes_w32` / `label_writes` and `label_holds_w64` / `holds`: the width hypothesis; `label_cross_released` = holds the old
  code left to the poll; `poll_resolved` should fall from ~54 % of holds to about `label_hold_no_writer` + `label_hold_value_pending`.
* `resolved_by_signal` > 0 and about `label_released`; `resolved_by_cpu` = what the poll and CPU calls still end.
* `label_gpu_waits` (semaphore waits added; expect well under `value_waits` 26k), `label_resolved_at_wait`, `label_evicted` 0.
* `release_busy_n` vs `release_n`, `release_busy_lag_us` vs `release_lag_us`: how much of the 1.78 ms pick-up is the worker being busy.
* Then `perf queue`: gaps `serial`/`starved`, `anatomy` (our path before the turn 20.1 ms), `xqueue.present_wait_us` (13.4 s), and the
  third side against the second for the cost of the semaphore.

## w199 live (2026-12-20, single plain load with label join + hook cuts r3; not an A/B)

11.0 fps, frame 91.5 ms, GPU 55.7 ms, busy 62 % (w198: 10.9 / 93.8 / 51.0 / 56 %). Host load 20-22.
Holds 8597 -> 4725; 4124 `resolved_by_signal` (label released at the writer's issue), 599 by the poll;
`label_writes_w32` 71k vs `label_holds_w64` 4725 (the width mismatch was real); 4543 GPU waits added;
release lag 1784 -> 37 us mean. Queue anatomy idle: our path 21.1 -> 9.6 ms/frame, title 17.5 -> 24.2.
Presents behind held work 15.4 -> 11.3 ms/frame. Next on the critical path: the title's chain (job threads
~25 ms/frame each, table_stamp 10.1 us/call live).
