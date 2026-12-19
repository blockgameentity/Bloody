# GPU idle that is ours: the submit path (2026-12-19, CPU-proved only, nothing GPU-run)

Read from `w108-pic` (plain, 36 s steady window, 173 frames, 208 ms/frame) and `w113-ab` (newer build, 123 ms/frame).

| | w108 | w113 plain |
|---|---|---|
| GPU idle | 111.8 ms/frame | 40.8 |
| title (nothing handed over) | 55.7 | 27.3 |
| our path | 51.8 (prep/hold/turn 36.5, record+submit 15.3) | 11.5 (prep/hold/turn 3.8, record+submit 7.6) |
| driver latency | 4.4 | 2.0 |
| replay K=3 / 4 / 8 / inf | 208 / 202 / 181 / 154 | 123 / 120 / 111 / 83 |

* **Turn** (`lane_order` ticket, 35 ms/frame in w108) is queueing behind a submission that sits in its slot wait; the worker holds
  the turn through slot_wait. Later submissions' slot-wait targets complete later anyway, so it is not extra latency.
* **Slot wait** (51 ms/frame in w108, 1.9 submissions of ~27 ms): the count-based look-ahead cap (submission k waits for k-3). One-list
  submissions take a whole bank each, so three tiny submissions fill the ring while the GPU is busy with a 16-24 ms one.
  The unit is wrong (submissions, not lists), the title thread blocks while the GPU is not dry.
* **Holds** (`xqueue.holds`, `value_wait.unmet`) are the console's cross-queue waits: a held graphics list waits for a label a later compute
  list writes. None found that the console does not have.
* Not explained: a 6-7 ms prologue before `issue_start` and a ~12 ms hole between two segments of one call. New S-line fields
  `plan_us` (call to planned) and `entry_us` (call to `issue()`), read by the `issue path` line, split them.

## Switches (all runtime, no warm, default = old behaviour)

* `VICTORY_QUEUE_OVERLAP=4..8`: ring depth up to `overlap::MAX_DEPTH` 8 (was clamped at 4; the other rings are sized for 8).
  With `VICTORY_SUBMIT_ASYNC=1` keep `VICTORY_SUBMIT_ASYNC_MAX_SUBS<=48` (`sanitize_publish::GENERATIONS` 64).
* `VICTORY_SUBMIT_MERGE=1` (`_MAX_LISTS`, default 24): adjacent *unissued* submissions of one queue and lane join into one ticket
  (lists, slices and their later bottom-of-pipe writes in order; not across a Wait/Signal, a value-wait submission, skinning events, tile ledgers
  or another title queue kind). Makes the bank cap count lists instead of 1-list submissions. Only acts on a backlog, so best with
  `VICTORY_SUBMIT_ASYNC=1`. Counters `xqueue.submits_merged`, `xqueue.submit_lists_merged`.
* `perf queue` lines: `prep/hold/turn X = before the turn Y + lane turn Z`, and `issue path per frame` (inline vs queued, plan / hold+backlog+worker wake / prologue).

## `--ab-live` sides (plain warm cache, `VICTORY_GPU_TIMESTAMPS=1`, no re-warm), two replicates each

`plain`, `VICTORY_QUEUE_OVERLAP=6`, `VICTORY_QUEUE_OVERLAP=8`, `VICTORY_SUBMIT_MERGE=1`,
`VICTORY_SUBMIT_ASYNC=1;VICTORY_SUBMIT_MERGE=1`,
`VICTORY_SUBMIT_ASYNC=1;VICTORY_SUBMIT_MERGE=1;VICTORY_QUEUE_OVERLAP=6;VICTORY_SUBMIT_ASYNC_MAX_SUBS=48`.
Read: `perf queue` anatomy (idle, prep split, slot wait), `issue path`, merged counters, `slice_overwrites_inflight` (must be 0), `fence_async.*`,
Xid, and the picture. Expected, optimistic (replay): depth 8 about -12 ms (w113) to -27 ms (w108)/frame.
