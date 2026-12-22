# Submit path and GPU idle gaps (2026-12-22)

Data: `target/loop/w232-pcf-quarantine` (read only). Everything here is read from that run and CPU tests; no GPU run.

## The frame

`perf queue` anatomy: GPU busy 55.4 + idle 18.5 ms/frame = title 10.1 (nothing handed over) + our path 7.7 + driver 0.7.
The per-submission split added here (another window of the same run) reads busy 58.0 + idle 19.3 = title 10.0 + our path 8.6
(before the lane turn 6.6, of which queued 6.4; record+submit 1.5; slot wait 0.4) + driver 0.8.

Critical path 73.8 ms/frame: job hooks 34.2, job title 21.2, GPU-wait 9.0 (GPU busy 8.5, idle 0.5), submit hooks 5.6, wake 1.7.

### Title waits and GPU idle, by owner

| place | ms/frame | whose | cut |
|---|---|---|---|
| title has handed nothing over | 10.1 idle | title CPU phase (with our hooks inside it: `table_stamp` 11.2, list record 16.5 on the path) | not the submit path |
| submissions held by in-list value waits (~13 holds/frame) | part of "queued" 5.8-6.4 | title's ordering | keep |
| **`vkFreeMemory` + unpin of retired imports on the submitting thread** | **~2.4 of the idle, ~4 of the thread** | ours | **this change** |
| recording lists on the one release worker | ~4.9 of the idle | ours | next |
| slot wait | 0.3 idle | ours | none |
| record+submit between two submissions | 1.4 idle | ours | with the recording cut |
| driver latency | 0.7 | driver | none |

### The `+0x74fb0c27` wait

The render thread's `Sleep(0)` loop (`game_scarlett_master.exe+0x4fb0c27`) on an `ID3D12Fence` value of the graphics queue
(address `0x200079a0010` in this run: our `Fence.value`). GPU completion ends it: `fence-async` publishes, and the spin exits
in the same millisecond as the value write, so publication latency is the thread wake (~15 us). Of its 8.4 ms/frame on the
path, 8.5 ms (all waits of the kind) is GPU busy and 0.5 idle: **it waits for the frame's GPU work, not for publication.**
Splitting a submission at a label or publishing earlier cannot shorten it; less GPU time can, and so could running work on a
second queue (the title's four compute queues share our one lane, `VICTORY_ASYNC_COMPUTE` off; not evaluated here).

### One steady frame

Frame 17526 of the run (74.9 ms between presents, 54 submissions, chosen for near-average idle). "call" and "issue" are CPU
ms from the previous present; "gpu start" is on the GPU's clock from the frame's first mark (the two clocks are not joined).
Issue runs ~80-90 ms after the call: the submissions queue behind the title's value waits and the ones before them, so the
CPU submit side runs more than a frame behind the calls.

```
frame 17526: 74.9 ms between presents
   call ms  value   lists | issue-start ms  slot-wait  rec+sub | gpu start  gpu ms  gap before | behind
      4.41   77217     1 |         88.30       9.95     0.40 |     0.00    0.00       0.00 | 7
     13.86   77218     4 |        100.83       6.67     1.33 |     0.02    1.32       0.01 | 5
     23.29   77219     2 |        110.65       0.00     0.11 |     1.35    0.01       0.02 | 6
     13.44   77220     1 |        110.81       0.00     0.11 |     1.38    0.29       0.02 | 7
     13.33   77221     0 |        110.98       0.00     0.01 |        -       -          - | 8
     13.53   77222     1 |        111.05       6.12     0.61 |     1.69    0.11       0.02 | 7
     13.49   77223     1 |        117.92       0.00     0.14 |     1.81    0.11       0.01 | 8
     23.29   77224    19 |        118.13       1.96     1.90 |     1.94    3.69       0.02 | 8
     13.60   77225     1 |        122.31       0.00     0.24 |     5.65    0.11       0.01 | 7
     13.56   77226     1 |        122.63       0.00     0.12 |     5.77    0.11       0.01 | 8
     13.65   77227     1 |        122.82       0.75     0.36 |     5.90    0.11       0.02 | 4
     13.62   77228     1 |        124.07       0.00     0.21 |     6.03    0.11       0.01 | 4
     41.92   77229     5 |        124.36       0.00     0.28 |     6.44    0.74       0.31 | 5
     13.72   77230     1 |        124.74       0.00     0.15 |     7.20    0.11       0.01 | 6
     13.69   77231     1 |        124.95       0.00     0.15 |     7.32    0.11       0.01 | 7
     13.77   77232     1 |        125.16       2.65     0.18 |     7.66    0.10       0.23 | 5
     13.75   77233     1 |        128.37       0.00     0.26 |     7.88    0.11       0.12 | 4
     41.92   77234    15 |        128.75       0.00     1.96 |     8.52    7.28       0.52 | 0
     13.81   77235     1 |        136.30       0.00     0.31 |    15.86    0.11       0.06 | 1
     13.79   77236     1 |        136.79       0.00     0.12 |    15.99    0.10       0.01 | 2
     13.84   77237     1 |        136.98       0.00     0.10 |    16.10    0.10       0.01 | 3
     13.82   77238     1 |        137.13       0.00     0.09 |    16.22    0.10       0.01 | 4
     23.15   77239     1 |        137.35       0.00     0.75 |    16.34    1.48       0.01 | 3
     41.92   77240     2 |        144.84       0.00     0.35 |    23.52    0.01       5.71 | 0
     42.77   77241    11 |        145.37       0.00     1.59 |    24.69    2.76       1.15 | 0
     41.57   77242     1 |        147.09       0.00     2.50 |    27.46    1.14       0.01 | 0
     43.19   77243     1 |        149.77       0.00     0.39 |    28.99    0.00       0.40 | 1
     41.83   77244     0 |        150.21       0.00     0.01 |        -       -          - | 2
     43.19   77245     2 |        150.33       0.00     1.42 |    29.64    0.54       0.65 | 0
     41.83   77246     1 |        151.81       0.00     1.58 |    31.24    1.37       1.06 | 0
     43.19   77247     4 |        153.54       0.00     0.74 |    32.62    0.72       0.01 | 1
     43.19   77248     2 |        154.48       0.00     0.32 |    33.36    0.19       0.01 | 1
     43.19   77249     2 |        154.88       0.00     0.28 |    33.56    0.22       0.01 | 2
     43.19   77250     2 |        155.21       0.00     0.40 |    33.79    0.43       0.01 | 2
     43.19   77251     2 |        155.65       0.00     0.35 |    34.24    0.65       0.01 | 1
     43.19   77252     2 |        156.05       0.00     0.30 |    34.90    0.14       0.01 | 1
     43.19   77253     2 |        156.40       0.00     0.41 |    35.05    0.24       0.01 | 2
     43.19   77254     1 |        156.87       0.00     0.62 |    35.76    0.32       0.47 | 0
     43.19   77255     3 |        157.53       0.00     0.56 |    36.10    0.31       0.01 | 1
     43.19   77256     2 |        158.15       0.00     0.31 |    36.42    0.26       0.01 | 1
     43.19   77257     2 |        158.51       0.00     1.22 |    38.25    0.40       1.57 | 0
     43.19   77258     1 |        159.81       0.00     0.09 |    38.66    0.00       0.01 | 1
     43.19   77259     1 |        159.96       0.00     0.07 |    38.68    0.00       0.01 | 2
     73.02   77260    10 |        160.09       0.00     0.47 |    38.70    0.62       0.01 | 3
     73.33   77261     2 |        160.66       0.00     0.50 |    39.33    0.45       0.01 | 1
     72.75   77262     0 |        161.27       0.00     0.01 |        -       -          - | 2
     73.33   77263    14 |        161.34       0.00     1.45 |    40.49   13.77       0.72 | 0
     73.33   77264     8 |        162.85       0.00     1.00 |    54.28   10.04       0.01 | 1
     74.14   77265     2 |        164.03       0.00     0.10 |    64.34    0.01       0.01 | 2
     72.75   77266     1 |        164.18       0.00     0.31 |    64.36    0.25       0.01 | 3
     74.19   77267    17 |        164.59       0.00     1.34 |    64.62    8.94       0.01 | 4
     72.86   77268     1 |        166.07       0.00     0.09 |    73.58    0.46       0.01 | 5
     74.19   77269     7 |        166.20       0.00     0.48 |    74.05    2.86       0.01 | 6
     74.69   77270    19 |        166.78       0.00     0.75 |    76.92    1.82       0.01 | 7
```

## The cut: retired imports are freed off the submitting thread

`issue` dropped what `take_due` found due inline (`issue.free_retired`). In the 60 s steady window of w232 the single
submitting thread (`xqueue-release`) spent 3247 ms there (2671 ms in 379 calls over 2 ms, 2611 ms CPU, max 130 ms) ~ 4
ms/frame; the title's own thread 569 ms more. 1.95 s of the window's 14.3 s of GPU idle lies under those spans (~2.4
ms/frame); one 34.7 ms GPU gap at 06:37:07 was one 33.9 ms burst.

`VICTORY_RETIRE_FREE_THREAD` (default on, `=0` = old; `victory-gpu/src/remap_free.rs`): the drop goes to a `retire-free`
thread; past 4096 waiting things the caller frees its own batch.

**Ordering.** What may be freed is decided by `take_due` under the submission's locks, unchanged (retire margin, both
timelines, the `xqueue` gate, the guard table without the range published). Only the drop moves, and only later. The one
drop that is not moved is a piece of memory another owner still holds (`Deferred::Shared`): queued, its reference count
would make that owner's own retirement read "shared", skip the guard table and free the memory at once while the table still
admitted it (the w193 `READ_INVALID` class). It is one reference count, dropped by the caller as before.

Tests (`remap_free_tests.rs`):
- `nothing_is_freed_while_the_gpu_may_still_read_it`: 40,000 random steps of issue / retire / GPU progress / take on both
  timelines; every drop, on the free thread, checks the GPU is past what had been issued at retire, and for guard-table
  memory also past what had been issued when it left the table; everything is dropped exactly once.
- `a_shared_owner_is_let_go_by_the_caller_even_while_the_free_thread_is_busy`.
- the slow-free, cap, drain and due/not-due tests.

**Expected:** ~2 ms/frame less GPU idle (at most 2.4) and ~4 ms/frame off the submitting thread; fps follows only as far as
the thread is on the critical path. **Not proved:** live ms; whether `vkFreeMemory` on another thread contends inside the
driver with `vkQueueSubmit` and gives part of it back.

**To prove on the GPU:** A/B `VICTORY_RETIRE_FREE_THREAD=0` with `VICTORY_GPU_TIMESTAMPS=1 VICTORY_CRIT_PATH=1`; compare
`perf queue    anatomy` ("our path"), the `before the turn` line, `issue.free_retired` in the crit path, and
`phys.retire_free_{handed,inline,us,max_us}` beside `phys.deferred_*`.

## Also in this change (harness only)

`perf queue    before the turn` splits the gap time before the lane turn into the call's own work, queued (hold, backlog,
release worker) and issue prologue; crit-path spin events print the address and target.

## Parallel recording: already built; the remaining cut is not worth building (step 1, 2026-12-22)

**Correction.** An earlier version of this file said recording overlapped ~4.9 ms/frame of GPU idle and named parallel
recording as the next cut. Overlap is not cause (one worker is nearly always recording something), and recording of a
submission's lists is already parallel. The causal figure is the anatomy's `record+submit 1.4` ms/frame.

**What exists** (`c50c7193`, in w232's build `b8a0cfa65`): a submission with >= 2 non-empty lists and >= 64 commands records
them on a `vk-record` rayon pool (2..8 threads, not pinned, so they share cores with the title's job threads), one command
pool per ring slot, after a serial layout pre-pass (`Stream::plan_layouts`), and submits them in order in one call.

### What `Stream::record_with` carries between the streams of a submission

One stream is one command buffer and one title list.

| state | scope | for parallel recording |
|---|---|---|
| image layouts and last writers (`target_layout::LAYOUTS`, compute/graphics epochs) | global | fixed up front: `plan_layouts`, then `commit_layouts` |
| pending barriers, `dirty` work stages | stream (`dirty` starts as ALL) | nothing carried |
| open pass, reopen, skipped clears, held bind/sets, last bind/sets/viewport/scissor, stencil ref, copy runs, viewport trail | stream | nothing carried |
| descriptor-buffer bindings (`CommandBindState`) | command buffer | nothing carried |
| indirect clamp plan and replay | stream | nothing carried |
| clamp scratch ring cursor and statistics slots | global, locked | allocation order differs, so buffer offsets differ; the ring-wrap barrier goes to whichever stream wrapped (not examined further) |
| barrier ranges / elision plans | stream | nothing carried |
| timestamps, breadcrumbs | per ring slot | nothing carried; `ptr_pagedir::prologue` goes in the first list |
| hazard state, slice stamping, taint | not touched: they are `victory-gpu` state, settled before the streams reach the recorder | nothing carried |

### How much recording a submission has (w232, second half, 765 frames; `exec` = record + pre-submit + `vkQueueSubmit`)

| lists in the submission | subs/frame | lists/frame | exec ms/frame | mean ms |
|---|---|---|---|---|
| 0 | 3.0 | 0 | 0.06 | 0.02 |
| 1 | 19.9 | 19.9 | 6.44 | 0.32 |
| 2-3 | 9.1 | 18.3 | 4.83 | 0.53 |
| 4-8 | 3.6 | 20.8 | 3.16 | 0.87 |
| 9-16 | 3.1 | 38.0 | 3.51 | 1.13 |
| 17+ | 4.1 | 81.9 | 6.86 | 1.69 |
| all | 42.8 | 179 | 24.9 | |

Record is 78 % of the three phases (`exec_phase.*`, whole run: record 23.9 s, pre-submit 4.4 s, submit 2.5 s). w232 does
not record time per list, so how a multi-list submission's time is spread over its lists is **not known**.

### Best case

- Splitting by stream: **0**, it is in the tree.
- Critical path: `execute` is 2.9 of 73.8 ms/frame, so recording on the path is at most ~2.3 ms, and that is with the lists
  already side by side. Only splitting *inside* a list could cut it: it needs a pre-pass that replays the whole per-stream
  state above (most of `record_with`) to find each piece's starting state. Cutting the path's longest recording in two,
  free of pre-pass and seam cost, gains at most ~1.1 ms; four ways ~1.7 ms; real figures are lower and unmeasured.
- GPU idle: `record+submit` 1.4 ms/frame of idle (so <= ~1.1 ms of recording), and the path has only 0.5 ms of GPU-idle
  wait. Submitting a submission's first lists early is bounded by the same figure.

**Verdict: not built.** A realistic gain is below 1 ms/frame. To reopen it, first count record time per list (longest list
of each submission vs the sum); if the longest lists carry most of the path's 2.3 ms, splitting inside a list is the cut.

Smaller, unexamined: pre-submit is 14 % of `exec` (`pre_sparse` 2.8 s, `pre_urgent` 1.5 s of the run, the latter with a
247 ms worst case), <= ~0.4 ms of the path.

## Tests run (CPU, `.swarm/slot`, on the merge 8b66d28f)

- `cargo nextest run -p victory-gpu --no-fail-fast`: 1790 run, 1788 passed; the 2 failures are timing assertions in untouched
  files (`desc_trace` cost, fence wake latency) under build load, and both pass in the rerun below.
- `cargo nextest run -p victory-harness --no-fail-fast queue_timeline critpath`: 64 of 64.
- After tightening the ordering tests: `cargo nextest run -p victory-gpu remap` + those two: 31 of 31.

### What the ordering tests catch (each mutation applied to `remap.rs`, then reverted)

| mutation | fails |
|---|---|
| graphics or compute bound one early | random test, exact-bound test |
| retire margin one short (255) | both |
| second wait after leaving the guard table, graphics or compute one early | both |
| shared part queued to the free thread instead of dropped by the caller | shared-owner test |

The table-publish condition is covered by the older `remap::tests::a_free_waits_for_both_timelines_and_the_published_table`,
not by these.

### The first version's "3 of 6,678 freed early"

A test bug. It called `note_issued(counter.fetch_add(n))`, which passes the value *before* the add, while the guard-table
double recorded the counter itself at unlist time: one step more than `remap` had ever been told. Replayed with that counter
restored: 1773 flags, all guard-table memory, all with the GPU past everything the code was told and short only of the test's
counter. Only 3 showed originally because the drop was checked on the free thread after the test had moved the GPU on; the
random test now drains after every take, so a late free cannot hide an early decision.
