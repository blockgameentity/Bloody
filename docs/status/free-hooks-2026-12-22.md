# Free hooks: can the title's own CPU code reach 60 fps here? (2026-12-22)

A diagnostic, **not run on a GPU yet**. `VICTORY_FREE_HOOKS=t:<seconds>[:<length>]` (default off). It is the "null
recording load" that `frame-budget-2026-12-22.md` names as the measurement that settles the CPU ceiling.

## Run it

```sh
scripts/load w233-free VICTORY_FREE_HOOKS=t:60:20
```

One load of about 85 s: 60 s normal from the first present, 20 s of the window, then the soak stops the run on the
`free hooks: window done` line. **In the window the game window keeps its last picture. It is not hung.** Run it on a
quiet machine like any timing load. Use a length of 20 s or more (thread snapshots come every 5 s).

The window starts at the first `Present` at least `t` seconds after the first one whose frame made 200 or more draw and
indirect calls (`VICTORY_FREE_HOOKS_MIN_DRAWS`). If the world is not up by then it waits, and the log says so.

## What happens in the window

| | |
|---|---|
| draw, dispatch, `execute_indirect`, `set_*`, root arguments, table stamping, barriers, syncs, copies, clears, `Close` bookkeeping aside | the method returns at once (it counts the call) |
| `Reset`, `Close`, queries, `ResolveQueryData`, bottom-of-pipe writes, value waits, upload memory | unchanged: the title reads them back or waits for them |
| `ExecuteCommandLists` | one empty stream per list: no command reaches the GPU. Value waits and label writes go through the same segment planner as ever, in recorded order. Deferred stamps of older lists are still joined. No root block is published, no bind injected |
| queue `Signal` / `Wait`, fences, `Present` | unchanged; `Present` skips the window blit, screenshots and dumps |
| descriptor, resource, mapping and file hooks | **unchanged** (they are not record or submit hooks) |

It flips only inside `Present`. A list takes its method table when it is made or `Reset`, so a list open at the flip
records normally to its end. Its submission then arrives in the window and is dropped **whole**. So nothing the GPU
runs can read a descriptor or argument that was not stamped: it is given no command at all. Work already queued before
the flip was recorded and stamped normally. Our own uploads (textures made from new descriptors, tile copies) run on.
The run never returns to rendering.

## Read `report.txt`

Every `perf ...` and `score` line is of the **normal part only** (the log, thread snapshots and timeline are cut at the
flip). The window has its own block:

| line | what |
|---|---|
| `free hooks` | how long the window was |
| `free normal` | the last 10 s before the flip: fps, frame ms mean/p50/p90/p99/max, the title's calls per frame by kind |
| `free window` | the same for the window, its first 2 s left out |
| `free frame` | mean frame, normal -> free, and **calls per frame free/normal** |
| `free threads` | CPU ms per frame of each busy thread in the window |
| `free crit ...` | the critical path of the window, same categories as `perf crit` |

**Check the calls ratios first.** `draws`, `indirect`, `dispatches`, `state` near 1.00 mean the title did the same work.
Well below 1 means it did less (see readbacks) and the window's frame time is optimistic.

`F` = `free window` mean frame time:

| result | verdict |
|---|---|
| `F` <= 14 ms, ratios near 1 | **Refutes a title CPU ceiling below 60.** The title and the HLE left in place fit 60 fps with at least 2.7 ms to spare for our hooks on the path |
| 14 < `F` <= 16.7 ms | not above the ceiling, but our hooks would have under 2.7 ms: 60 is in doubt |
| `F` > 16.7 ms and `free crit` shows more than 16.7 ms of **title running** on the path (the `job title` / `title on the path` run figure) | **Supports a CPU ceiling** with today's thread schedule: 60 fps needs title code made faster (patches, better scheduling) |
| `F` > 16.7 ms, mostly blocked, runnable, `Sleep`, value wait or fence time | proves nothing about the title: the floor is ours. Name the wait in `free crit` and cut it |
| `F` sits on exactly 16.7 or 33.3 ms with idle threads | suspect a frame limiter (the title's own, or one we answer); find it before judging |

Nothing of ours paces frames in this load (`VICTORY_FRAME_INTERVAL_MS` unset, mailbox present).

## What the title reads back from the GPU, and what stale data does

| read back | in a normal run | in the window |
|---|---|---|
| occlusion and binary occlusion queries | already made up (2^20 samples, visible) | the same |
| pipeline statistics | zeros | the same |
| timestamps | the CPU clock when the list is done | the same, but "GPU time" spans are near 0. A title that scales work by GPU time does more, not less |
| label writes and fence values | written when the GPU passed them | written in the same order, sooner |
| indirect arguments and counts | GPU only | unused |
| readback buffers (`CopyBufferRegion`, `CopyMemory`, texture copies) | copied by the GPU | never copied: the last normal values stay |
| buffers shaders write that the CPU reads directly (culling feedback, exposure, streaming and texture feedback) | GPU writes | never written: the last normal values stay; a buffer new in the window reads zeros or old bytes |

The camera is still (the pad script stops at 24.5 s), so last values are close to what a live GPU would write. The risk
is a zero count read as "nothing visible" or "nothing to stream", which is **less** title work. The calls ratios catch
the first; a lower `tex-prep`/`dstorage` thread cost in `free threads` hints at the second.

## What it still would not prove

* Nothing about the GPU: it is idle. Nor about ray tracing (`scripts/load` runs with it off).
* `F` is an **upper bound** of the title alone: descriptor creation, resource and mapping hooks, our queue emulation,
  fence publication, thread wake-ups and one empty submission per cut remain inside it.
* It is also no promise that the title runs this fast **with** our hooks and the GPU live: cache, SMT, memory bandwidth
  and core contention from our threads slow the title, and w232's data show the same title code costing 8.7 to 19 ms a
  thread across runs.
* One still scene on one machine. `F` under 16.7 ms does not say 60 fps is reachable, only that the title's code is not
  what forbids it.
* Readbacks are stale, as above.

No frame time is predicted. The nearest datum (w232): 13.35 ms of title running on the job thread's share of a 73.8 ms
path, which is one chain of today's schedule and not a floor.

## Code

`victory-gpu/src/free_hooks.rs` (switch, flip, statistics), `free_hooks/submit.rs`, `list/free_hooks.rs` (the method
tables); one branch each in `queue.rs` and `queue_present.rs`, two in `list.rs`. Harness:
`victory-harness/src/free_hooks.rs`. With the switch unset, lists have the original method table and the other
branches read one atomic.

## Proved on the CPU (no device)

* Every replaced slot holds the original method it stands for, in both list layouts; no other slot moves.
* With the switch off the original table is used. The counted table (before the flip) records the same stream as the
  original over random call sequences (draws, dispatch, viewport, scissor, stencil, barrier, root constant, topology).
* A list open at the flip records on; after `Reset` it records nothing.
* The window starts only at a present, past the time, with the world drawn; ends once; never returns.
* 500 random submissions of label writes and value waits with empty streams: every write handed over once, in recorded
  order, with no command, and none after an unmet wait before the queue holds for it.

**Not proved:** the whole free submission on a device (`record::shared` needs one), that the title keeps running for
20 s without its readbacks, and that no hook outside the list's table reaches the GPU with title work.
