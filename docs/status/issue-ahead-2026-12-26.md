# `VICTORY_ISSUE_AHEAD`: the release worker's recording, on more threads (2026-12-26)

Off by default. Runtime switch, no warm. CPU-proved only: no game load has run with it.

## Why

`xqueue-release` issues every submission, one after the other. w314 (second half): 42.5 submissions and 17.6 ms of
`execute` a frame, about 13.2 of it recording command buffers. That is a cap of ~57 fps whatever the GPU does. 97 % of the
submissions were already called when the one before them began to record, so there is something to record ahead.

## What a recording takes from the submissions before it

| state | where | what is done |
|---|---|---|
| image layouts, last writers, draw/dispatch epochs | `target_layout::LAYOUTS` | planned ahead (`Chain`), compared at the turn (`Entry::commit`) |
| binds, pass, dynamic state, dirty stages, elision, ledger, clamp plan | local to `Stream::record_with` | nothing: a list starts from nothing |
| entry steps (`VICTORY_BARRIER_ENTRY`) | local to a submission | planned as now, and only where it is recorded in parallel now |
| wide images, replaced and folded pipelines | tables read by handle | one change counter; a change behind a plan's back throws the recording away |
| clamp ring and its table | process-wide cursors | shared as between the lists of a parallel submission today: other offsets, same commands |
| timestamp pools | per ring slot | travel with the command buffer, swapped into the slot |
| page directory prologue, twin window, args snapshot, host RT, isolator, breadcrumbs, probes, draw stats, captures, compute lane | per queue or rewritten at issue | the switch does nothing while one of them is on |
| stamps, table mirror, guard table, taint, shadows, tile waits, sparse binds | host memory, not read by the recorder | stay on the worker, in order |

## How

Before the worker issues submission k it marks the ones behind it, up to `n` in the window with k (`crate::ahead::look`,
`Model::look_ahead`). It plans their layouts in order, on its own thread, and the `vk-record` threads record them into spare
command buffers. At the turn of a marked submission everything runs as before up to the recording. There `commit` compares every image
the plan read with `LAYOUTS`; if all are equal, the spare buffers change places with the ring's. If not, they are dropped
and the submission is recorded as without the switch; no new ones are marked until the window is empty.

The last item of a queue's backlog is never marked: a later call may still be merged into it, so merging is unchanged.

## What the pre-pass costs

`stream_plan_cost` (by hand, `--run-ignored all`; machine at load 60, best of 200, warm caches): 30-35 ns a command (2,148
commands of 12 lists: 74 us; a pass of 123: 3.8 us). Recording costs ~600 ns a command in w314 (~280 us for ~459 commands).
So about 6 %, ~0.7 ms of the 13.2 ms a frame. Colder caches live will make it more: read `ahead.plan_us`.

## What it can give

Replayed from w314's submission times, `execute` in ms a frame: 17.6 now; windows of 2 / 3 / 4 / 8: 14.7 / 13.1 / 12.0 / 9.9;
a sliding window with 2 recorders 7.4, with 4 recorders 5.5. Upper bounds: plan cost and value-wait holds are not in them.

## Read

`ahead.marked`, `ahead.used`, `ahead.discarded.{image,unplanned,world,failed}`, `ahead.overtaken` (a submission nobody planned for
went first), `ahead.plan_us`, `ahead.finish_us` (the worker recording or waiting for a recording). It is worth it only if `used` is most of
the submissions and `plan_us + finish_us` is far under the `record` phase of a run without it.

First load: `scripts/load <name> VICTORY_ISSUE_AHEAD=4`, against a plain one with `--vs`.

## Tests

`command::ahead::tests` (victory-vulkan) record random submissions both ways on a device that writes down every `vkCmd*` call
with its arguments (`device::mock`) and compare the logs and the layouts after each, also with images moved, freed and widened behind
the plan's back. Not covered: the indirect clamp's own dispatches (the mock has no buffer addresses).

Found on the way, not changed: `command/indirect.rs` asks the driver for `vkCmdDrawIndexedMultiEXT`; Vulkan calls it
`vkCmdDrawMultiIndexedEXT`, and both multi-draw prototypes there lack the `stride` argument. The four entry points are resolved
together, so by the source conditional rendering fails with them on a real driver.
