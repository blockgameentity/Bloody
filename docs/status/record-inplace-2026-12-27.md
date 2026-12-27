# `VICTORY_RECORD_INPLACE`: the longest list on the release worker (2026-12-27)

Off by default (`=1` on). Runtime switch, no warm, flippable with `--ab-switches`. Never run on a device.

## Why

`record/submit` is 15.5 ms a frame on `xqueue-release` in w433. From `exec_phase.*` (whole run, a submission):
record 236 us, `vkQueueSubmit` 49 us, the flushes before it 23 us; 41 submissions a frame. A parallel recording hands
every list to the `vk-record` threads and the release worker sleeps until the last one is done, so a submission with one
long list and a few short ones pays two hand-overs for nothing.

## What it does

The release worker records the longest list itself (`command::inplace`). Another list gets a task only if it holds 64
commands or more; shorter lists share one task if they hold 128 or more together, else the worker records them too.
Slots, lists, submit order and the calls in each buffer are unchanged.

## What it may give

Not measured. A guess, not a result: 10 to 50 us a parallel submission, 0.4 to 2 ms a frame of the release worker.
It does not shorten the longest list. `VICTORY_ISSUE_AHEAD` (`issue-ahead-2026-12-26.md`) is the larger lever
(w364: `execute` -55 %, frame unchanged because that scene was GPU-bound); this switch acts only on lists not recorded ahead.

## Read

`exec_phase.record.sum_us / count` against a plain run, `record_inplace.{submissions,spawned,inline}`, and
`perf frame` `execute`. A/B in one load: `--ab-switches 'VICTORY_RECORD_INPLACE=1' --ab-switch-block 20`.

## Tests

`cargo nextest run -p victory-vulkan inplace`: every list recorded once; on `device::mock` the calls of each command
buffer are those the pool records; a failing list is reported.
