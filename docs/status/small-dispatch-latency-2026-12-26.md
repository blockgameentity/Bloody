# Where the time of a small dispatch goes (2026-12-26)

Read from existing runs (w338-probe marks, the w301 frame's `frame-jobs.txt`). The cure is **CPU-proved only**; gate G34 has not been run.

262 compute pipelines of 5-30 us hold 19.8 % of GPU time (~6 of ~30 ms, ~1,900 dispatches a frame). Warm is 0.69 of cold.

## What the probe can say

Every part of `VICTORY_REPEAT_PROBE` (cold, warm, twice, after) follows a full memory barrier. So what a barrier drops is cold in
both, and cold - warm is *not* barrier invalidation. It is what survives a barrier: lines, translations and code already fetched.

## Cold - warm: 3.8 us on average (251 kernels)

- **Not the instruction cache, for most kernels.** 284,533 cold samples by time since the same pipeline last ran: `94ac3a52` 7.5 us
  at 0-20 us and 7.8 at over 5 ms, `b6e5a094` 6.4 / 7.4, `0b9a2877` 6.7 / 6.8, `1272562a` 3.8 / 4.6. The skinning kernels do vary (`d296ec86` 13-22 us).
- **Largest single cause found: the first read of a new root table and its constants, in system memory over PCIe.** The title builds both
  side by side in its transient ring, new for each dispatch. Tiny kernels, miss against table lines not read shortly before:

  | kernel | new table lines a dispatch | cold - warm |
  |---|---|---|
  | `1272562a` | 0.03 | 0.42 us |
  | `11be6dc9` | 0.50 | 0.77 |
  | `6336e4df` | 0.52 | 1.15 |
  | `adfa1b51` | 0.60 | 1.41 |
  | `43dfbbb9` | 1.00 | 1.57 |
  | six kernels with a constant buffer too | 1.0 | 2.2-2.7 |
  | `40c2f696` | 1.83 | 3.30 |

  The parameter slice is just as new, but in video memory: it is inside the first row's 0.42 us. So a new line costs ~1.1 us in system
  memory and at most ~0.4 us in video memory.
- **It is one cause of several.** Over all 251 kernels a table line is worth +0.43 us with R2 0.23; reads 0.18, code size 0.13,
  writes 0.05. ~3 us of the average miss is not explained by any count here. `b6e5a094` misses 1.5 us with no new table line (its data).

## Warm: 8.2 us on average

The probe's own floor is 2.1-2.4 us (kernels with practically no work). Tiny kernels are 3.1-5 us warm, so 1-3 us above it. No count explains
the rest (code size R2 0.11, all others 0.05 or less).

## Why it was missed

G21 (`VICTORY_TABLE_MIRROR`, 0-4 %) and G29 (constants) dispatched the *same* table and constants again and again: they timed cached lines.

## The cure: `VICTORY_TABLE_MIRROR=issue` (off, runtime, no warm)

Just before a submission is recorded, each compute slice's tables and the constant buffers of up to 512 bytes they name are copied into the
slice's own 1 KiB of video memory (64 MiB in all, ReBAR), the copied records name the copied constants, and the root words name the copied tables.
`list/table_mirror_issue.rs` says what is left in place: no known length, longer than the area, outside the heap. Off with `VICTORY_CAPTURE`.

**Expected, not measured:** 1-2 ms of a ~30 ms frame if these dispatches run one after the other, less where they overlap; ~0.3-0.6 ms a frame of CPU on the
submitting thread (an estimate too).

1. `scripts/gpu env VICTORY_GATES=G34 cargo nextest run -p victory-vulkan g34_ --no-capture`: go on if video memory takes 0.5 us or more off a new table.
2. `scripts/load w339-table-issue VICTORY_TABLE_MIRROR=issue -- --vs target/loop/w331-base`. Read `table_mirror.issue.{slices,tables,consts,no_count,too_long,restored}`:
   `tables` near 0 with a high `no_count` = the switch did nothing. Read `issue.revalidate` for its CPU cost.

## Two faults seen in the older `=1` mode (not changed)

A table longer than its area is cut, though programs read up to slot 253: those reads land in another slice's area. And its digest sees neither
a renewed stamp nor a raw CPU write. Do not use `=1`.

## `VICTORY_TABLE_MIRROR=issue-all`: draws too, and what may change after the copy (CPU-proved only)

Off by default, runtime, no warm. Every slice already owned 1 KiB of video memory, so draws add none: 64 MiB in all. At most
`VICTORY_TABLE_MIRROR_DRAWS` (10,000) draw slices a frame. Slices of one submission that name the same table share its copy.
CPU time a slice (`table_mirror_issue_bench.rs`, 8 records and 256 bytes of constants, plain memory in place of the write-combined copy): 197 ns with cold
caches, 114 ns warm, 59 ns when eight slices share a table; 15 ns at the publish. 10,000 draws: 2.0 ms cold, 0.6 ms shared.

Read from the code: is anything written after the copy and before the GPU reads it? Part 1 (`=issue`) had real holes. Both modes now:

| what | before | now |
|---|---|---|
| submission cut at a value wait (default on) | the last segment copied and patched slices that earlier segments may be reading | each segment copies its own lists' slices |
| list executed again | overwrote the copy the first execution may read | root words go back to the title's tables, the copy is left alone |
| stamp renewed between the copy and `vkQueueSubmit` | lost | copied again after the last renewal (`resettled`) |
| table or constants a GPU command may write | copied if in the heap | in place (`gpu_writes.rs`: one bit a page, never cleared) |
| texture still being made (`tex_lazy`) | the copy kept the stand-in | in place (`owed`) |
| fill count forgotten since the publish | copied at the old length | in place (`grown`) |
| counter-shadow repair of `stamp_trace` | off with any mirror | off only with `=1` |

Not proved: a title write after `ExecuteCommandLists` (D3D12 forbids it; `table_mirror.issue.audit.late_write` samples one table in 64
and must be 0); a GPU write through another address of the same physical page; a committed texture without an image yet, whose
record looks like a null view.

Load: `scripts/load w340-issue-all VICTORY_TABLE_MIRROR=issue-all -- --vs target/loop/w331-base`, best beside one with `=issue`. Read
`table_mirror.issue.{slices,draws,tables,shared,no_count,grown,gpu_written,owed,over_budget,rerun,resettled}` and `issue.revalidate`.
Inside one load, which this machine's noise asks for: the same with `-- --ab-switches VICTORY_TABLE_MIRROR=0 --ab-switch-block 20 --for 240`.
Both arms keep the marks, the empty walk over the slices and `stamp_defer` off: the A/B shows the copy and its gain, not those.
A high `gpu_written` with few `tables` = the GPU writes into the heap's pages and the switch does little.

The same cut submissions make `stamp_trace::before_submit` look at all slices with the last segment only, in the default mode too: not changed.
