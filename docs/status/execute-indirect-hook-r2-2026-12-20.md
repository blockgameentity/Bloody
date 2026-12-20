# ExecuteIndirect hook, round 2: `flush` and `compute_hooks` (2026-12-20)

CPU-proved only (unit tests and micro-benches); no game load was run. Branch `t3/ad31f4c6`.

## Problem (w219 phase timers, 123 s, 4.20 M hook calls)

`t.ei.hook.sum_us` 29.5 s (max 175 ms, 772 calls over 1 ms, 101 over 10 ms). The two biggest phases:

| phase | s | notes |
|---|---|---|
| `flush` | 11.7 | mean 2.8 us/call, max 84 ms, 624 calls over 1 ms (x16 scaled) |
| `compute_hooks` | 10.4 | mean ~2.5 us/call, max 3.9 ms, 32 over 1 ms |

## `flush`: what it does, and what is not known

`record_call::execute_indirect` -> `state::flush_roots` -> `roots::flush_inner`: urgent heap flush, the list's shard lock,
`owed::take_due/pay` (live: paid 0), a snapshot of the 64 root slots + constants, `device_words`, `write_compute_parameters`
(`claim_slice`, then a 1 KiB slice written into the write-combined ring), `carry::note`, the push-descriptor command, the per-list record.
w219 counters show `slice_waits` 0, owed paid 0, `lock.heap_publish` never waited. The **84 ms tail has no named cause**: the candidates
are the global `heap_stamp::flush_urgent` mutex, a per-list mutex held by the submit thread, and `publish_once` waiting for the PUBLISH lock
in a window with no fast device address after a heap import retire. Rather than guess, the flush is now timed in four more phases.

### New rows (`VICTORY_EI_PHASES`, same sampling as the other `t.ei.*` rows)

`t.ei.flush_lists` (up to the end of `owed::pay`), `t.ei.flush_words` (`device_words`), `t.ei.flush_slice` (ring slice claim and write),
`t.ei.flush_bind` (carry note, command, record). What is left stays in `t.ei.flush`. Read `max_us` and `over_1ms` of each next run: the
84 ms tail lands in exactly one of them. A sampled call also no longer leaves its thread's clock reads on for flushes that are not
hook calls (`Call::drop` clears `sampled`).

### Cut: slice compose (`VICTORY_SLICE_COMPOSE`, default on, `=0` = old)

`write_slice` zeroed the 1 KiB slice in the ring and then patched words in place. The ring is write-combined host memory: a patch
after the zero fill reopens combining buffers for lines already pushed. Now the slice is built in a stack array and written to the ring
with one copy. Bytes are identical (test `the_composed_slice_holds_the_bytes_of_the_slice_built_in_place`, victory-vulkan: ring of normal
memory, words incl. one past the slice, a slice that held other bytes, composed vs in place). The WC effect cannot be measured on normal
memory: **CPU-proved only, no number**. Expect `t.ei.flush_slice` down on a live run.

## `compute_hooks`: what it does

For a dispatch: `indirect_audit::note_compute_dispatch`, `taint::on_dispatch` (walk of the dispatch's root tables, the extra UAV walk when
tracking or vram_shadow is on, `written::note` x4, `vram_shadow::note_ranges`, the taint-book block, hand-off of the walk), `placement`
(census 1 frame in 16), `skin_alloc`. The per-dispatch cost is the table walk (~90 records, one view-memo probe each, ~26 ns) and the
repeated hash probes of `written::note` / `note_ranges` (~30 ns a range, 4 lists a dispatch). Live: view memo 263 M hits / 12.7 M misses;
`readable_end` 28 M calls (probe path); taint book lock waits 213 k / 0.35 s (minor); `taint.extra_scanned` only 24 k.

### Cut 1: table walk memo (`VICTORY_TABLE_WALK_MEMO`, default on, `=0` = old; `_LOG2` entries per thread, default 10)

`taint/walk_memo.rs`. A thread keeps, per table, what the walk added to `Roots`, keyed by the table's exact record words (stored and
compared: no collision can answer for another table). A kind-0 record names table entry `i`; the answer holds while
`descriptor::entry_frees(i)` is what it was (read **before** the records are resolved, as the per-record memo does). Constant/placed
records name their view whole. Not remembered: a table with a record that resolved to no view, a table with no view. A table is learned
on its **second** sighting: the first miss only stores its hash, so the transient one-off table costs a hash and a store (no free counts,
marks or allocation). Counters `walk_memo.{hit,miss,stale}`.

### Cut 2: note repeat (`VICTORY_NOTE_REPEAT`, default on, `=0` = old)

`phys/note_repeat.rs`. `written::note` and `vram_shadow::note_ranges` remember `(hash of the ranges, epoch)` when a call was a pure repeat
(every range known, nothing marked, demoted or counted). The next call with the same ranges and epoch returns at once. Epoch =
tile generation (`written`; only an even one), frame + this thread's `SEEN` clears (`vram_shadow`; only without the small-kernel filter, which reads the
list's shader). Counter `note_repeat.skipped`.

## Micro-benches (release, `--run-ignored only`, load 13-25 on the 28-thread machine: +-10 % noise, runs repeat within that)

Fixture (`taint/hook_bench.rs`): tables of 16, 16, 12, 6 slots (unordered, shader, constant records) in one arena the readable probe
answers for (as live, no `/proc/maps`); one list per table content, so a call pays no table switch. ns per whole `on_dispatch`:

| mix | threads | old | walk memo | note repeat | both |
|---|---|---|---|---|---|
| same content every call | 1 | 1980 | 1714 | 1880 | **1643 (-17 %)** |
| same content every call | 5 | 3307 | 2896 | 3152 | **2931 (-11 %)** |
| 8 contents in turn | 1 | 1982 | 1757 | 1849 | **1548 (-22 %)** |
| 8 contents in turn | 5 | 3240 | 2724 | 3244 | 2986 (-8 %) |
| 4096 contents in turn (never repeats) | 1 | 1992 | 2164 | 1986 | 2232 (**+12 %**) |
| 4096 contents in turn (never repeats) | 5 | 3553 | 3796 | 3754 | 3842 (**+8 %**) |

(An earlier run of the same bench gave -22 % / -20 % for the first two rows at 1 thread.) Pieces (`bench_walk_pieces`): `roots_of` 1183 -> 866 ns
(1 thread), 1719 -> 1556 (5); `readable_end` x4 325 ns / 1016 ns, `resolve_records` x4 722 / 987, `extra_compute_uavs` 662 / 1108,
`parameters_in` 56 ns, taint book block 16 ns (1 thr).
**The honest reading:** the cut is ~0.3-0.5 us of a ~2 us hook; the hook is not dominated by the walk of a repeated table. It costs
+8-12 % when no table ever repeats (the bound is 4096 contents against a 1024-entry memo; live the view memo sees ~95 % repeats, so the
live mix is closer to the first rows). Applied to w219's 4.2 M calls the saving at ~0.4 us a compute hook call is ~1-1.5 s of the 10.4 s
`compute_hooks`, not the whole of it. **The remaining `compute_hooks` cost is not named by the code**: the live 2.5 us mean includes cold
caches and wall-clock timers on a loaded machine (see round 1/r6 docs); `VICTORY_STAGE_TIMERS=cpu` is the way to read it.

## Tests

- `taint/walk_memo_tests.rs`: learned on the second sighting and answered on the third (counters), `=0` = the plain walk and counts
  nothing, a released resource makes the part stale and the walk follows it (equal to `roots_of_each`), a table with a stale record is never
  learned, different contents never answer for each other.
- `phys/vram_tiles_written.rs`: a repeated list is skipped only under the same tile generation, learned again after a new one; off = no skips.
- `phys/note_repeat.rs`: key by order, length, epoch.
- `list/ei_phase_tests.rs`: the four flush rows.
- `victory-vulkan` `pipeline_slice_tests.rs`: composed slice bytes = in-place bytes.
- `cargo nextest run -p victory-gpu -p victory-vulkan --release`: 2628 passed, 72 skipped.
- Not testable on the CPU: `vram_shadow::note_ranges` needs a device (`enabled()`), its repeat memo is proved only by the same argument as
  `written::note` (a pure call under the same frame and `SEEN` clears does nothing).

## Not done (and why)

- **The 84 ms flush tail**: not identified; the new rows name it next run. A cut for a guessed cause (global urgent-flush mutex, per-list
  mutex) would be unproved.
- Moving the flush off the job thread: the slice must exist before the list's next flush and the hint reads it; ordering unsafe.
- A lock-free mirror of the taint book block in `on_dispatch` (uncontended 16 ns, contended waits 0.35 s total).
- `parameters_in` Vec allocation (56 ns), an `extra_compute_uavs` memo (live scanned 24 k).

## Read next run

`t.ei.flush_{lists,words,slice,bind}.{count,sum_us,max_us,over_1ms}`; `walk_memo.{hit,miss,stale}` (a hit rate under ~50 % means the memo
size or the second-sighting rule is wrong: try `VICTORY_TABLE_WALK_MEMO_LOG2=12`); `note_repeat.skipped`; `t.ei.compute_hooks`.
A/B (runtime switches, no warm): `--ab-live 'plain,VICTORY_TABLE_WALK_MEMO=0;VICTORY_NOTE_REPEAT=0;VICTORY_SLICE_COMPOSE=0'`.
