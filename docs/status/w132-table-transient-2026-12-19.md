# w132: root tables inside the heap range (2026-12-19, CPU-proved only)

Where the stamping time is (read from `target/loop/w131-ab/0-plain`, 79 s run, 161 steady frames of 221 ms):

| what | run total | per steady frame | note |
|---|---|---|---|
| `t.stamp` (whole stamps) | 60.2 s over 1.56M stamps | `stamp` 96 ms, x6,984 | heap-publish 15.8 s (72k) + heap-scan-0..7 32.6 s (~390k) = **80 %**; the five job threads 6.3 s (1.05M, 6 us each) |
| `t.table_stamp` | 28.4 s over 994k tables | 119.8 ms, x4,742 tables | job threads only, 5.3-5.9 s each; 10.7 slots a table, 1.17 whole stamps a table |
| `t.publish` | 28.9 s over 13.6k publishes | 62 ms | heap-publish worker, off the title's thread (`t.publish.guest-20` = 1 call) |
| memo | 11.5M hits (8.2M `unwritten`), 1.15M whole | | `stamp_memo.heap_hit` 0: the heap scan never uses the memo |
| `stamp_witness` | `skip 0 miss 10.1M record 0` | | **the witnesses of 02c107c1 did nothing live** (below) |

The heap threads' stamps average 77-106 us a stamp against 6 us on the job threads: they make textures
(`t.texture.heap-*` 13 s of the 48 s), imports and images for the streamed descriptors; that is texture streaming,
not the table path, and the counters cannot split it further (profile it: `--profile-threads heap-publish,heap-scan-0`).

## What the counters showed that the benches could not

The title's root tables are **inside the resource heap**: `table=0xf511de00`, `0xf54df340 + n * 0x20000` against the
heap `0xf4700000..0xf6d00000` (`the resource heap a bindless shader indexes start=0xf4700000 count=1245184`). Every
earlier bench laid its table page outside the heap range (`bench_table_frames`: `0x7a_0000_0000`), so none of them
paid what the live path pays per slot of such a table:

- `stamp_index::note_dev` (a shard mutex, a `BTreeMap` and an `FxHashMap` insert; 841k slots indexed) and
  `heap_owners::note` (a shard mutex and a `BTreeMap`), shared by five job threads and eight heap-scan threads;
- no witness: `stamp_witness::record` refuses heap slots, so `stamp_witness.record` was 0 against 10.1M misses
  (w131 sides 0 and 5), and `slot_witness-0` (side 4) was never going to differ from plain;
- the heap scan's own window and `wrote` ranges stamp the same slots again as heap descriptors, memo off.

## `VICTORY_TABLE_TRANSIENT=1` (off by default; runtime, no warm)

`list/heap_transient.rs`: a slot a hooked table fill covered (`table_fill::note_count`) is **transient**: one bit a
slot, set once. A transient slot takes the path of a root-table slot outside the heap: the coarse `UNINDEXED` note
(a retire over its target bumps every table's meaning: the next bind stamps the table again; test
`a_retire_over_a_transient_slots_target_makes_every_table_stale_and_the_next_scan_follows`), no `stamp_index` and
`heap_owners` entry, a witness, and the heap scan drops its jobs (`prepare_jobs`). Gives up: a persistent descriptor
written into a slot that once held a table fill is no longer restamped by the heap scan after a retire or an eviction.
Counters `heap_transient.{marked,jobs_dropped}`.

Tests: `list::heap_transient::tests` (marks exact across words, no index entries for transient slots and entries for
the others, same bytes with and without the switch over a random run with a mid-run import move, witnesses made and
used only for transient slots, the retire rule above) and
`heap_roots::heap_stamp::tests::the_heap_scan_drops_jobs_of_transient_slots_and_keeps_the_rest`.

Bench `cargo nextest run -p victory-gpu --release --run-ignored only bench_transient --no-capture` (tables inside the
heap range; ns per slot, best of 6 alternated runs, slowest 1 % of tables left out; the machine was at load 42-52):

| | heap slots (old) | + witness (the live default) | transient | transient + witness |
|---|---|---|---|---|
| 1 thread, warm | 363-432 | 182-229 | 104-117 | **80-91** (x2.3-2.5 against the live default) |
| 1 thread, 4 MiB cold | 364-451 | 245-283 | 214-234 | **167-181** (x1.5-1.6) |
| 1 thread, 48 MiB cold | 1099-2082 | 799-1651 | 877-1243 | 755-1713 (cache misses decide; no gain) |
| 5 threads (`bench_transient_threads`) | 751-995 | **745-977** | 141-171 | **120-137** (x6.2-7.2) |

Read: the per-slot notes cost 2-6x once five threads share the shards; cold caches (what a loaded machine leaves a
recording thread) bound what any per-slot scheme can win, which is why this is a factor of 2-6 on `table_stamp` and
not 20: the chain of cold dependent loads per slot is untouched.

## `VICTORY_TABLE_CENSUS=1` (diagnostic, off)

`list/table_census.rs` answers "distinct records and tables a frame has against its stamp calls" (nothing printed it):
`table_census.{tables,slots,constant_slots,distinct_records,repeat_tables,repeat_tables_sans_cbv}`, per thread and per
frame. Read `repeat_tables_sans_cbv / tables` before building a per-table cache: if most tables of a frame repeat the
non-constant-view slots of an earlier one, one probe per table (digest of its records, the per-draw constant view
stamped on its own) replaces ~10 slot checks.

## GPU A/B for the runner (sides share one warm: only runtime switches differ)

```
scripts/gpu env ... victory-soak --ab-live 'plain,VICTORY_TABLE_TRANSIENT=1,VICTORY_TABLE_TRANSIENT=1;VICTORY_STAMP_MEMO_HEAP=1,VICTORY_TABLE_CENSUS=1' --ab-skip-warm ...
```

Read per side: `perf frame` `table_stamp` / `stamp` ms/frame by thread, `stamp_witness.{skip,miss,record}` (record must be
> 0 on side 1), `stamp_index.slots` (side 1 far below 841k), `heap_transient.*`, `table_shared.hit`, null binds and
the lit-world score (a table left stale would show as flat or black draws), and the census counters on side 3.
Expected on a quiet machine: `table_stamp` 67-120 -> 20-45 ms/frame summed over the job threads (x2-6 from the
bench), `stamp` on the heap threads down by what `jobs_dropped` removes. It is CPU only: fps moves when the title's
job threads are on the critical path (they run 20 % of a core each in w131, so a few ms of frame at most today).
