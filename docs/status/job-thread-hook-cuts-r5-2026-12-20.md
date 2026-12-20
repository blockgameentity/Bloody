# Job-thread hook cuts, round 5 (2026-12-20, CPU-proved only)

Task: a cut of >= ~4 ms/frame of job-hook time on the critical path (w210: hooks 25.9 of 80.9 ms; `table_stamp` 11.95,
`execute_indirect` 4.29, `other` 3.44, `set_pipeline` 3.22, `dispatch` 2.39). **Outcome: one small cut landed
(`VICTORY_VIEW_MEMO`, expected 0.3-1 ms on the path, not proven live). The 4 ms target was NOT reached, and the
audit below says why no CPU-provable 4 ms cut was found.**

## What w210 says about where the hook time is (counts, whole run, ~571 world frames)

- Dispatch-shaped hooks: `dispatch_hint` known 937k + heap 646k + unresolved 3k = **1.58M hints (~2,770 a frame)**; 477k
  of them dropped by policy (`taint.dropped_by_policy`). Each hint walks the dispatch's root tables once
  (`taint::dispatch_writes`, `walk::roots_of`; `on_dispatch` hands its walk over when it made one). `execute_indirect`
  calls: mesh 886k (non-zero 57.9k), dispatch 649k (26.8k), draw 150k, indexed 31k.
- `VICTORY_TAINT_DRAWS` is off by default, so draws do **no** table walk (checked: `skip_draw` returns first).
  `VICTORY_BARRIER_RANGES` is off, so `dispatch_access::resolve` (a third walk) is not run. Both ruled out.
- Lock waits are not the cost: the critpath's job lock spans are 0.2 ms/frame in all (`lock.heap_roots` 0.10,
  `lock.hazard` 0.09); `lock.roots_shard` 14 ms over the run. The shared `store::LAST` arrays already store only on
  change; per-thread sharding them would save well under 0.1 ms.
- Bench shapes (`bench_dispatch_walks`, `bench_hook_and_hint`, tables of 20/40/120/12 slots, five threads, quiet
  machine): roots walk 4.9 us, extra walk 5.6 us, hook + hint 10.5 us (live dispatch hook 8.8 us: the bench matches).
  So the walk IS the dispatch hook; per-slot cost is ~55-80 ns warm.

## Cut: `VICTORY_VIEW_MEMO` (default on, `=0` = old; `VICTORY_VIEW_MEMO_LOG2`, default 10 = 1024 entries, ~80 KB a thread)

`descriptor/batch_memo.rs`. A table walk resolves each kind-0 record (a view of a resource) through the shared
`VIEWS` list (a read lock on a line all five job threads share, a 120-byte `View`, then a deref of the `Resource` for
`buffer_of`: three cold loads). Now a per-thread direct-mapped memo keyed by the record's `(entry, generation)` words
keeps `(Slim, buffer_of answers)`; valid while `descriptor::entry_frees(entry)` is unchanged (`forget` bumps it under
the `VIEWS` write lock; the count is read before the lookup so a racing free leaves a stale-looking memo). Constant
and placed records are resolved as before. Used by `taint::walk::roots_of` and `extra_compute_uavs`.

Proof: `batch_memo::tests::the_memo_answers_what_a_lookup_does_and_forgets_a_released_resource` (memo on vs off, three
rounds, then a resource release: both say "no view"); the existing `walk_tests` equivalence tests still pass.

Bench (`BENCH_THREADS=1 ... bench_dispatch_walks`, alternating, machine at load 30+, so +-10 %): roots walk
3358/3327/3373 (off) vs 3036/3320/3176 (on) ns; extra walk 4898/4222/4156 (off) vs 3462/3600/4161 (on) ns: **-0 to -10 % on the
roots walk, 0 to -29 % on the extra walk (last pair: equal), warm; within noise of a loaded machine.** The bench is warm; the live gain is in the cold loads the memo
skips, which a warm bench cannot show.

Expected on the path: warm savings ~0.3-1.5 us a hook x ~2,800 hooks a frame / 5 threads = 0.2-0.8 ms/frame total
on the path; more if the cold-miss argument holds. Honest range **0.3-1 ms**.

## Not done, with reasons (do not repeat without new evidence)

- **Content-keyed caching of a whole table's walk result:** a dispatch's tables carry a per-draw CBV slot, so whole-table
  keys never repeat (the same reason `stamp_witness` misses 10.9M of 17M). A per-record memo (above) is the shape that
  repeats.
- **Sharding `store::LAST`, `BOOK`, `BOUND`, `BY_HASH`, `count_draw`:** uncontended-in-the-critpath (job lock spans 0.2 ms
  in all); at most ~0.1-0.2 ms each. Not worth the risk without a live lock profile naming them.
- **`table_stamp` (11.95 ms):** nothing new found beyond rounds 1-4; the live/bench gap (7.6 us vs 1-3 us a table) is
  cache coldness and scheduling, not code.
- Per-pipeline graphics bind facts (`String` per stage in `taint::set_graphics`, `is_skipped`, `note_bind`): ~0.3 ms
  guess, no device-free bench for the ready `bind_command` path.

## Next load: read

`view_memo.hit` / `view_memo.miss` in `counters-*.json` (expect hit >> miss; a low hit rate = raise
`VICTORY_VIEW_MEMO_LOG2` to 12), then `perf crit` `list_record.execute_indirect` and `list_record.dispatch` against
w210 (4.29 / 2.39 ms). A/B with `VICTORY_VIEW_MEMO=0` (runtime switch, no warm). Run it with `VICTORY_CRIT_PATH=1` off
for a hook figure free of recorder overhead.
