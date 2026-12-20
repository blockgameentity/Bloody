# Job-thread hook costs (guest-23..27), 2026-12-20 — CPU-proved only

Source: `target/loop/w148-ab/{0-plain,2-plain}` `profile-guest-23/24.folded` (99 Hz, ~2970 samples over 41.7 s,
scan-derived stacks: stale frames and wrong symbol names happen), `counters-*.json` (`t.*`, `VICTORY_STAGE_TIMERS=cpu`),
frame 93.6 ms (0-plain) / 90.1 ms (2-plain). ms/frame = share of samples x frame time (wall).

## Breakdown per job thread (ms/frame, wall; 0-plain guest-23 / guest-24; 2-plain guest-24)

| category (innermost of our frames) | 23 | 24 | 2-24 | note |
|---|---|---|---|---|
| waiting in the title job system (futex/syscall leaf) | 48.1 | 49.5 | 47.0 | not our cost |
| table / slot stamping | 12.2 | 12.4 | 11.0 | `t.table_stamp` 4.82 s / 675k tables; many passes already |
| title code / unattributed leaf | 5.5 | 5.2 | 7.2 | |
| **taint::extra_compute_uavs** (+ `roots_of`, inclusive of on_dispatch ~5.4) | 4.76 | 4.44 | 4.44 | ~190 of 237 samples are VIEWS lock traffic (`unlock_shared`, `try_lock_shared`, `view_at`) |
| `thread_cpu_ns` (STAGE_TIMERS=cpu) | 4.0 | 4.5 | 3.35 | **diagnostic overhead**, not production |
| root constants (set_last/snapshot) | 4.0 | 5.0 | 4.3 | mostly stale-frame mis-attribution; benched 57 ns / 145 ns |
| `readable_end` / `readable_cap` | 4.0 | 4.4 | 3.6 | 3.07M calls/thread/run; mostly the two CPU-time syscalls of each timer; real ~0.1 us x 3.6k calls/frame ~ 0.4 ms |
| descriptor create/copy | 3.15 | 2.55 | 3.6 | 5-thread contention 5-10x single thread (shared atomics, UAV set mutex) |
| root set | 2.8 | 1.8 | 2.15 | |
| dispatch_writes + dispatch_hint | 2.2 | 1.4 | 1.3 | |
| execute_indirect own | 1.3 | 1.1 | 0.95 | |
| getenv | 1.6-2.1 | | | `texbuf::mode()` per texture-view stamp (one found) |

Lock waits (`lock.*`) are small (hazard 1.34 s / 80 s, heap_roots 0.2 s: ~0.6 ms/frame/thread): the hook cost is
contended cache lines and per-slot shared `RwLock` reads, not parked mutexes. Busy ~44 ms/frame wall (CPU 35-40).
Caveat: `VICTORY_STAGE_TIMERS=cpu` inflates every `t.*` row (two syscalls per timer); read fps/profile with it off.

## What was cut (branch `t3/job-thread-hooks`)

1. `904ddd70` **VICTORY_VIEW_BATCH** (default on, `=0` old). `taint::on_dispatch` walked the root tables up to 3x
   (`roots_of`) + 2x (`extra_compute_uavs`, up to 256 slots), each slot a global `VIEWS` read + `View` clone.
   New `descriptor/batch.rs` (`slim_records`: one read guard per 32 records, no clones) and `taint/walk.rs`
   (batched walks + a per-dispatch `Cache`, forgotten after `refresh_compute_roots` demotes). Same stop/skip rules.
   Tests: `a_batch_answers_what_each_record_alone_does`, `the_batched_walks_answer_what_the_per_slot_walks_answer`
   (12/80/120 with a foreign record/300-slot tables), `a_cache_answers_once_and_forgets_on_request`.
   Bench `taint::walk_tests::bench_dispatch_walks` (5 threads, ignored): roots 14749 -> 6177 ns/hook, extra walk
   33447 -> 8962, on_dispatch shape 94371 -> 13490 ns/hook (~7x).
2. `692b7ec3` **VICTORY_UAV_MEMO** (default on, `=0` old): `uav_memory::note`/`covers` keep a per-thread memo so the
   global `SET` mutex is not taken for a range this thread already added / a positive answer (the set only grows).
   Test `memo_tests::the_memo_never_says_what_the_set_does_not`. Also: no-behaviour-change sharded counters
   (`sharded.rs`: `table_cache` bump counters, `NAMED_WHOLE`) replace single shared `fetch_add`s, and
   `texbuf::mode()` reads its env once.
   Bench `descriptor::hooks_bench` (ignored; 5 threads, `table_shared::test_on(true)`), ns/call:

   | | before | after (`VICTORY_UAV_MEMO=0` after) |
   |---|---|---|
   | create_cbv | 216 | 68-77 |
   | create_srv | 305 | 278-297 |
   | create_uav | 929 | 268-281 (831) |
   | create_placed_srv / uav | 366 / 386 | 396-429 / 378-418 (noise, unchanged) |

   Single thread: cbv 46, srv 52, uav 91, placed 93/108 ns.

Not done: thread-local memo of placed-view shape ids (`words_for` BTreeMap lookup), sharding `LAST_CONSTANTS`,
`heap_roots::wrote` global lock (lockstat says 0.2 s only).

## Expected gain
Per job thread: `on_dispatch` walks ~5.4 ms/frame -> ~1 ms (about 4 ms); descriptor create contention ~0.3-1 ms.
Total ~4-5 ms of ~44 busy ms per job thread; the frame only moves if these threads are the critical path (w148: they
were ~54 % busy, so expect a smaller wall gain than the CPU gain).

## Runner (GPU, not run here)
Runtime switches only, no warm:
```sh
scripts/gpu ./target/release/victory-soak --window --ab-live 'plain,VICTORY_VIEW_BATCH=0;VICTORY_UAV_MEMO=0' \
  --ab-skip-warm --max-rss 20480 --profile-threads guest-23,guest-24 --out target/loop/jth -- ./target/release/victory run <exe> --execute
```
Leave `VICTORY_STAGE_TIMERS` unset for the fps read; check `perf cpu` busy % of guest-23..27 and the profile's
`extra_compute_uavs` share.
