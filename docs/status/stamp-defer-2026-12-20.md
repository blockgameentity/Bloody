# Root-table stamping off the job threads: `VICTORY_STAMP_DEFER` (2026-12-20, CPU-proved only)

Branch `stamp-defer`. Runtime switch, no warm. **Off by default** (`VICTORY_STAMP_DEFER=1` = on).

## Design
- `roots.rs` (`set_for`, `refresh_compute_roots`) calls `stamp_defer::ensure(table)`. Off: `table_shared::ensure` (unchanged).
  On: `table_shared::ensure_deferred` runs the lookup (hit path: lock-free `table_store`, `validate`) inline; on a miss it hands a
  `Miss` (old entry, max options, `late`) to the pool instead of stamping.
- Pool (`list/stamp_defer.rs`): `stamp-defer-N` threads (`VICTORY_STAMP_DEFER_THREADS`, default `clamp(cpus/6, 2, 6)`),
  one shard per `hash(table)` (one table, one worker, so jobs for a table run in note order). A table already queued is not queued
  again (`deduped`): the worker stamps its final bytes. A queue past 8192 jobs makes the caller stamp inline (`inline_full`).
- **Join**: `queue.rs::submit_to_vulkan` calls `stamp_defer::join()` first (before lists are read, held, queued or issued; before
  `roots::publish`). It waits until every job with a ticket <= its own is finished; after `VICTORY_STAMP_DEFER_JOIN_MS` (3000) it
  steals queued jobs and stamps them itself (running ones are still waited for).
- Deferred (`late`) jobs neither use nor produce `table_slots` digests, and `stamp_witness::record` re-checks `stamp_cas::holds`
  after hashing: both fixed a real race (bytes-keyed memos built from a post-stamp read of a slot another stamp had not finished,
  which later skipped a still-unstamped slot).
- Deferral turns itself off while a diagnostic that reads stamp words on the recording thread is on: `desc_trace`, `frame_dump`,
  `VICTORY_CAPTURE`, `VICTORY_STAMP_VERIFY`, `VICTORY_TABLE_MIRROR`. Also off with `table_shared` off.

## Who reads stamp words before submission (audit)
Nobody on the hot path: only the GPU. `taint::on_dispatch`, `roots_of`, `walk`, `device_words`, `execute_indirect`, `flush_if_dirty`
read records (+0..+12) and the table address. Readers of stamp words are the diagnostics listed above (switched off the deferral);
`VICTORY_TABLE_WATCH` is a watcher and only sees a late stamp.

## Proof (CPU)
`list/stamp_defer_tests.rs` (6 tests): byte-identical table memory, deferred vs inline, over random fill/rewrite/bind/join streams
(5 seeds; 4 recording threads); no join returns while a table noted before it is unstamped (gated workers); a re-noted table is queued
once; a join past its bound steals queued jobs and still waits for a running one. 80/80 sequential and 90/90 parallel runs;
`cargo nextest run -p victory-gpu list::` 246/246.

## Bench (`bench_stamp_defer`, release, 5 threads, job-thread ns per table in the bind call)
| other work per table | inline | deferred | x |
|---|---|---|---|
| 0 ns | 2.1 us | 0.38 us | 5.6 |
| 4 us | 2.14 us | 0.6 us | 3.5 |
| 9 us | 2.2 us | 0.83 us | 2.7 |
Worker cost ~2.1 us/table. Live inline cost is ~12 us/table (cold caches), so expect ~10 ms of the ~12 ms/frame `table_stamp` per job
thread to leave it (~5k tables/frame over 5 threads), minus join waits.

## Still synchronous on the job thread
Lookup/hit path, digest `partial()` on a miss, `table_fill` / `heap_transient` hooks, record reads, the queue push, and the join
at each submission. Residual risk: the title refilling a table whose job is in flight (same class as heap-scan racing the title; the
next bind re-notes and restamps).

## Runner (GPU, one agent)
`scripts/gpu ./target/release/victory-soak --window --ab-live 'plain,VICTORY_STAMP_DEFER=1' --ab-skip-warm --max-rss 20480 --profile-threads guest-23,guest-24 --out target/loop/sdefer -- ./target/release/victory run <exe> --execute`
Leave `VICTORY_STAGE_TIMERS` unset for the fps read. Check `stamp_defer.{join_waits,join_wait_us,deduped,inline_full,join_stolen,panicked}`,
job-thread busy %, `t.table_stamp`, picture (lit %) unchanged. Default-on only if the picture is equal and `join_wait_us` per frame is small.

## w195: one load with `VICTORY_STAMP_DEFER=1` (2026-12-20 14:20, not an A/B; host load 13.7 -> 19.9)

`target/loop/w195-defer`. No Xid, ran past `--for`, picture lit (gbuffer 79 %, lit 90 %, final 84 %).
- 7.99 fps steady, frame 128 ms, GPU 53.9 ms/frame, **GPU busy 41 %** (plain loads: ~95 ms, 58-63 %). Worse.
- Job threads 17 % of a core (were ~37 %): the stamping left them. `t.table_stamp` 60.4 ms/frame now sits on
  `stamp-defer-*` (stamp-defer-1 30.7 ms/frame).
- **Per job 20.9 us** (`run_us` 44.9 s / 2.15M jobs) against 2.1 us in the bench: cold caches and per-thread memos
  that do not follow the table (each table maps to one worker; the job threads' L1 memos and witnesses are not used).
- **Joins wait**: 4,011 join waits, 15.4 s in all (~24 ms/frame) on the submitting thread; guest-20 in submit 65 ms/frame
  (slot wait 27.9, execute 25.6, other 11.4). The critical path moved from the job threads to the submit thread.
- Stays off. To be worth it, a deferred job must cost about what an inline one does and joins must rarely wait.

New in this run's `perf publish`: GPU progress is told to the title with a FIFO delay of **4.2 ms mean, max 99 ms**
(fence-async; 31,418 of 52,186 already complete when picked up, mean 4.2 ms); queue holds ended by the 1 ms poll 3,418,
presents that waited for a backlog 14.4 ms/frame.
