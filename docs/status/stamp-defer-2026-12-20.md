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

## w196 (2026-12-20, CPU-proved only): why w195's jobs cost 10x and its joins waited, and what changed

Read from `target/loop/w195-defer` (`counters-1-1.json`, `report.txt`), then the code. Everything below is a runtime switch, no warm,
**`VICTORY_STAMP_DEFER` itself stays off by default** until a live A/B says the frame is GPU-bound with it.

### Causes found (live evidence in brackets)
1. **Two workers.** `threads()` read `available_parallelism()` on the thread that first noted a table, a guest job thread pinned to
   the P cores (16 logical CPUs): 16 / 6 = 2 (counters show only `stamp-defer-0` and `-1`; `t.table_stamp.stamp-defer-{0,1}`
   1.07M each). Production is ~0.5 tables/us in a burst (5 job threads, one table per ~9 us of other recording), 2 workers at
   ~17 us a job take 0.12/us: the queue builds in every burst and a join waits for all of it.
2. **Workers inherited the guest pin.** `std::thread::spawn` copies the creator's affinity: the pool ran on the *hyperthread
   siblings of the frame's critical path* (render, submit, five job threads), the 60-70 % speed case `guest_pin.rs` describes, and
   was preempted by them (`t.table_stamp` p50 2 us, mean 19 us, max 4.71 s on both workers at once).
3. **One table, one worker.** A slow job (a whole stamp that makes a texture, a preempted worker) held 1/N of all tables behind it;
   `stamp_defer.join_waits` 4,011 for 15.4 s (3.8 ms each).
4. **A join waited for everything noted up to the call**, including the tables of lists recorded *after* the submission's lists
   (five job threads keep recording), and took no job itself for 3 s (`join_stolen` 1,049 in 33k joins, all past the bound).
5. Per-thread witnesses: `stamp_witness.skip` 6.2M / (skip + miss 9.8M) = 39 % live; a worker sees each record once per worker and
   frame, the job threads once per thread; 2 workers saw it twice, 4 see it four times. (`slot_no_digests` 1.18M = `miss_content`:
   deferred jobs never use `table_slots` digests, by design, `late`.)

### Changes
| switch (default) | what |
|---|---|
| `VICTORY_STAMP_DEFER_CPUS` (`e`; `inherit` = old) | `stamp-defer-N` pin themselves to the E cores (`topology::pin_background_worker`, like `tex-prep`, `heap-scan`) |
| `VICTORY_STAMP_DEFER_THREADS` (E cores / 3 clamped 2..6 = 4 here; else host CPUs / 6) | count from the host topology, not the creator's mask |
| (always) 64 shards, workers/joiners *claim* a shard | per-table note order kept (one runner per shard); a slow job holds 1/64; lock-free `busy_upto` (two atomics a shard); idle workers spin 40 us, then park (`wake_one` only when someone sleeps) |
| `VICTORY_STAMP_DEFER_HELP` (on; `=0` = after `VICTORY_STAMP_DEFER_JOIN_MS`) | a joining thread stamps the queued jobs it waits for itself, at once |
| `VICTORY_STAMP_DEFER_LIST_JOIN` (on; `=0` = every note up to the call) | `list::close` stores the newest ticket (`stamp_ticket` of the list; `reset` clears it); a submission waits for the newest ticket of *its* lists; a list not closed through the hook stands for all notes (`stamp_defer.join_global`) |
| `VICTORY_STAMP_DEFER_JOIN_AT` (`issue`; `call` = old) | the wait moves to `queue_issue::issue` (`Pending.stamp_ticket`, max on merge): with `VICTORY_SUBMIT_ASYNC` it is the release worker that waits, not the title's `ExecuteCommandLists`; without it the thread is the same but `vulkan_streams`, `roots::publish`, `args_snap::inject` now run while the pool stamps. Value-wait-held submissions (`VICTORY_VALUE_WAIT_HOLD`) still wait at the call. Audit: those steps read records and table *addresses*, not stamp words (`roots/words.rs`) |
| `VICTORY_STAMP_DEFER_WITNESS_SHARED` (on; `=0` off) | pool workers read/fill the shared slot-witness level (`stamp_witness_shared`); job threads still do not (`VICTORY_WITNESS_SHARED=1` stays opt-in) |

New counters: `stamp_defer.{join_list,join_global,join_at_issue}` beside the old ones.

### Bench (`bench_stamp_defer`, release, this machine at load 14-19; `DEFER_BENCH=quick` for one case)
5 recording threads pinned to the P cores, 1,000 tables each a frame (5k), 8-12 slots, 25 tables a list, a submit thread that joins every
6 lists, `COLD_MIB` swept before each bind and each job. `w195` = 2 workers inheriting the P pin, global-ticket joins, no help; `pool E` =
the default above; `+sw` = shared witnesses. ns per table are in the bind call (job thread) or per pool job (worker, sweep excluded).

| case | mode | job thread bind | pool per job (x inline bind) | join wait ms/frame | witness skip |
|---|---|---|---|---|---|
| cold 0, 30 us other work | inline | 3.4-3.5 us | | | 83 % |
| | w195 | 0.5 us | 2.7 us (0.77) | 0.02-0.03 | 88 % |
| | pool P / E / E+sw | 0.5 us | 3.2 / 3.5 / 2.9 us (0.91 / 1.0 / 0.82) | 0.00 | 85 / 84 / 94 % |
| cold 1 MiB, 30 us | inline | 3.4-3.7 us | | | 82 % |
| | w195 | 0.36 us | 2.5-2.7 us (0.7) | **1.1-8.4** | 86 % |
| | pool P / E / E+sw | 0.45-0.48 us | 3.3-3.7 / 4.0-4.3 / 3.3 us (1.0 / 1.1-1.3 / 0.9-1.0) | 0.02-0.21 / 0.08 / 0.04-0.05 | 83 / 83 / 93 % |
| cold 1 MiB, 12 us (production above the pool's capacity, the sweep eats it) | inline | 3.6-4.5 us | | | 80 % |
| | w195 | 1.2-14 us | **21-75 us (6-16)** | **94-291** | 97 % |
| | pool P / E / E+sw | 0.3-0.4 us | 3.3-3.6 / 3.5-4.0 / 3.0-3.4 us (0.8-0.9 / 0.9-1.0 / 0.8) | 0.15-0.57 / 2.6-14.8 / 1.5-8.2 | 81 / 83 / 93 % |

Reading: with two workers the pool saturates and a job costs 6-16x (queue wait is not in `run_us`, but a worker that is the only
consumer of a backlog also stays cold); with 4 workers, 64 shards and helping joins a job is 0.8-1.1x an inline stamp and the join wait
is < 1 ms/frame everywhere the pool is not saturated (targets met), and 1.5-15 ms/frame when it is, on E cores (the bench has idle P
cores, so `pool P` looks better here than it can live: the live P cores carry the critical path; `VICTORY_STAMP_DEFER_CPUS=inherit` is
the A/B). Shared witnesses lift the skip rate 84 -> 93 % and cut a job ~17 %.
Not measurable on the CPU: the real wake latency of E-core workers, the live hyperthread contention, `table_stamp` tails (4.7 s on both
workers at once in w195 looks like a whole-process stall: look at it in the next run, `perf host`).

### Proof
`defer_tests` 9 tests (byte-identical tables deferred vs inline over random fill/rewrite/bind/join streams, 5 seeds and 4 threads; no
join returns while a table noted before it is unstamped; a re-noted table is queued once; a join past its bound / with help; a join to a
ticket stamps only the jobs up to it; `needed_at`), 100/100 in `--stress-count 25` x4; `cargo nextest run -p victory-gpu` 1558/1558.

### Runner (GPU, one agent; `scripts/warmd`-warm cache, no re-warm: runtime switches only)
```sh
scripts/gpu ./target/release/victory-soak --window --ab-live 'plain,VICTORY_STAMP_DEFER=1,VICTORY_STAMP_DEFER=1;VICTORY_SUBMIT_ASYNC=1,VICTORY_STAMP_DEFER=1;VICTORY_STAMP_DEFER_CPUS=inherit' --ab-skip-warm --max-rss 20480 --profile-threads guest-20,guest-23,stamp-defer-0 --out target/loop/sdefer2 -- ./target/release/victory run <exe> --execute
```
Read `stamp_defer.{run_us/run (want < 8 us), join_waits, join_wait_us (< 1 ms/frame), join_stolen, join_list, join_global (want ~0), join_at_issue}`,
`t.table_stamp.stamp-defer-*` p50/mean/max, `perf host`, the submit thread's `execute` ms/frame and GPU busy %; lit % unchanged.

## w196-w198 live (2026-12-20, single loads, not A/Bs)

- **w196** (`STAMP_DEFER=1 SUBMIT_ASYNC=1 PRESENT_DEFER=1`): 10.3 fps, GPU busy 57%. **Void:** the SPIR-V cache of
  translator `fcdbb4bf` held 2231 of ~3070 entries (an emitter change at 12:15 was never warmed); `pipeline-warm-0` translated
  at 92% of a core for the whole run, and w194/w195 had the same. Now flagged by the report (`cache  NOT WARM`).
- **w197** (same switches, warm cache): 7.84 fps, GPU busy 50%. E cores 96% busy (other users' builds moved there by
  `scripts/quiet-host` + the pool), deferred jobs 36 us each (`run_us/run`), join wait 11.6 s. Deferral pinned to E cores
  cannot work on a host whose E cores carry other compiles; it stays off.
- **w198** (plain defaults, warm cache, clean baseline): **10.9 fps, frame 93.8 ms, GPU 51 ms, busy 56%**; table_stamp
  8.8 us/call inline (49.9 ms/frame over 5 job threads). Idle 39 ms/frame = title 17.5 + our path 21.1 (submissions held by
  in-list label waits, released by a CPU poll then the release worker: 8597 holds, all `resolved_by_cpu`,
  `label_points` 0) + presents waiting behind held work 15.4 ms/frame. Next: label holds released at the writer's issue.
