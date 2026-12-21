# What guest-20 does inside `ExecuteCommandLists` / `Present` (2026-12-20, CPU-proved only)

Read from `target/loop/w203-critpath`: the critical path was 95.3 ms/frame (frame 101 ms, GPU 58 ms, CPU-bound); 21.2 ms of it was
`submit` hooks on guest-20 (`submit` 14.0, `execute` 5.9, `pipe_wait` 1.1) and 21.2 ms the title's own code on that thread, while
guest-20 used only ~14 ms/frame of CPU. So ~28 ms of what the path charges to it was the thread **not running**: blocked in a lock
inside our hook (parking_lot locks were not recorded), or descheduled. This adds what is needed to say which, and which stage.

Nothing here has run on the title. Proof: unit tests (below), one end-to-end test through the real recorder, the recording-cost bench.

## What was added

### 1. Scheduler accounting on exact spans (`victory-core/src/critpath/sched.rs`)

An exact span (`stage_begin_exact` .. `stage_end(.., Exact)`) reads `/proc/thread-self/schedstat` (one `pread` of a per-thread open
descriptor: CPU ns run, run-queue delay ns) at both ends and writes the difference into the event: `e` = CPU ns, `f` = ns runnable but
not on a core, flag `span_flags::CPU`. The wall time of a span then splits into **running** (CPU), **runnable** (the machine is loaded:
a thread was ready and had no core) and **blocked** (the rest: a lock, a futex, a syscall). The stage timers that are exact spans
(`submit`, `submit_lock`, `slot_wait`, `execute`, `timeline_wait`, `fence_block`, `pipe_wait`, `present`, `publish`, `import`, `texture`,
`gpu_detile`) use it already. Bursts (`table_stamp`, list-record hooks) have no accounting (too frequent). A kernel without schedstat
leaves the flag off and the analyzer says `(no CPU data)`.

Cost (`cargo bench -p victory-core --bench critpath`, release): exact span 1.5 ns off, 44 ns on without accounting, **584 ns on with it**
(two ~270 ns reads). A frame has a few hundred exact spans on the title's threads, but thousands where `texture` / `import` run (heap-scan,
tex-prep), so keep the recorder on only for diagnostic loads (it already is).

### 2. Named spans (`victory-gpu/src/critspan.rs`)

Families are numbered from 256 on first use and named in the trace header. A span is one relaxed load while the recorder is off.

**Stages of the call** (exact spans nested in `submit`, innermost wins in the analyzer, so the `submit` row keeps only what is left):

| span | covers |
|---|---|
| `submit.stamp_join` | wait for deferred root-table stamps before the streams are cut (`stamp_defer::join_upto`; absent when the wait moved to the issue) |
| `submit.streams` | `list::vulkan_streams`: each list's stream cloned under the list's own lock |
| `submit.publish` | `roots::publish`: the submission's own root arguments |
| `submit.inject` | `measure_offsets`, `take_null_binds`, `prepare::inject` (the bind put in front of each pass) |
| `submit.plan` | `shared()`, lane choice, `take_value_waits`, carried slices, the `Pending` record |
| `submit.handover` | `xq().submit_pending`: the cross-queue model, its lock, async admission, merge |
| `submit.value_hold` | `value_hold::submit` (`VICTORY_VALUE_WAIT_HOLD`) |
| `issue` | `queue_issue::issue` whole, inline on the title's thread, or on `xqueue-release` with `VICTORY_SUBMIT_ASYNC` |
| `issue.stamp_join` / `.args_snap` / `.frame_dump` / `.framecap` / `.revalidate` | the hooks that read title memory or capture, before the locks / under them |
| `issue.after_execute` | everything after `execute_streams_with_waits` while the recorder and submit lock are held |
| `issue.free_retired` | retired imports freed (see 4) |
| `issue.release` / `issue.writes` | recorder and submit lock let go; the label / fence writes |
| `present.call`, `.sync_compute`, `.frame_dump`, `.framecap`, `.screenshot` | the title's `Present`: ordering the lanes, and each hook of the tail |

(`slot_wait`, `execute`, `submit_lock` stay the existing stage timers.)

**Locks** (a span is written **only when the acquisition really waited**: `LockStat` tries the lock first and the wait path starts the
span; off or uncontended = one `try_lock`, what `lock()` does anyway):

| span | lock |
|---|---|
| `lock.submitting`, `lock.compute_submitting` | the per-lane submit locks (`record::lock_submitting()`; also taken by `framecap` and the screenshot dump) |
| `lock.recorder`, `lock.recorder_compute` | the queue lock (`Shared::lock` / `lock_compute`; `BLOCKED` counters unchanged) |
| `lane_turn.graphics`, `lane_turn.compute` | the FIFO turn of a lane (`LaneOrder::acquire`) |
| `lock.xqueue` | the cross-queue model's lock (every `xq().*` call: submit, issued, signal, wait, present, label) |
| `lock.heap_roots`, `lock.heap_publish`, `lock.heap_owners`, `lock.dirty`, ... | every existing `LockStat` (they all became spans); `heap_publish` (the `PUBLISH` serializer) and `roots_shard` (list shards) are new |

Each also appears as `lock.<name>.{waits,wait_us,max_us}` in `counters-*.json`, with or without the recorder (the new ones are new keys).

### 3. Analyzer (`victory-harness/src/critpath/`)

An exact span's **own** time is its interval less the exact spans nested in it and less the recorded waits inside it (a futex wait the
walk charges elsewhere); its CPU / runnable are the span's less its children's. The walk now also tallies, per thread and family, the
wall time on the path and how it split (`FramePath::sched`). New `perf crit` lines, before the top-segments list:

```
perf crit     submit spans on the path, ms/frame, 21.2 in all (own time, nested spans taken out): submit 4.10 (run 1.20 + runnable 0.30 + blocked 2.60); lock.submitting 3.50 (run 0.00 + runnable 0.00 + blocked 3.50); ...
perf crit     job spans on the path, ms/frame, ...
perf crit     lock and lane-turn waits on the path, ms/frame (a span exists only when the acquisition blocked): submit lock.submitting 3.50; job lock.heap_roots 1.10; ...
```

(Numbers illustrative.) Up to four roles, 12 families each, rows under 0.05 ms/frame left out. `(of X measured: ...)` = only part of that
family's time on the path had accounting; `(no CPU data)` = none. Also in `victory-soak --critpath DIR`.

### 4. Two runtime fixes (default on) and a cached lookup

**`VICTORY_ISSUE_UNLOCKED` (default on; `=0` = old order).**
- **Retired imports/buffers freed outside both locks.** `issue()` called `remap::release_with_compute` inside the `Ok` arm, holding the
  recorder (the queue lock **every** thread that uploads a texture, builds a pipeline or takes a screenshot needs) *and* the lane's
  submit lock; it decides which retired things the GPU is past and then **drops them there**: each drop is `vkFreeMemory` /
  `vkDestroyBuffer` / an unmap. A frame that retires hundreds stood every other thread behind all of them. Now
  `remap::take_due_with_compute` does the decision under the locks (the guard-table unlisting, gates and `PendingUnlist` -> `Unlisted`
  stay ordered against this submission) and hands the entries back as `Gone`, freed (`Gone::free`) after `_submitting` is dropped,
  still inside the lane's turn, so the next submission of the lane is held back exactly as before. Test:
  `remap::tests::taking_the_due_things_frees_nothing_until_free_and_frees_what_release_would` (same things due, same counters, same
  entries kept, with and without; nothing dropped before `free`).
- **`texcopy::issued_on` skips its scan of every command of every stream** until a tagged copy was ever registered (`VICTORY_COPY_MEMORY`
  is off by default): with an empty job table it cannot find anything, so the output is identical; it ran under both locks every issue.

**`VICTORY_SLICE_TRACE` is read once** (`queue::slice_trace`): it was two `std::env::var_os` calls per `ExecuteCommandLists` (each takes the
process environment lock and walks every variable).

## What the code says (not measured)

### Under `VICTORY_SUBMIT_ASYNC=1` the title's thread still does

`submit_to_vulkan` up to the hand-over: the stamp join (unless it moved to the issue: `join_late`, default with the async submit),
`vulkan_streams` (a clone of every command of every list), `roots::publish`, `measure_offsets`, `take_null_binds`, `prepare::inject`,
`select_lane`, `take_value_waits`, the slice carry, **`admit()`** (waits up to 2 s on `space` while more than 64 submissions / 16,384
slices are unissued, 20 ms with a held queue: it is the only place the title is throttled, `async_admit_block_us`), the model lock for
`submit_deferred` + `kick` (publishes `STATS`/`LSTATS` under their own locks, wakes the worker), then after the call
`fence_async::submitted` (`run_after`: another model lock round). The title's `Signal`/`Wait` and `Present` bookkeeping (`queue_timeline`,
`isolator`, `skin_alloc`) also stay.

### It moves to `xqueue-release`

The `issue()` body: stamp join (`join_late`), `args_snap::inject`, `table_watch::gather`, **the lane turn, `slot_wait` (the GPU wait)**,
`SUBMITTING`, the recorder lock, `revalidate`, `execute_streams_with_waits` (recording + `vkQueueSubmit`), all the post-execute
bookkeeping, `remap` frees (now outside the locks), the label / fence writes, `xq.issued`. Frame dump, frame capture, the isolator and
serial fences switch the async submit off (`async_on()`), so `issue.frame_dump` / `.framecap` only exist on the title's thread.

### It does **not** change

- `submit.streams` (the clone is proportional to the frame's commands; nothing makes it cheaper but a list that is not cloned).
- `lock.xqueue` between the title thread, the worker and `Signal`/`Wait` callers: the same mutex; the async submit adds worker traffic to it.
- Anything a *different* thread holds the title waits on: `LOCK_RECORDER`, `heap_roots`, `roots_shard` (the submit thread reads the lists
  the job threads are recording), `stamp_defer` joins.

### Looked at, left alone

- `slice_carry::carried` (a loop over every slice of the submission, up to ~31k, with the recorder held): it is the ring's hazard
  stamp, and a slice that is rewritten before it is stamped would wait on a stale value, so it stays ordered with the issue.
- `recorder.completed()` (a timeline read) under the recorder: needs it.
- `contention_line` takes a global mutex per submission (at most once a 5 s does work): trivial, not worth a change unseen.
- `queue.rs` is 1,125 lines (cap 600): the new spans are the few lines they are, the split is for a change that is not this one.

## What to read on the next diagnostic load

```sh
scripts/gpu env VICTORY_CRIT_PATH=1 VICTORY_GPU_TIMESTAMPS=1 ./target/release/victory-soak --window --for 80 \
    --out target/loop/crit2 --max-rss 20480 -- ./target/release/victory run <title.exe> --execute
victory-soak --critpath target/loop/crit2        # or read the `perf crit` lines of report.txt
```

1. **`perf crit     submit spans on the path ...`**: for the family `submit` (what is left of the call after the stages below),
   `submit.streams`, `submit.publish`, `submit.inject`, `submit.plan`, `submit.handover`, `issue`, `issue.after_execute`, `execute`,
   `slot_wait`. Each carries `run + runnable + blocked`.
   - **blocked large, no lock span next to it**: a syscall or futex that is not one of ours (the allocator, `process_vm_readv`,
     `vkQueueSubmit` inside `execute`, the driver). `execute` blocked = the driver. Name it with `--profile-threads guest-20`.
   - **runnable large**: the machine is loaded (other builds); the path is longer than the code is. The w203 `job threads waited
     runnable` ~7 ms/frame was this.
   - **run large**: it is our code on the thread; the stage row says which.
2. **`perf crit     lock and lane-turn waits on the path`**: `lock.submitting` / `lock.recorder` / `lane_turn.*` on `submit` = it waits for
   the release worker, a texture upload or a screenshot holding them; the holder is the thread with the same family in its own row, or
   the top segment on `xqueue-release`. `lock.xqueue` = the model lock. `lock.roots_shard` / `lock.heap_roots` / `lock.heap_publish` on
   `job` = the job threads against the submit thread.
3. **`issue.free_retired`** on the worker or the title thread: what the retired frees cost, now off the locks. Compare `lock.recorder`
   on other threads' rows against a `VICTORY_ISSUE_UNLOCKED=0` run (a runtime switch, no warm).
4. **`submit.handover`** large with `VICTORY_SUBMIT_ASYNC=1`: admission (`xqueue.async_admit_block_us`), not the code.
5. `present.sync_compute`, `present.frame_dump`, `present.screenshot`: what the title's `Present` does beside the window sink
   (`present`).
6. The `top 10 segments` list is unchanged: `<role> hook <family>` rows are the same wall time the new lines split.

If the new `submit` row says blocked and no lock span explains it, the next step is a `wait?`-style one: add the missing lock (every
`LockStat` use is a span for free) or sample the thread (`--profile-threads guest-20`).

## Tests

- `victory-core`: schedstat parse / busy-then-asleep span (CPU ~ 20 of 40 ms), nesting of sched readings, `stage_begin` without accounting.
- `victory-gpu`: contended `LockStat` leaves one named span with its wait (own process: the recorder is switched on through the
  environment), a waiting lane turn leaves `lane_turn.<lane>`, family ids are stable, `remap` frees nothing until `free`.
- `victory-harness`: a span splits into run / runnable / blocked with its nested spans and recorded waits taken out; the lines name
  the lock waits and the split; `(no CPU data)` without accounting.
- Full suites: `victory-core`, `victory-gpu` (1,597), `victory-harness` (494): all pass.

## w203-w207 live (2026-12-20, single critical-path loads)

- **w205** (plain, `VICTORY_CRIT_PATH=1`): 11.8 fps, path 84.9 ms/frame. #1 `present.sync_compute` 18.4 ms/frame, all
  blocked: the title's `Present` waited until its queue's held backlog (graphics lists behind label waits for compute
  lists the title had not submitted yet) was issued. Then job title 15.0, table_stamp 8.6, timeline_wait 7.3.
  `issue.frame_dump` 4.9 ms is the `--dump-at` pass-target walk near the dump time (tooling, not plain play).
- **w204** (`SUBMIT_ASYNC=1`) and **w206** (`PRESENT_DEFER=1`): 4.5 / 4.2 fps, slow mode. Texture binds cost 1.2-2.5 ms
  instead of 0.4-0.5 with E cores 98-99 % busy: `scripts/quiet-host` had moved other users' builds onto all 12 E cores,
  where our `tex-make` workers run. quiet-host now keeps the first 4 E cores free.
- **w207** (`PRESENT_DEFER=1`, quiet-host fixed): **12.2 fps, frame 81.2 ms, GPU 51.1, busy 63 %**; presents waiting 0;
  submit hooks on the path 43.7 -> 13.5 ms/frame; picture unchanged (lit 90 %, final 84 %). `VICTORY_PRESENT_DEFER` is
  now **default on** (`=0` = the old wait). The path is now the job threads: job hooks 33.6 (table_stamp 15.4,
  execute_indirect 6.3, other 4.6, set_pipeline 3.5, dispatch 2.7) + job title 33.3 + submit hooks 13.5.

## w208 (2026-12-20): monitorx/mwaitx patched, job title split (`VICTORY_CRIT_HLE=cold`)

`target/loop/w208-critpath-waitpatch`, same env as w207 plus the Linux wait patch (`39838ea4`) and the title/HLE split
(`cdfd4426`). 11.0 fps steady, frame 89.9 ms, GPU 48.2 ms (busy 53 %); one load, host noise not controlled, so the
fps is not compared with w207 (12.2). Picture unchanged (lit 91 %, final 87 %).

- Path 91.4 ms/frame (p50 59, p90 177) = job title 32.0 + job hooks 31.5 (table_stamp 12.5) + submit hooks 17.5 +
  **job hle 8.2** + other 2.2.
- **job title = run 15.3 + runnable 0.3 + blocked 16.4.** Runnable is ~0: not short of cores. Blocked is a wait we do
  not record. The suspect is the VRAM-tile fault path: `devmem.svc.answers` 2,787 at 4.3 ms each (12.0 s over the run,
  max 307 ms), `vram_tiles.demoted_by.fault` 2,081, promoted 29,916 against demoted 12,457. Fault answers are not
  recorded on the path, so they would show as "title blocked".
- **job hle Sleep 8.1 ms/frame: 24,342 `Sleep(0)` calls a frame from `+0x4fb0c27`.** This is the title's fence wait at
  `+0x4fb0ad0`: monitorx/mwaitx on a 64-bit counter `[rdi]` until it reaches `rsi`, then `Sleep(0)`. With the
  patch it is a `Sleep(0)` spin. It waits for a value we write, so its time belongs to whoever writes that counter;
  the recorder cannot see that yet.
- Being named, CPU-only, before the next load: fault waits recorded on the path and the churn cut; the fence spin
  turned into a recorded value wait with its writer.

### w208 per frame: the mean is hitches, and the hitches are scene changes

`victory-soak --critpath target/loop/w208-critpath-waitpatch --frames 425`, binned by path length:

| path per frame | frames | ms in all |
|---|---|---|
| < 50 ms (mostly `GPU-wait`: GPU-paced) | 177 | 5,995 |
| 50-80 | 102 | 6,564 |
| 80-120 | 76 | 7,448 |
| 120-200 | 38 | 6,019 |
| >= 200 | 32 | 12,319 |

The 70 frames over 120 ms are 48 % of the window, and the 32 over 200 ms are 32 %. Their top segments are single stretches of
150-480 ms: "job title" (blocked), "job hle Sleep" (the fence spin, up to 248 ms), "submit hooks" (up to 553 ms),
"job hooks" (up to 466 ms). In time they line up with bursts of **new pipelines** (`first bind pipeline` lines a second):
126 at 17:31:07 and 78 at :08, with frames 14329 -> 14354 in 7 s (about 3.5 fps). The same bursts carry
`VICTORY_VRAM_SHADOW: the CPU touched a shadowed range` and a devmem backlog stall at :11. Between bursts (17:31:12-23),
2-6 new pipelines a second and 190 frames in 11 s (~17 fps), close to the GPU's ~20 fps (48 ms). **Reaching GPU-bound
is mostly about scene-change hitches**: new pipelines (queue 30-150 ms, link up to 90 ms each, submissions blocked in
`pipe_wait`), tile/shadow faults and the stalls that chain behind them. The per-frame mean of `table_stamp` and
the other hooks is the smaller part.

### The wait patch took effect (w207 vs w208 profiles of guest-19, 199 Hz)

Samples inside the title's fence-wait function `+0x4fb0ad0` (the monitorx/mwaitx loop): w207 835 of 6,094, w208 13 of
6,273. The loop is now a `Sleep(0)` spin with no SIGILL per pass; what is left on the path is the wait itself (8.1
ms/frame of `Sleep` calls), which belongs to whoever writes the counter.

## w209 (2026-12-20): the four merged fixes plus an uncapped store prefetch. Void for speed.

`target/loop/w209-critpath-merged`: pipeline link lane (`38cd126b`), VRAM-tile fault cuts (`d78336f6`), job-thread hook
cuts r4 (`c0339ed8`), fence-spin tracing (`e93e283f`), and `VICTORY_STORE_PREFETCH_MAX_PSS_MIB` left at its default (9216).
The result was 3.69 fps, frame 257 ms, GPU 72 ms (busy 24 %), with `bind_placed` texture making at 109 ms/frame. **Void:** the user's
yapfast builds ran through it (load 15.7 at start, 36.8 at the end; CPU pressure avg60 58 %, memory avg60 11 %, 4 GB of swap
in use), and our PSS peaked at 14.8 GiB against w208's 10.8 (the prefetch imported 548 of 1,361 entries before stopping at
9,277 MiB). Texture making was ~24 ms an image against ~3 in w208.

What it shows regardless of speed (the new recorder lines):
- **Fault waits on the path: ~14 ms/frame over all roles** (job 5.1, guest-1 5.1, guest-8 2.0, guest-5 1.7). Demote answers were
  1,598 at 7.2 ms each, and `other` 120 at 31 ms. `fast_banned` 487 (0 before). Faulting instructions: `+0x2b2636f`, `+0x4de7c30`,
  `+0x75885`, `+0x4dace4e`, `+0x50e23ed`.
- **The title's `Sleep(0)` spin is mostly a GPU wait**: 5.25 ms/frame of 6.5 ended by a GPU completion (fence publication),
  0.38 by `xqueue-release`, and 0.89 with no write seen. 5,025 of 5,068 spin runs were matched to a write of ours.
- `owed_tables.deferred` 182,020, `forgotten` 181,994, `paid` ~0: the dead-dispatch tables are skipped as intended.

Next: the same load with the old cap (1536), so the four fixes are measured without the prefetch's memory, on a quiet host.

## w210 (2026-12-20): the four merged fixes, prefetch cap 1536 as before. GPU busy 53 % -> 73 %.

`target/loop/w210-critpath-cap`, started at load 13, same env as w208 plus the fixes. **12.3 fps by wall (11.6 steady
window), frame 81.3 ms, GPU 57.6 ms/frame, busy 73 %** (w208: 11.0, 89.9, 48.2, 53 %). No Xid; picture lit 91 %, final 86 %.

| on the path, ms/frame | w208 | w210 |
|---|---|---|
| job title (run + runnable + blocked) | 32.0 (15.3 + 0.3 + 16.4) | 23.0 (14.0 + 0.1 + 8.9) |
| job hooks (table_stamp) | 31.5 (12.5) | 25.9 (11.9) |
| submit hooks | 17.5 | 10.2 |
| GPU-wait | ~0 | 16.9 (busy 16.4) |
| job hle (`Sleep(0)` spin) | 8.2 | 0.15, the spin now charged to the GPU it waits for (15.7 ms/frame ended by a GPU completion) |
| fault waits, all roles | not recorded | ~1.5 |
| total | 91.4 (p50 59, p90 177) | 80.9 (p50 74, p90 141) |

Frames over 200 ms: 32 (12.3 s, 32 % of the window) -> 23 (7.5 s, 20 %). The rest are single stalls of 150-460 ms,
in "job hooks" (370, 306, 241, 217 ms), "job title" blocked (461, 287, 271 ms), an `xqueue-release` hook (450 ms), and a
fault (252 ms). Fault waits on the path fell from ~14 ms/frame (w209, noisy) to ~1.5. `pipe_wait` on the path fell from
3.1 + 0.7 to 0.86 + 0.

**Host PSS 18.7 GiB against w208's 10.8**, mostly title XMem pages (memfd 6.5 -> 10.5 GiB) and "other anon" (2.1 -> 5.1).
Driver pipeline memory is the same (4.96 GiB), VRAM promotions halved, and host pages are not punched in either run. The
scene differs (hair pixels 168k -> 35k), so the title probably streamed more; not ours to cut, but close to the 20 GiB
ceiling, so watch it.

Next (CPU-only): name the hook inside each long "job hooks" stall and the wait behind long "title blocked" stretches,
then cut them; `table_stamp` (11.9 on the path, 98.5 ms/frame over all threads) remains the biggest steady hook.

## w211 (2026-12-20): no `--dump-at`, round 5 and the stall analyzer merged. Void (late world, host load).

`target/loop/w211-critpath-nodump`: 3.3 fps, GPU busy 21 %. The world came at 52-68 s (w210: 18-28 s), so the 26 s "steady"
window was the first-world burst (pipelines still being made: `pipe_wait` 18.9 + 11.4 ms/frame on the path). The user's
yapfast test loops ran through it (load 24-30). Its stall table is still useful: 58 stretches >= 50 ms, 65 % of the path, all
asleep in `__futex_wait` (title blocked up to a `ReleaseSemaphore` burst; `table_stamp`; `pipe_wait`), plus title stretches in
`unlink_file_vma_batch_final` / `vm_mmap_pgoff` (the title's own munmap/mmap, i.e. the mmap lock). Next load: `--for 120`
so the steady window (second half) starts well after the world, and a stricter gate (load < 14, six checks in a row).

## w212 (2026-12-20): `--for 120`, quiet start (load 6.7). Valid, and worse than w210: the mmap lock.

`target/loop/w212-critpath-long`: steady window 60-120 s, **6.8 fps (wall), frame 146.6 ms, GPU 67.6 ms/frame, busy 43 %**.
The world came at 23-34 s. The "cold cache" flag is 2 new translations in 0.6 s (same SPIR-V cache dir as w210), so it is
not the cause. Path 127 ms/frame: job hooks 44.5 (table_stamp 22.5) + job title 42.7 + submit hooks 26.3 (value_hold 8.3,
plan 6.7, execute 6.3) + GPU-wait 10.2. **Stalls >= 50 ms: 151 stretches, 49 % of the path** (w210: ~20 %), named by the new
kernel-wait sampler:
- `table_stamp` asleep in `__futex_wait`: 18x, 4.25 s (max 589 ms), all job threads together.
- `submit.value_hold` / `submit.plan` asleep in **`process_vm_rw`** (value-wait reads of title memory through
  `process_vm_readv`): 15x 3.2 s + 7x 1.0 s + 5x 0.7 s.
- job title asleep in `__futex_wait` up to a `ReleaseSemaphore` burst, or in **`vm_mmap_pgoff`** (the title's own
  mmap through our HLE).

Reading: a **kernel mmap-lock convoy**. Every mmap/munmap/mprotect takes `mmap_lock` for writing: the title's VirtualAlloc
and XMem calls, and our VRAM-tile `mprotect` (w210: 7,191 protect calls, 4.9 s wall). Page faults and `process_vm_readv`
take it for reading and queue behind a writer; a thread that holds one of our locks while it faults or reads makes the other
job threads' futex waits. Being fixed CPU-only next.

## w213 (2026-12-20): mmap-lock fixes merged (`7af15328`). GPU busy 43 % -> 70 % on the 120 s run.

`target/loop/w213-critpath-mmaplock`, quiet start (load 6.0), same 60-120 s window as w212. **9.9 fps steady, frame 105.8 ms,
GPU 69.2 ms/frame, busy 70 %** (w212: 6.7 fps, 146.6, 67.6, 43 %). Path 96.4 ms/frame = job title 41.6 + job hooks 32.8
(table_stamp 13.0) + GPU-wait 13.1 + **submit hooks 5.9 (w212 26.3; `process_vm_rw` gone from the stall table)**. Stalls >= 50 ms:
105 stretches, 27.8 % of the path (w212 48.9 %).

Left in the stall table:
- job title asleep in `__futex_wait` with no recorded wait (4.2 s, max 1,575 ms; plus 1.1 + 0.8 + 0.7 + 0.5 s variants). With
  `VICTORY_CRIT_HLE=cold` the hot imports (critical sections, SRW locks, WaitOnAddress) are not recorded, so this is most
  likely the title waiting on one of its own locks. Next: one load with `VICTORY_CRIT_HLE=all` to name it.
- job title in `vm_mmap_pgoff` (0.65 s): still the mmap lock.
- `table_stamp` in `__futex_wait` (8x, 0.88 s) and in **`hrtimer_nanosleep`** (7x, 0.50 s): our own code sleeps inside the
  stamp path.

## w214 (2026-12-20): diagnostic load with `VICTORY_CRIT_HLE=all`

`target/loop/w214-critpath-hleall`, same flags as w213 but every HLE import recorded (costs time itself, not a perf run).
**11.2 fps steady, frame 93.9 ms, GPU 63.3 ms/frame, busy 67 %.** Path 82.6 ms/frame = job title 32.1 (run 18.3, blocked
13.6) + job hooks 30.4 + GPU-wait 11.4 + submit 4.9. Stalls >= 50 ms: 22.2 % of the path.

- The title's `__futex_wait` stalls lie between a `QueryPerformanceCounter` and a `ReleaseSemaphore`. No HLE import sits
  between them, so it is not a critical section / SRW / WaitOnAddress of ours.
- **The render thread's profile names it: guest-19 is sampled inside `dstorage::exec::execute_all` (a rayon `install`), under
  `IDStorageQueueX::Submit`.** Our Submit is synchronous (`portable_queue.rs`: reads, inflate, statuses and fence signals all
  before it returns). The title's frame thread therefore waits for its streaming I/O, which the console does asynchronously.
  Submit is a COM method, not an import, so the HLE spans never saw it. Fix in progress: `VICTORY_DSTORAGE_ASYNC`.
- Also seen: `vm_mmap_pgoff` 0.9 s (title mmaps through our HLE) and `read_extent_buffer_pages` 0.4 s (file-backed page reads).

## w215 (2026-12-20): async DirectStorage Submit (`4c0d9628`) + stamp-wait bound (`af13b1d7`). No fps change.

`target/loop/w215-critpath-async`, quiet start (load 6.7), `VICTORY_CRIT_HLE=cold`. **10.5 fps steady, frame 98.5 ms, GPU 64.0
ms/frame, busy 67 %** (w213 9.9 / 70 %, w214 11.2 / 67 %: the same, within run spread). Path 94.4 ms/frame = job hooks 38.8
(table_stamp 14.0, execute_indirect 8.3, dispatch 6.5, set_pipeline 4.4) + job title 36.3 + submit 7.9 + GPU-wait 7.1. Stalls
>= 50 ms: 25.3 % of the path.

- The async Submit works: `submit_ms` is 19 ms over 3,046 submits, longest 1 ms, and the worker queue was never deeper than 1.
  The render thread now spins in `dstorage::queue::status_is_complete` (453 of 8,178 samples): the title polling for its data, as on the
  console. The worker ran 61 s of the 120 s, and decode took 98 s summed over the read pool, for 14 GB written into title memory.
- The title's stalls are therefore not Submit. They are the **mmap lock**:
  - `vm_mmap_pgoff`: 12x, 2.0 s.
  - `vma_prepare`: 0.9 s.
  - `process_vm_rw` on the job threads after `list_record.other` / `heap_roots`: 11x, 1.0 s. This is code of ours still calling
    `process_vm_*`.
- Lock holders in the counters:
  - 3,257 Vulkan host-pointer imports (11.0 s, p99 25 ms, max 209 ms; ~350 of them on job threads).
  - 25,284 VRAM-tile `mprotect`s (7.3 s wall against 0.5 s CPU; `REG` held 27 s).
- Next: mmap-lock round 2 (process_vm_* off the job threads, fewer and shorter import pins, merged mprotects), and the job-hook
  lock waits (r6).

## w216 (2026-12-20): + hook cuts r6 (`d991c64e`) + mmap-lock r2 (`b7735494`). GPU busy 67 % -> 75 %.

`target/loop/w216-critpath-r2`, start load 10.1. **11.0 fps steady, frame 98.1 ms, GPU 75.2 ms/frame, busy 75 %.** Path 83.8 ms/frame =
job hooks 31.7 (table_stamp 12.5, execute_indirect 7.2, other 4.1, dispatch 4.1) + job title 28.9 + GPU-wait 13.4 + submit 4.4.
Stalls >= 50 ms: 20.3 % of the path (w215: 25.3 %). The `process_vm_rw` rows are gone (`store_direct.direct` 16.0k,
`refused` 11.6k).

- **Top stall: the title in `vm_mmap_pgoff`, 12x, 1.9 s.** The new `xmem.mmap.*` counters name it. The title maps physical pages
  ~1,900 times a second: `map_shared` 226k calls, 6.5 s, ~1.9 pages a call; `map_zero` 31k calls, 3.4 s. Each call is one
  `mmap_lock` write.
- **Imports:** 2,792 imports, 13.1 GB, of which **8.7 GB are reimports**; driver alloc 5.65 s, max 800 ms.
- `REG` held 20.9 s, max 76 ms; `reg_wait` 8.6 s.
- Being cut, CPU-only: XMem map call coalescing and no-op skips, reimports, `REG` hold.

## w217 (2026-12-20): + REG light publish (`295894aa`), XMem map no-op/zero/sort (`9075503b`), import grow/clip (`7ff35b0f`). No fps change.

`target/loop/w217-critpath-r3`, start load 7.0. **10.8 fps, frame 95.0 ms, GPU 61.7 ms/frame, busy 65 %.** Path 85.2 ms/frame = job
hooks 35.8 (table_stamp 15.6, execute_indirect 7.9) + job title 27.7 + GPU-wait 11.3 + submit 5.9. Stalls 17.6 % of the path
(w216 20.3 %). Top stall still the title in `vm_mmap_pgoff`: 22x, 3.5 s.

What the new counters say:
- **REG hold: 20.9 s -> 6.8 s.** The light publish works. Job threads, however, spend **43.8 s in `keep_whole` ops** (7.1 M ops; 1,731 synchronous
  promote batches, 39.9 s; max 4.6 s) against only 0.25 s waiting for `REG`. That is their own synchronous promotes (upload plus fence wait).
  The untagged `REG` site `other` waits 18.5 s.
- **XMem maps:** the no-op skip finds nothing. Of the maps, 75.9k are over unmapped ranges and 53.7k continue the previous call's page.
  The 10.6k zeroes are all over file-shown pages, so they still need an `mmap`. The title truly maps new pages; only lazy mapping could fold them.
- **Reimports: 9.9 GB of 14.8 GB.** `span_grow` re-pins its whole union per step: 36 imports = 6.5 GB. `grow.made` is only 7,
  `skipped_room` 66. `fill.fill` 1.9 GB, `fill.other` 0.9 GB.
- Next (CPU-only, running): `keep_whole` promotes off the job threads; span_grow / fill reimports.

## w218 (2026-12-20): + keep_whole async (`692db3e3`) + window restore / fill clip (`e5703871`). 10.9 fps, GPU busy 70 %.

`target/loop/w218-critpath-kw`. **10.9 fps, frame 95.9 ms, GPU 66.2 ms/frame, busy 70 %.** Path 91.3 = job hooks 38.0 (table_stamp 14.0,
execute_indirect 9.9) + job title 26.5 + GPU-wait 15.8 + submit 6.2. Stalls 21.4 %; top is still the title in `vm_mmap_pgoff` (19x, 3.0 s).

- **keep_whole:** synchronous promote time 39.9 s -> 1.8 s (`batch_us`). 8.67 M of 9.26 M calls take the fast path. What is left:
  `fallback_demote`, 777 calls, 5.9 s. The REG sites tagged this time wait: `backing_write` 8.8 s, `demote` 2.2 s, `remap` 2.2 s,
  `exclude` 1.4 s.
- **Regression found and reverted (`334c8848`):** `VICTORY_FILL_CLIP_NEXT` raised fill imports 1,746 -> 9,165 (27 GB of fill-over-fill
  re-pins; import alloc 4.6 -> 7.3 s). It is now off by default. Window restore worked (45 restored), and `span_grow` re-pins fell 6.5 -> 2.6 GB.
- Next, CPU-only, running: an mmap-lock holder census (who holds the lock during the title's `vm_mmap_pgoff` stalls), and the
  execute_indirect hook.

## w219 (2026-12-20): + EI hook cuts (`6dd84947`), FILL_CLIP_NEXT off (`334c8848`), mmap census (`a130bea1`). Stalls 21 % -> 12 %.

`target/loop/w219-critpath-census`. **10.8 fps, frame 92.2 ms, GPU 68.5 ms/frame, busy 74 %.** Path 92.1 = job hooks 38.7 (table_stamp
13.9, execute_indirect 9.0, other 4.4, set_pipeline 3.8) + job title 27.7 + GPU-wait 13.1 + submit 6.2. **Stalls >= 50 ms: 12.1 % of the
path** (w218 21.4 %). The title's `vm_mmap_pgoff` stalls are down to 9x, 0.66 s (w218 19x, 3.0 s).

- **mmap census.** 196 episodes, 16.8 s of lock waiters in all. Every one of the 15 lock-wait stalls on the path overlaps an episode,
  and 10 of them name a holder. Top holders, by ms of overlapped stalls:
  - `dstorage-cache` in D `reserve_bytes`: 102 ms (the inflate cache's file writes);
  - import prefault on `heap-publish` / `xqueue-release`: 26 + 26 ms;
  - XMem maps on guest-19: 13 ms;
  - `brk` on `vk-record-1`: 10 ms;
  - `tile.map` on `vram-shadow`: 9 ms.
  
  Queued waiters: guest-19 / guest-18 / `vram-shadow` in `vm_mmap_pgoff`, and `vram-promote` in `do_mprotect_pkey`.
- The remaining path is steady per-call hook cost, not stalls:
  - **`ExecuteIndirect`:** 4.2 M calls, 29.5 s. Most of it is `flush` (11.7 s; 624 calls over 1 ms) and `compute_hooks` (10.4 s).
  - **`table_stamp`:** 7.5 M tables, 67 s summed over threads. Witnesses skip 9.8 M slots and miss 31.7 M (28.1 M of them absent).
  
  Both are being cut (CPU-only agents).
- GPU side, for later: 2,407 `ALL_COMMANDS` marks/frame, and ranks 41+ are 47 % of GPU time (1,251 small pipelines).

## w220 (2026-12-20): GPU-bound. 13.2 fps, GPU busy 80 %.

`target/loop/w220-critpath-hooks`: + ExecuteIndirect r2 (`3b7f9d52`: table walk memo, note repeat, slice compose) + table stamp r7
(`216086cd`: tile-proof revalidation, batched owed counters). **Score: `GPU-bound (GPU busy 80%)`, 13.2 fps steady, frame 79.1 ms, GPU
63.3 ms/frame** (w219: 10.8 fps, 92.2 ms, 74 %). Path 75.8 ms = job hooks 30.1 (table_stamp 11.0, execute_indirect 6.9) + job title 21.4
+ GPU-wait 15.3 + submit 4.9. Stalls >= 50 ms: 9.4 % of the path. Start load 12.0 (the host was not idle), one run.

From here the frame is the GPU's (63.3 ms/frame):
- The top 10 pipelines are 17.2 ms/frame. Their translations are 5.7x the console's instruction count; `CS_FormulaOperation` is 50x.
- Ranks 41+ are 48 % of GPU time (1,227 small pipelines, 15.8 us/bind).
- There are 2,254 `ALL_COMMANDS` marks/frame.
Next phase: the shader translator.

## w221 (2026-12-21): translator phase 2, first batch. GPU 63.3 -> 55.6 ms/frame (-12 %).

Merged and warmed once (636 pipelines rebuilt, 0 refused):
- `VICTORY_BARRIER_UNIFORM_VALU` (`ced08d57`): `CS_FormulaOperation` leaves the per-lane state machine.
- `VICTORY_LICM_DEDUP` (`7e9e33b0`): one hoisted resolve per structural value. Shadow-mask hot-loop global loads -33/-37 %.
- `VICTORY_TYPED_COLD_PIN` (`6e7f89da`): the cold typed-fetch decode stays a call in modules over ~60k instructions. ActivateRays -48 % words.

`victory shader-stats` (driver SASS, offline):

| kernel | SASS insts | shared | local |
|---|---|---|---|
| `CS_FormulaOperation` | 26,952 -> 10,504 | 45,072 -> 0 B | 384 -> 0 B |
| shadow masks | 23,496 / 25,968 -> 21,160 / 23,504 | | |

The shadow masks still use 168 registers.

`target/loop/w221-translator-p2`: **13.1 fps, frame 76.8 ms, GPU 55.6 ms/frame (w220 63.3), busy 72 %**, so the frame is CPU-bound again at
the same fps.

| pipeline | w220 ms/frame | w221 ms/frame |
|---|---|---|
| `CS_FormulaOperation` | 1.2 | out of the top 14 |
| HairOnly | 1.65 | 0.68 |
| Checkerboard | 3.69 | 3.03 |
| Gather16 | 1.74 | 1.46 |

The lit world came at 46.7 s; 16 translations happened in the run.

## w222 (2026-12-21): depth export fix, prologue trim, clzero patch, RayBinning counter in VRAM

Merged since w221: `VICTORY_FRAG_DEPTH_EXPORT` (1,171 depth-writing pixel programs never stored their depth; now
they do), `VICTORY_PRIVATE_DEAD` / `_DEAD_SUBGROUP` / `_ROOT_NONWRITABLE` (prologue trim), `VICTORY_LICM_MIN_SITES`
(off), `VICTORY_PATCH_CLZERO` (title `clzero` loops patched to plain stores: `clzero.patched` 5, `emulated` 5, as
predicted), `VICTORY_RAYBIN_COUNTER`. One warm (3,339 built, 0 refused, 226 s).

- **15.1 fps steady (w221 13.1), frame 65.6 ms (76.8), GPU 55.1 ms/frame (55.6), busy 84 %: GPU-bound.**
- Critical path 62.2 ms/frame: job hooks 23.5 (table_stamp 7.8, execute_indirect 6.1), job title 17.1 (w221 ~21),
  GPU-wait 12.5, submit hooks 5.7.
- Top GPU: CS_ComputeDerivedLightClusters 2.64, Checkerboard_NoHair 2.06 (w221 3.03), RayBinning 1.71 (2.86),
  Gather16 1.60, Gather_Classified_2 1.31, HairOnly 1.25, ActivateRays 1.23.
- **Crashed at 58 s**: unhandled write fault `+0x2bd416e` (title global array at 0xfaf14510) inside a VRAM shadow
  range that had just been re-armed after a ban (0xfae6a410) while an overlapping shadow (0xfae6a370) went home
  (Straddle). Never seen before; being fixed on the CPU (`docs/status/vram-shadow-fault-2026-12-21.md`). No Xid.

## w223 (2026-12-21): orphan-page recovery, `--dump-at 90`

- **Ran past --for (120 s), no crash, no Xid**; `orphan.*` all 0 (the w222 crash did not recur, so the recovery
  was not exercised).
- **Picture at 90 s (`docs/status/w223-at90.png`): a fully lit cutscene** (faces, hair, cap print, badge, neon), no
  skinned-mesh wedges. lit-world: gbuffer 91 % | lit 91 % RGB max 1/1/1 | final 78 %. First run with
  `VICTORY_FRAG_DEPTH_EXPORT`.
- 10.5 fps, frame 98.0 ms, GPU 71.8 ms/frame, busy 72 % (CPU-bound by the score rule); host load 24.
  Not comparable to w222 (that run's steady window was 27-58 s; this one 60-120 s with one pass dump inside it).
  Against w221 (same window) nearly every kernel is 30-50 % slower (Checkerboard 3.03 -> 4.51, RayBinning 2.86 ->
  3.20, light proxy 0.66 -> 2.03, HairOnly 0.68 -> 1.58) and `PS_LinearDepthOpaque` 1.30 -> 1.76 ms/frame
  (now writes depth). A broad slowdown, not one kernel: the pass dump, the scene (night cutscene) or GPU contention.
  `fa264909` 4.06 ms/frame (shadow banned; fixed by `VICTORY_SHADOW_SCRATCH`, merged after this run).

## w224 (2026-12-21): `VICTORY_SHADOW_SCRATCH`, plain (no dump)

- 120 s clean, no Xid, `orphan.*` 0. **10.0 fps, frame 106.0 ms, GPU 66.3 ms/frame, busy 62 % (CPU-bound)**;
  top CPU `bind_placed` 63.9 ms/frame (texture 45.8 of it), critical path 99.4 ms/frame (w221 76.5): job hooks 38.0,
  job title 25.4 (21.2), GPU-wait 21.7 (10.6). Host load 23-30 (as w221), job threads waited runnable 8.6 ms/frame (5.1).
- **`fa264909` unchanged at ~4.1 ms/bind** in every 5 s window after the first: both 5.99 MB shadows were created
  (`scratch.shadows` 2, never sent home or banned) but the dispatch stopped using them after one window
  (1.87 ms/bind). Being looked at.
- w223/w224 are both ~25 % slower than w221 on the title's own code and on nearly every GPU kernel at once; at idle the
  card shows 28 % utilisation from another process (`test_screen_source`, a user project) and its desktop apps, so part
  of it is likely the machine. Not settled: no A/B run (goal rule).

## w225 (2026-12-21): shadow window keep, conservative depth modes

- **`fa264909` CS_ComputeDerivedLightClusters: 4.1 -> 0.12 ms/bind** from the second 5 s window on (per-window
  ms/bind 3.91 1.14 0.12 0.14 0.12 ... 0.09). `vram_shadow.scratch.audited` 2167 slots: `served` 2090, `host` 0,
  `host_stale` 0, `no_shadow` 77 (the first frames). `vram_shadow.window.lost` 0, so the shadows were not displaced in
  this run; what kept w224 on the host is still not named, but the stamps are now audited each dispatch.
- 120 s clean, no Xid. **6.29 fps, frame 142.6 ms, GPU 68.2 ms/frame, busy 46 %: CPU-bound, and the machine was
  busy**: other processes 20 % of the P cores (w221 8 %), load 26-32, swap in use, job threads waited runnable
  11.0 ms/frame; title's own code 37.8 ms/frame on the path (w221 21.2). Top CPU `bind_placed` 111 ms/frame
  (texture 72). Not a measurement of our changes.
- Top GPU: Checkerboard_NoHair 4.66, Gather16 2.21, ActivateRays 2.09, LinearDepth pre-pass 1.85, HairOnly 1.48.

## w226 (2026-12-21): `VICTORY_LICM_VARS=auto`

- 120 s clean, no Xid. **11.0 fps, frame 95.4 ms, GPU 72.1 ms/frame, busy 76 %**; host load 11-14 (quieter than
  w223-w225). Critical path 90.4 ms/frame: job hooks 37.3 (table_stamp 13.5), job title 28.6, GPU-wait 12.8.
- Light clusters `fa264909` stay at ~0.11 ms/bind from the third window on.
- Gather16 `e93df671` 1.72 ms/frame (offline SASS -7 %, local spill 112 -> 80 B with `auto`).
- **New: the strand-hair solver is 25x slower per dispatch** (`4105abc0` SolvePerVertConstraint 0.10-0.15 ->
  1.25..5.2 ms/bind, growing over the first 30 s; `4411bf2b` 1.86, `aae719f5` 0.70): 11 ms/frame, the top GPU cost.
  Their SPIR-V is byte-identical to w225's and no runtime code changed between the runs: run-time state, not the
  translator. Being traced; the next load logs their placement (`VICTORY_PLACEMENT_KERNELS` += 4105abc0,4411bf2b,aae719f5).

## w227 (2026-12-21): hair placement logging (`VICTORY_PLACEMENT_KERNELS` += `name:smh_sim`)

- 120 s clean, no Xid. **13.6 fps steady (best full 120 s run so far), frame 75.2 ms, GPU 59.5 ms/frame, busy 80 %**;
  host load 13. Top CPU table_stamp 55.2 ms/frame (over all job threads).
- A fast load for the hair solver: `4105abc0` 1.71 ms/bind in the first window, then 0.11-0.26. Its two
  double-buffered 2.8 MB ranges (0x7355e1c580, 0x73560ca5f0) were shadowed at 04:31:17/18 and the placement census
  shows them `shadow` and a 94 MB view `tile`. In slow w226 the same two shadows were also created (04:18:00/01),
  never sent home, and the solver stayed at 2-5 ms/bind: "created but not served", as `fa264909` in w224. A stamp
  audit for every placement kernel is being added to name the mechanism.

## w228 (2026-12-21): stamp audit for every placement kernel, window check on all shadows

- 120 s clean, no Xid. 11.7 fps, frame 88.2 ms, GPU 69.1 ms/frame, busy 79 %; host load rose 15 -> 34 during it.
- **A slow-hair load, and the audit names the operand**: `4105abc0` 2.0-5.4 ms/bind all run. The 12.6 MB range
  0x7355100000 (slot 16) is `keep_whole ... why="host_banned"` at 04:46:28 and then `shadow-verdict ... excluded`;
  it stays `class=Host` for the whole run. Same two lines in slow w226; in fast w227 the same range is
  `why="cooling"` and then `created`. Three 2.6 MB views (slot 12) are also Host; the 2.8 MB 0x73560ca5f0 is Served.
- `vram_shadow.window.lost` 9 / `republished` 9 (the all-shadow window check repaired 9 displaced windows, 26 MB).

## w229 (2026-12-21): `VICTORY_VRAM_SHADOW_EDGE_BAN`

- 120 s clean, no Xid. **GPU 52.2 ms/frame (lowest yet)**, 10.5 fps, frame 95.3 ms, busy 56 %: CPU-bound.
- **Hair fix proved live**: the tail granule of 0x7355100000 was host-banned again (`edge_ban_tolerated` 11, log
  "a host-banned edge granule is the neighbour's, not the range's; the shadow goes on"), the shadow was created
  at 04:58:32, slot 16 audits `Served`, and `4105abc0` ran 0.10-0.15 ms/bind from the second window on.
- Critical path 85.4 ms/frame (p50 67.6): job hooks 40.4 (table_stamp 14.9, execute_indirect 9.3), job title 23.6,
  submit hooks 8.2, GPU-wait 7.8. **Stalls of 50 ms or more are 17.1 % of the path**: table_stamp in
  `__futex_wait` 8x 1.95 s (max 1,165 ms), submit `execute` futex 6x 520 ms, title in `vm_mmap_pgoff` after
  `lock.reg.remap` 5x 483 ms, list_record.dispatch 5x 411 ms.

## w230 (2026-12-21): `VICTORY_DEMOTE_READY_BATCH` (not a measurement)

- 120 s clean, no Xid, but **host load 34-35 during the run** (a delegate's cargo build ran beside it; my mistake:
  no load beside agent builds): 6.29 fps, title code 43.3 ms/frame on the path (w229 23.6). Not comparable.
- Useful even so: keep_whole fallback demotion 3.19 s over the run (w229 9.8 s), REG acquisitions in the ready
  lookup 5,656 for 15,477 tiles; hair solver 0.10-0.21 ms/bind (fast again). Largest stall class now
  `submit hooks execute blocked in __futex_wait` 14x 1.97 s (URGENT_FLUSH suspected, see stamp-stalls doc).

## w231 (2026-12-21): `VICTORY_DEMOTE_REG_MERGE`

- 120 s clean, no Xid. 11.4 fps, frame 89.4 ms, GPU 63.6 ms/frame, busy 71 %; host load 18-25 (user builds; other
  processes 17 % of the P cores), job threads waited runnable 10.6 ms/frame.
- **Stalls on the path 17.1 % (w229) -> 12.0 %**; `table_stamp in __futex_wait` 8x 1,953 ms -> 4x 460 ms.
  Critical path 87.4 ms/frame (p50 76.2): job hooks 40.0 (table_stamp 13.6), job title 25.7, submit hooks 8.4.
- keep_whole fallback demotions 707 (5.97 s); merged REG scopes 548; tiles demoted needing readback 8,726 vs clean
  6,037; **261 of the 707 fallbacks were views demoted before** (`fallback_repeat_views`): a per-view quarantine
  would remove up to 37 %.

## w232 (2026-12-21): `VICTORY_PCF_SHARED_TAIL` + `VICTORY_MIXED_QUARANTINE`

- 120 s clean, no Xid. **13.5 fps, frame 76.8 ms, GPU 59.5 ms/frame, busy 75 %**; host load 13-19.
- **Stalls on the path 8.3 %** (w231 12.0 %, w229 17.1 %); critical path 73.8 ms/frame (p50 67.7): job hooks 34.2
  (table_stamp 11.2, execute_indirect 8.4), job title 21.2, GPU-wait 9.0, submit hooks 5.6.
- keep_whole fallbacks 607 / 3.38 s (w231 707 / 5.97 s), repeats 149 (261). Quarantine: 607 views, 28,685 pages
  added, 3,792 promotions withheld, relapses 66 active / 35 expired.
- Placement census host reads 609 -> 687 MB/frame (view-length upper bounds): `cooling` 128 -> 292 (the quarantine's
  held pages), `not_promoted` 199 -> 74. GPU time per frame unchanged against w227 (59.5).
- Checkerboard_NoHair 3.07 ms/frame (offline SASS 21,072 -> 20,344 with the shared PCF tail); HairOnly 1.36.
