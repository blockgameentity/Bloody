# `keep_whole` on the job threads (2026-12-20)

CPU-proved only (unit tests, a release micro-bench). No game load, no GPU run.
Source run: w217 (`target/loop/w217-critpath-r3/counters-1-1.json`, 120 s, `VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1`).
Read first: `vram-tile-reg-2026-12-20.md`, `job-thread-hook-cuts-r6-2026-12-20.md`, `fault-path-2026-12-20.md`.

## 1. What `keep_whole` does, and where w217's 43.8 s went

`keep_whole(start, len)` runs for every vertex/index bind, indirect-argument buffer, buffer copy and view the stamper resolves
(`list/views.rs`, `list.rs`, `resource::import_span_impl`). A descriptor has one base address, so a view half in VRAM tiles and half
in host memory loses everything past the seam. Per call:

1. `vram_shadow::check_view` (does the view straddle a shadow?), then `whole_views()` / `LIVE` guards.
2. `whole_now`: `!mixed(PUBLISHED)` or the imports give the room. **`mixed` = the view overlaps a tile (ready *or pending*) and
   no ready span covers it.** A view with no tile in it is whole on the host and returns here: **7.13 M of the calls.**
3. Only a mixed view goes on: `ensure_span` (promote the host gaps: scan, make, upload, finish; or wait on a pending tile),
   then `seam::cover_view`, `hostbind::cover_view`, last `demote_overlapping_held`.

So the 1,731 `batches` (39.9 s, 23 ms each, 246 over 20 ms, max 272 ms) are *only* mixed views, and the job threads made just
1,043 of the run's 48,414 tiles (`async.pipe.tiles` 47,371 are the worker's). Most of those batches therefore **made nothing**: they
were `Precheck::Wait` (sleep on a tile another thread is making) or skips. Where the 23 ms went, from the w217 phase counters:

| finding | evidence |
|---|---|
| The worker keeps its tiles **pending while it sleeps** | `data_ranges_paced` (the `VICTORY_SEEK_PACE_US` throttle, 2000 us per 64 KiB tile) ran *inside* `upload_and_init_batch_with`, after the tiles were created, protected and published pending and before their copy was submitted. `upload_seek_us` 98.1 s over 48,414 tiles = **2.03 ms per tile**; a batch of ~4.1 tiles sleeps ~8 ms with its tiles unusable. |
| A job thread meets a pending tile as a *mixed* view | `owns_any` counts `pending_spans`, `device_room` does not, so `mixed` is true until `finish_batch` binds. `ensure_span` -> `fast_precheck` -> `Wait` -> `ready.wait()`. The wait is the rest of the worker's sleep + staging + fence + finish (+ the queue behind up to 3 other batches, depth 4). |
| The same sleep on the job thread's own batches | the pace applies on any thread that uploads: 1,043 tiles x 2 ms = 2.1 s. |
| The job thread's own upload is blocking | `init_tiles_batch` on the shared transfer queue (behind texture staging, w107: ~25 ms for a 512 KB copy) with a fence wait and an inline `finish_batch`. |
| Not lock waiting | `keep_whole.wait_us` 0.25 s, `held_us` 0.36 s over 21k scopes. |
| The 7.1 M quick exits | `op_us - batch_us` = 3.9 s over 7.13 M ops, ~0.55 us each: `reglock::scope` took two `Instant::now`, a TLS cell and four shared atomics (three of them written by every job thread on one line) before `whole_now` even ran. |

What is *not* async-able, and why `VICTORY_KEEP_WHOLE_ASYNC` is not "record on the host and promote later": a view that is not mixed
already is recorded with its current placement (the host) at once; `keep_whole` never touches it. A *mixed* view cannot be placed on the
host without demoting its tiles (`import_host_memory` -> `pin_host_import` -> `demote_overlapping`; a GPU-written tile's host copy is
stale and a PROT_READ page cannot be pinned for the GPU), and a demotion of a GPU-written tile reads it back after the GPU's backlog.
So a mixed view must be whole in VRAM *or* demoted, and the job thread needs the answer before it records. What can leave the job thread
is the *cost* of reaching it.

## 2. Changes (every one: switch, `=0` = old; runtime, none keyed, no warm)

| switch | default | what |
|---|---|---|
| `VICTORY_SEEK_PACE_AFTER` | on | the promote worker pays its seek pace (still 2 ms per tile, so the same promotion rate) **after** it submitted the batch to the pipe, not between creating the tiles and submitting their copy. Pending window per batch: ~8 ms -> make + staging + fence + finish. |
| `VICTORY_KEEP_WHOLE_NOPACE` | on | only the promote worker sleeps; a job thread (or any other thread) that uploads does not. |
| `VICTORY_KEEP_WHOLE_ASYNC` | on | `ensure_span` on a `keep_whole` thread runs its batches through the tile pipe (`vram_tiles_pipe`: the dedicated tile-copy queue and the `vram-finish` thread, as the worker's) and, after its last batch, waits **once** for the `Ready` of every tile it made (`kw::AsyncScope::finish`), then passes through `REG`. Needs `VICTORY_TILE_PIPE` (default on). |
| `VICTORY_KEEP_WHOLE_FAST` | on | the common exit takes no `reglock::scope`; per-call counters are kept in the thread and added every 4,096 calls. `=0` = the old entry. |
| `VICTORY_KEEP_WHOLE_MEMO` | on | a 256-way per-thread memo of `(start, len)` found whole at tile-map generation G (only when the answer came from the map alone: `!mixed`). `stamp::generation()` moves with every publish (odd while one runs), so any change of any tile retires every entry. `check_view` runs before it (the shadow map has its own generation). |

### Ordering rules for the async path (tests: `vram_tiles_kw_tests.rs`)
- A tile is bound and ready only by `finish_batch` after its copy's fence (unchanged; the job thread submits through the same
  `submit_tiles_async`, thread-safe: stage pool + copy-queue lock). The protect landed before the upload read it (unchanged: make phase).
- **Wait, then pass through `REG`** (`kw::settle`): `finish_batch` sets `ready` while it holds `REG` and publishes after, before it lets go.
  A job thread that woke on `ready` and read `PUBLISHED` at once could still see the old map, call its view mixed and demote the tiles it
  just waited for. Taking `REG` once after the waits is the barrier. Test: `a_settled_waiter_reads_the_map_the_finisher_published` (20 rounds,
  finisher sets ready, dawdles, publishes, releases).
- A failed upload sets `ready(false)` (roll-back); the wait ends and `whole_now` then fails, so the old fallbacks (seam, host-bind, demote) run.
- The job thread holds no `REG`/`MAKE` while it submits or waits (`drop(making)` precedes the upload). The finisher needs `REG`, the sparse
  queue and the pool only, never anything a recording thread holds (the worker's path is the same code; fault servers already wait on `Ready`).
- GPU-written ranges (`VRAM_TILES_GPU_WRITTEN`): a tile made for a `prot_none` view is created, protected `PROT_NONE`, uploaded and bound by the
  same code as the worker's; nothing about demotion order changes (the batch is still `pending` until ready, and a demotion of a pending tile waits for it).
- `keep_whole` returns only after its own tiles are ready or failed, so `on_imports_retired` still follows the bind.
- `begin_async` is `None` on the worker, on the finisher, on a fault server and outside `keep_whole` (a thread that already pipelines is never scoped twice);
  the pipe flag is restored on drop.

### The `other` REG site
`other.wait_us` 18.5 s over 595k scopes was every title/heap-scan thread that took `REG` outside `keep_whole`/census. New sites, each a clockless
`reglock::tag` (no `Instant`, no op counters; a named thread and an outer scope keep their site): `remap` (`on_remapped`, every
`XMemMapPhysicalPages`), `backing_write` (`on_backing_written`), `exclude` (`exclude_host_range`), `demote` (`demote_keys_batch`, `demote_key`,
`demote_written_range`, `demote_mixed_range`, `evict_writable_keys`, `demote_for_texture`), `cause` (`range_excluded`, `cpu_census`, `of_view`),
`snapshot` (`snapshot_batch`). Counters `vram_tiles.reg.<site>.*` (12 sites now; `other` is what is left). The 595k scopes are a count, not a
duration: which of these is the 18.5 s is for the next run. Candidates by call rate: `remap` and `backing_write` (per remap / per backing write).
Not cut here (no per-site evidence yet, and each holds `REG` only for a registry lookup).

## 3. Counters for the next run (`vram_tiles.keep_whole.*`, job threads only)
`calls`, `memo_hit`, `fast` (exit without work), `slow` (mixed, left the fast path), `sync_batches`, `async_batches`, `async_tiles`,
`async_waits` / `async_wait_us` (the one wait per `ensure_span`), `pending_waits` / `pending_wait_us` (sleeping on someone else's tile),
`seek_us` (probe + any pace sleep inside it), `slept_us` (job-thread sleeps that still happened: 0 expected), `make_us`, `budget_us`,
`upload_us`, `finish_us` (inline finish: 0 expected with async), `fallback_{seam,hostbind,demote}` (+ `_us`),
`pace_{owed,paid,skipped}_us` (worker debt paid, job-thread sleep avoided: should be ~2 ms x tiles).
Read against `vram_tiles.reg.keep_whole.{ops,op_us,batches,batch_us}` (now `ops` counts only calls that left the fast path; `calls` is the total).

## 4. Measured (CPU)
Release micro-bench `keep_whole_fast_path_per_call` (12k tiles in runs, 4,096 views; ns per call per thread):

| | 1 thread | 6 threads |
|---|---|---|
| old entry (`reglock::scope`) alone | 49 ns | **286-310 ns** (shared counters) |
| map test alone (`mixed`) | 27-32 | 27-30 |
| new: memo + map + batched counters, 64 distinct views (a frame's rebinds) | **12.6** | **13.0** |
| new, 4,000 distinct views (memo thrashes) | 28.7 | 32.4 |

Old call = scope + map = ~76 ns / ~330 ns; new = 13-33 ns. At w217's 7.13 M calls that is ~0.3-2 s of job-thread time. The memo's live hit
rate is unknown: the tile map generation moves ~500 times a second in w217 (60k+ publishes), so entries live ~2 ms; if `memo_hit` is
under ~20 % of `calls` it is not worth more than the batched counters (set `=0`).

The 39.9 s itself is not CPU-measurable: it depends on how many mixed views meet a pending tile. Expectation: `pace_after` shortens every
pending window by the sleep (~8 ms of ~10), so `pending_wait_us` should fall by a large share; the job thread's own batches no longer
sleep (-2.1 s) nor block on the shared transfer queue.

## 5. Tests
`cargo nextest run -p victory-gpu -p victory-devmem`: 1,812 run, 1,812 passed, 55 skipped (debug).
New: `vram_tiles_kw_tests.rs` (9 + 1 ignored bench) and 2 in `vram_tiles_reglock_tests.rs`.
Bench: `cargo nextest run -p victory-gpu --cargo-profile release --run-ignored only keep_whole_fast_path --no-capture`.
`promote_batch` / `ensure_span` themselves need a device: the pipelined job-thread path is argued above, not exercised.

## 6. A/B for the GPU owner (runtime, no warm)
`--ab-live 'plain,VICTORY_KEEP_WHOLE_ASYNC=0;VICTORY_KEEP_WHOLE_NOPACE=0;VICTORY_SEEK_PACE_AFTER=0;VICTORY_KEEP_WHOLE_FAST=0;VICTORY_KEEP_WHOLE_MEMO=0'`
(all five off = w217's behaviour). Picture and tile counts must not move: `vram_tiles.{promoted,demoted,live_tiles}`, `gap_promoted`, `mixed_views`,
`lit-world`. A regression to watch for: `async_wait_us` high with `pipe.full_wait_us` > 0 (job threads queue behind the worker's depth-4 pipe;
lower `VICTORY_KEEP_WHOLE_ASYNC` for them or raise `VICTORY_TILE_PIPE_DEPTH`).
