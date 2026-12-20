# Waits inside the table-stamp path (2026-12-20, CPU-proved only)

Input: `target/loop/w213-critpath-mmaplock` (9.9 fps, frame 105.8 ms, GPU 69.2 ms, busy 70 %). Its `perf crit stalls`
names `job hooks table_stamp` in `__futex_wait` (8x, 0.88 s, max 163 ms) and in `hrtimer_nanosleep` (7x, 0.50 s, max 91 ms),
`job hooks list_record.dispatch` in `__futex_wait` (4x, 0.47 s) and `submit hooks execute` blocked in `__futex_wait`.

## Every wait reachable from the stamp path, and whether it fired in w213

| wait | where | bound | w213 evidence | verdict |
|---|---|---|---|---|
| **pending detile batch** (condvar, no timeout) | `gpu_detile::pending::wait_pending`, called by `placed_texture_cached` (hit path and secondary-view path) on the job threads | none (old) | `dur.pending_wait` n=5148, 2.82 s, **max 164,382 us**, 455 waits over 1 ms | **the only wait whose max matches the 163 ms `__futex_wait` stall; fixed below** |
| tex-prep claims | `target::prep::{settle,claim}` -> `Claims::wait_free` (condvar) | 2000 ms | 82 waits, 181 ms total, 1 expired | not on the job threads' path when `tex_lazy` is on (they never call `sampled_view`); left as is, now has a span |
| import join | `import_dedup::Slot::wait` | 100 ms | `t.import` max <= 41 ms on job threads | bounded; span added |
| staging ring wait | `victory-vulkan` `staging` | 20 ms, only threads with `MAY_WAIT` | job threads have none | not reachable |
| instrumented locks (`LockStat`) | `targets`, `hazard`, `heap_roots`, `dirty`, `heap_owners` | n/a | max 78 ms (`targets`), none 100+ ms | do not explain a 160 ms stall |
| `tex_lazy::STATE` | `owe` | n/a | held only for `slot_readable`/`record_at`/queue edits | short; the worker releases it in `WAKE.wait` |
| `table_fill::lock_set` | spin + `yield_now` | n/a | no nanosleep | not a sleep |
| fault waits (`devmem` park, `fault.vram_tile.*`) | title threads | n/a | `job faults on the path` 0.14 ms/frame | not on these stalls |
| `thread::sleep` in the stamp call tree | searched `list/`, `target/`, `pipeline/textures*`, `import*` | n/a | none found outside workers (`heap_roots` worker, `stamp_defer_pool`, `vram_tiles_pace`) and tests | **no sleep in our stamp code names the `hrtimer_nanosleep` stalls** |

## What the trace does and does not prove

- Proven: 5,148 job-thread-reachable waits on another thread's pending batch, max 164 ms, 2.8 s total; the owner answers an ask only
  after the texture it is making, so a waiter inherits a whole texture make (and the 16-texture batch if the ask is missed).
- Not proven: that this wait is the holder of the shared stall at t=73944 (4 job threads in `table_stamp`, ~108 ms, all released within
  140 us). No tex-make thread recorded anything then; spans are written at their end, and no recorded lock or fault covers it.
- Not found: the `hrtimer_nanosleep` source (guest-19 alone: 30-124 ms in `table_stamp` with nothing recorded inside). The only code that sleeps
  there is the driver (Vulkan calls such as `vkCreateImageView`/`vkAllocateMemory` made on the stamp path by `bind_placed_texture` or
  imports). Unproven; the stall watch below will name it.

## What changed (all with a `=0` / old switch)

1. **`VICTORY_PENDING_JOB_WAIT_US`** (default 1500, `0` = old unbounded wait). `placed_texture_cached_job` (used by `stamp.rs` only) waits for a
   texture in another thread's un-submitted detile batch at most that long (the owner is asked to flush at once, as before), then answers `None`
   (`placed_cache.pending`). The stamp takes the existing `owed` path: stand-in slot 0, `tex_lazy::owe`, the worker writes the slot only after the
   detile batch is submitted. No view of an unsubmitted upload is ever handed out; texture makers (`bind_placed_texture`, `sampled_view`) still wait
   unbounded. Counters: `pending.job_waits`, `pending.job_fallbacks`, `placed_cache.pending`.
   Tests: `a_job_wait_gives_up_at_its_bound_and_goes_on_when_the_owner_clears`, `a_job_wait_ends_early_when_the_owner_flushes_inside_the_bound`.
2. **`VICTORY_TABLE_STALL_WATCH`** (default on, `=0` off; `VICTORY_TABLE_STALL_MS`, default 20). Every `stamp_table_with` registers with the
   stamp-stall watcher (`Kind::JobTable`); a table stamp stuck over 20 ms logs `a table stamp has run past the table stall limit` with
   `thread_state` (state, wchan, `syscall` incl. user pc/sp). Max 400 lines. The watcher now polls every 25 ms (was 100). Cost ~50 ns per table.
   Test: `a_table_stamp_is_overdue_on_its_own_limit`.
3. **Recorder spans** `wait.pending_batch`, `wait.tex_claim`, `wait.import_join` (`critspan.rs`): written only when a real wait happens, so
   `perf crit stalls` and `--events` name them instead of a bare `__futex_wait`.

`cargo nextest run -p victory-gpu`: 1627 passed, 48 skipped. No translator crate touched (no warm needed).

## What to read after the next load

- `placed_cache.pending` and `pending.job_fallbacks` (expect a few hundred, not thousands; if thousands, raise the bound to 3000-5000 us),
  `dur.pending_wait` max for the tex-make side, `tex_lazy` queue depth and `tex_lazy.made` (the fallback adds owed work).
- `perf crit stalls`: the `table_stamp in __futex_wait` rows should lose the 100+ ms entries. If they remain, the new `wait.*` spans or the
  `a table stamp has run past the table stall limit` lines (wchan + syscall pc) say what the thread sat in.
- A visible regression would be a texture showing the stand-in for longer: check `tex_lazy.*` latency and the picture.
