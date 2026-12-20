# Job-thread hook cuts, round 6 (2026-12-20)

CPU-proved only (unit tests + release micro-benches). No game load, no GPU run. Base `94e5e120`, branch `t3/c7c36042`.
Source run: `target/loop/w214-critpath-hleall/` (`perf crit` lines, `victory-soak --critpath ... --frames 800`).
Earlier rounds (not repeated): `job-thread-hooks-2026-12-20.md`, `job-thread-hook-cuts-2026-12-20.md`, `-r3-`..`-r5-`.

## Finding: the stall generator is the placement census, not the hooks' own work

w214 hook spans on the critical path (ms/frame): `table_stamp` 11.7 (another agent's), `list_record.execute_indirect` 6.9,
`list_record.dispatch` 4.5, `list_record.other` 3.5, `list_record.set_pipeline` 3.1. The stalls inside them are
`__futex_wait` of 4 x 398 ms + 2 x 253 ms (dispatch) and 3 x 242 ms (execute_indirect). Folded profiles (scan-derived stacks,
~50 % of guest-23 samples are title waits) could not name the lock. The frame numbers could.

**Every `list_record.dispatch` stall >= 40 ms is on a frame with `frame % 16 == 0`** (15632: 41 ms, 15664: 64, 15728: 133,
15792: 82, 15872: 58). `placement.rs` runs its census one frame in 16 (`VICTORY_PLACEMENT_EVERY`, default 16). On a census
frame, per dispatch (and per 1-in-8 draw, weight 8):

1. a **second full root-table walk** (`taint::written_and_read` -> `roots_of`), the same walk the taint hook just did;
2. **classification of every distinct range in the hook** (`placement::classify` -> `vram_tiles::uncovered_reason_at` ->
   `evict.rs::first_uncovered_reason`), which takes the global tile registry `REG.lock()`.

**Holder:** the tile promoter holds `REG` while it promotes: `vram_tiles.async.phase.reg_held_us` 21.5 s over the run,
`reg_held_max_us` 63,692 (63 ms), `reg_wait_us` 9.7 s. Five job threads (guest-19, 23..27) each classify the same ranges
(per-thread memo), so each can queue behind a held `REG` for up to a promoter hold. That is the dispatch stall.

Census frames (frame % 16 == 0, n=31 in the 800-frame window from 15456): mean 132.4 ms, median 90.0, p90 213.5; other
frames (n=464): mean 91.0, median 74.1, p90 146.6. The world stage is the bulk of both. Census frames cost about +40..48 ms
on the path every 16th frame, i.e. ~3 ms/frame on average, plus the single long stalls.

**Not explained here:** the 3 `execute_indirect` stalls (frames 15678, 15844, 15908) are not census frames. Suspect (unproven):
`keep_whole` -> `batch::ensure_span` -> `REG` (`vram_tiles.mixed_views` 766, `gap_promoted` 492 per run; its fast path is
lock-free). Left as the next candidate; needs `VICTORY_CRIT_PATH=1` with the segment's callee, or a `reg_wait` timer split per
caller.

Ruled out as the stall lock: slice-ring wait (`slice_waits` 0 in gpu-stats), `lock.hazard` / `heap_roots` (small; owned by
the stamp paths), devmem census (off by default), `bvh_audit` (inactive), `written::note` / `args::note` (per-thread memo, cheap).
`set_pipeline` and `other` were not cut this round (no stall of their own; their cost is spread, see r5 BIND_FACTS / ENTRY_CACHE).

## Cuts

### 1. `VICTORY_PLACEMENT_DEFER` (default on, `=0` = classify in the hook)
`placement_defer.rs`. The hook only notes `(addr, len) -> read/write weight` into a per-thread table (distinct ranges per
frame, `MAX_RANGES` 65,536, last `MAX_DONE` 4 finished frames kept). A `placement-census` worker (started on first note, 100 ms
loop) merges finished frames across threads, classifies each distinct range **once** (not once per thread), and adds
`bytes * weight` exactly as the inline census did, then `placement::flush`. The census totals are the same as the inline
ones (test: `deferred_totals_are_the_totals_of_the_inline_census_from_any_number_of_threads`). The hook never touches `REG`.
Counters: `placement.defer.{noted,frames,dropped}` (`dropped` = frames a thread outran the worker by).
Caveats: classification happens up to ~0.1 s after the frame, i.e. against the registry state of then, not of the dispatch;
the hot-first `note_host_view` sighting is delayed by the same amount. The census is a statistic over 1/16 of the frames, so
neither matters for the totals' shape.

### 2. `VICTORY_CENSUS_HANDOFF` (default on, `=0` = census walks again)
`taint/census.rs`, `walk::peek_handoff`. The census takes the hook's own table walk (the thread-local hand-off the taint hook
already leaves for the dispatch hint) instead of walking the root tables a second time. For this, `list.rs`
`record_call::dispatch` now runs `placement::on_dispatch` **after** `taint::on_dispatch` (the execute-indirect path already
had that order). No handoff available (taint off, other list) = falls back to a fresh walk.

## Measured per call (release, 5 threads, CPU model)

| bench | before | after |
|---|---|---|
| `bench_census_hook` (classifier behind a lock held ~50 % of the time by a "promoter"; live duty ~18 %): per dispatch | 12,822 / 12,537 ns (earlier short run 35,887) | 78 / 77 ns (153) |
| same, worst single dispatch | 19.9 ms (20.05) | 0.04-0.05 ms (0.01) |
| `bench_census_walk` (tables 20/40/120/12 slots): census walk per census dispatch | 6,362 / 6,345 / 6,025 ns | 242 / 234 / 248 ns |

The hook bench is a model of `REG` contention, not a measurement of the live registry. Live gain is **not measured**.
Expected: dispatch stalls of 41-133 ms on frames % 16 == 0 gone, ~3 ms/frame of census-frame path cost gone.

## Tests
`cargo nextest run -p victory-gpu`: 1628 run, 1628 passed, 50 skipped (debug). New: `placement_defer_tests.rs` (3 + ignored bench),
`walk_tests.rs::the_census_takes_the_walk_of_the_hook_and_leaves_it_for_the_hint` (+ ignored bench).

## What to read in the next run
- `perf crit` stalls for `list_record.dispatch`: expect none >= 40 ms on frames % 16 == 0; hook ms/frame of `dispatch` down.
- `placement rt` lines and `placement.frames` unchanged in shape; `placement.defer.dropped` ~0 (if not, the worker at 100 ms is too slow or `MAX_DONE` too small).
- Census-frame vs other-frame mean frame time (here 132 vs 91 ms): the gap should close.
- A/B (runtime switches, no warm), for the GPU owner:
  `--ab-live 'plain,VICTORY_PLACEMENT_DEFER=0;VICTORY_CENSUS_HANDOFF=0'`.
- Remaining stall unknown: the 242 ms `execute_indirect` futex waits on non-census frames (see above).
