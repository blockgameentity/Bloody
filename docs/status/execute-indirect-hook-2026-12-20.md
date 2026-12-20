# ExecuteIndirect hook on the job threads (2026-12-20)

Branch `t3/execute-indirect-hook`. CPU-proved only (unit tests + micro-benches, release, no game load). Runtime switches, no warm needed.

## Problem (w218 critpath, `target/loop/w218-critpath-kw/`)

`list_record.execute_indirect` = 9.9 ms/frame (w214: 6.9), second hook on the critical path after `table_stamp` (14.0).
11 stalls of 0.9 s total (max 120 ms) in the hook, 4 stalls of 0.7 s (max 460 ms) in `__futex_wait`. ~3,900 indirect calls/frame over 5 job threads.
`keep_whole`: 9.26M calls, 8.67M fast exit, 583k memo hits, 1,195 slow; `fallback_demote` 777 calls = 5.94 s (7.6 ms each).

## Findings

1. **The global taint book mutex** (`taint::book()`) was taken up to 3x per call by `skip_indirect` and again by `skip_draw`, from 5 threads, with no wait timer. It is the likely owner of the unnamed futex waits. In the bench (400 extras on the book, the three questions `skip_indirect` asks) one thread costs 132 ns/call, five threads 1,411 ns/call/thread (contention x10).
2. **REG holders:** the matrix of who waits on whom was not known. `keep_whole` itself waits only 0.58 s on REG; the long holders are the promoter (6.8 s held, max 57 ms), finish (max 206 ms), fault (max 120 ms); remap waits 2.2 s.
3. **Shared atomics** in `indirect_stats` (several RMW per call on cache lines shared by 5 threads) and the repeated `written::note_range` / `args::note` calls for the same range every frame.
4. **`fallback_demote`** (a mixed view that must be whole in VRAM or demoted before the job thread records) waits for the GPU (`wait_for_tiles`) and a readback. Handing it to a worker is **not safe**: the record that follows reads that view. Only instrumented, not cut.
5. **`device_span_for` / `same_buffer_import`**: walks up to 256 adjacent imports under `IMPORTS.read()` per call. Tile-map generation churns ~500/s, so a per-thread memo would live ~2 ms; not cut. Now visible through `t.ei.spans` and `lock.mirrors.*`.

## Instrumentation (new)

| What | Where |
|---|---|
| `t.ei.hook.{calls,sum_us,max_us,over_1ms,over_10ms,over_100ms}` exact per call | `list/ei_phase.rs` |
| `t.ei.<sig,notes,stats,compute_hooks,skip,keep_whole,spans,flush,record,after>.{count,sum_us,max_us,over_1ms}`, sampled 1 in 16 per thread and scaled (`VICTORY_EI_PHASES=all` every call, `=0` off) | same |
| `lock.taint_book.{waits,wait_us,max_us}` + critpath span `lock.taint_book` | `taint.rs` `BOOK_STAT` |
| `lock.mirrors.*` | `resource.rs` `MIRRORS_STAT` |
| `vram_tiles.reg.<waiter>.on_<holder>_us` (REG holder matrix) and critpath spans `lock.reg.<site>` | `phys/vram_tiles_reglock.rs` |
| `vram_tiles.keep_whole.{fallback_cause_us,fallback_demote_tiles,demote_ready_us,demote_gate_us,demote_gpu_us,demote_readback_us}` (job threads only) | `vram_tiles_kw.rs`, `_whole.rs`, `_demote.rs` |
| `taint.quick_answered` | `taint.rs` |

## Cuts

| Switch (`=0` = old) | Cut | Bench (release, CPU model) |
|---|---|---|
| `VICTORY_TAINT_QUICK` | lock-free "nothing here" summary of the taint book (3 page-bit levels, huge/wild/draws flags, frame-stamped); `skip_indirect`/`skip_draw` answer "no" without the mutex when nothing overlaps. Sound by construction (a summary can only over-report), property-tested over 4000 random ops | 1 thread 132 -> 10 ns/call; 5 threads 1,411 -> 10 ns/call/thread |
| `VICTORY_INDIRECT_STATS_BATCH` | thread-local batches (256 calls) of the `indirect_stats` counters | 1 thread 32.4 -> 31.5 ns; 5 threads 76.4 -> 41.4 ns |
| `VICTORY_EI_NOTES` | one per-thread memo for "both written-range notes already ran for this range (both active, not owned)"; repeat = one probe + one `owns` | 1 thread 43.1 -> 30.3 ns; 5 threads 53.4 -> 32.8 ns (empty tile map, so `owns` cheap: real saving larger) |

Tests: `taint/quick_tests.rs` (5), `list/ei_phase_tests.rs` (4), `list/ei_notes_tests.rs` (3), `indirect_stats` (2 new), reglock matrix (1). Full `cargo nextest run -p victory-gpu`: 1691 passed, 56 skipped. Benches are `#[ignore]` (`quick_bench`, `indirect_stats_bench`, `ei_notes_bench`, run with `--run-ignored all --release`).

## Not done

- `fallback_demote` (5.9 s / 777 calls): needs a design where the record of the mixed view is held (or the draw reads from host) instead of waiting; not safe to hand to a worker as is. The new demote timers say which of ready / gate lock / GPU wait / readback dominates.
- `device_span_for` chain walk: judged by `t.ei.spans` in the next run.

## Next run: what to read

1. `t.ei.hook.*` against the w218 9.9 ms/frame; `t.ei.<phase>.sum_us` for the biggest phase.
2. `lock.taint_book.wait_us`, `taint.quick_answered` / calls (expect ~all).
3. `vram_tiles.reg.*.on_*_us` for who the stalls wait on; `lock.reg.*` spans in `perf crit`.
4. `vram_tiles.keep_whole.demote_*` split of the 7.6 ms.

A/B (all runtime switches, no warm):
`--ab-live 'plain,VICTORY_TAINT_QUICK=0;VICTORY_EI_NOTES=0;VICTORY_INDIRECT_STATS_BATCH=0'` — the second side is the old hook with the new timers still on.
