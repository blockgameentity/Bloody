# Job-thread hook cuts, round 2 (2026-12-20) — CPU-proved only

Branch `t3/job-thread-hook-cuts` (on top of `t3/job-thread-hooks`, already merged). All cuts are runtime switches, no warm.
Benches are release, 5 threads, load ~12 (noisy: +-15 %). Baseline = the same bench with the switch at `=0`.

## Honest size of the target
The w148 "~25 ms non-stamping hook time per thread" overstates what is left:
* `VICTORY_STAGE_TIMERS=cpu` made two `clock_gettime(CLOCK_THREAD_CPUTIME_ID)` syscalls per timer: `thread_cpu_ns` 4 ms and
  most of `readable_end` 4 ms of the table are the diagnostic, not production (~15 % of all samples).
* `taint::extra_compute_uavs` ~4-5 ms was `VICTORY_VIEW_BATCH` (already merged).
* Stacks are scan-derived: "root constants 4-5 ms" was mis-attributed (benched 57/145 ns a call; `snapshot_constants;getenv`
  frames are stale). A getenv audit of every function reached per draw/dispatch/descriptor found everything behind a
  `OnceLock` (uncached reads are per submission or per stream, not per command).
So the real remaining non-stamp hook cost is ~10-13 ms a thread and these cuts are worth ~2-4 ms of it.
Default wall timers (`VICTORY_STAGE_TIMERS` unset) still cost two `Instant::now` per timed stage; the runner should read fps
once with `VICTORY_STAGE_TIMERS=0` as well.

## Ranked, with what was done
| # | cost (per thread/frame, est.) | cut | switch (`=0` old) | bench |
|---|---|---|---|---|
| 1 | `on_dispatch` + `dispatch_writes` walked the compute root tables twice, ~1-1.5 ms | the hook's walk is handed to the dispatch hint (`taint/walk.rs`: thread-local one-shot, same list only) | `VICTORY_WALK_HANDOFF` | hook + hint: 30.8 -> 21.3 us/dispatch |
| 2 | descriptor create, kind-0 views (`views_read` + BTreeMap with 100-byte keys), ~0.5-1 ms | per-thread 512-slot memo `view -> (entry, generation)`, valid while `entry_frees(i)` is unchanged (read under the table lock) (`descriptor/entry_cache.rs`) | `VICTORY_ENTRY_CACHE` | create_srv 249 -> 74 ns, create_uav 263 -> 97 ns |
| 3 | descriptor create, placed views (shape BTreeMap + read lock), ~0.3-0.5 ms | per-thread 256-slot shape memo (shapes are append-only and immutable) (`descriptor/shape_cache.rs`) | `VICTORY_SHAPE_CACHE` | create_placed_srv 403 -> 175, placed_uav 416 -> 138 ns |
| 4 | `readable_end` -> XMem probe: two shared `RwLock` reads per call, 3.6k calls/frame, ~0.4-0.7 ms | per-thread memo of the last 4 arena runs, valid while `GENERATION` (bumped by every `MAPPINGS` write guard, `maps_write()`) is unchanged and no hole exists (`portable_readable.rs`) | `VICTORY_PROBE_MEMO` | probe 182 -> 4 ns/call (5 threads) |
| 5 | heap descriptor writes: every write queued into the `tex-prep` queue under the global lock + notify; 2.2M of 3.25M were `skipped_unnamed` | slots whose record is no table entry are dropped before the queue, the rest go in under one lock a call (`tex_prep.prefiltered` counter) | `VICTORY_TEX_PREP_FILTER` | not benched (heap range not hit by the bench); queue pushes -68 % by the w148 counters |
| 6 | shared RMWs per call | `maps::ASKED[0]` -> `Sharded`; `heap_written`/`heap_nonzero`/`FAST_NEEDS_WORK` read before they store (clear is under the same lock, so exact) | none (same values) | ~50 ns -> ~2 ns each on 5 threads |
| fix | `copy_simple` called `heap_roots::wrote` *before* copying the bytes (table generation bumped, dirty range noted, then new words) | moved after the copy; also what the prep filter needs | none | `a_copied_slot_is_named_by_its_new_words` |

Not done, with the arithmetic: sharding `dispatch_hint::BOUND`/`BY_HASH`/counters, `taint::book()`, `LAST_CONSTANTS`, `count_draw`
atomics: each is ~1000 calls a frame over five threads x ~50-100 ns = < 0.05 ms a thread. Root device-address lookups already have
`import_cache::root_device_address` (per-thread ranges + generations). `readable` timer sampling would change the reported
`t.readable.*` counts (left alone; `VICTORY_STAGE_TIMERS=0` is the switch).

## Tests
`descriptor::hook_cut_tests` (placed view words equal the table's with/without the memo, entry memo follows `forget`, table-entry
filter, copy order), `descriptor::shape_cache`, `taint::walk_tests::a_hint_gets_the_walk_of_its_hook_once_and_only_for_its_list`,
`portable_readable::the_probe_agrees_with_the_proc_maps_for_arenas` (now memo -> hole -> release). `cargo nextest run -p victory-gpu
--release`: 1547 passed; `-p victory-hle xmem`: 40 passed.
Benches: `descriptor::hooks_bench::bench_descriptor_hooks`, `taint::walk_tests::bench_hook_and_hint`,
`xmem::portable_readable::tests::bench_probe_five_threads` (`--run-ignored only`).

## Runner (GPU, not run here; runtime switches only, no warm)
```sh
scripts/gpu ./target/release/victory-soak --window --ab-live 'plain,VICTORY_WALK_HANDOFF=0;VICTORY_ENTRY_CACHE=0;VICTORY_SHAPE_CACHE=0;VICTORY_PROBE_MEMO=0;VICTORY_TEX_PREP_FILTER=0' \
  --ab-skip-warm --max-rss 20480 --profile-threads guest-23,guest-24 --out target/loop/jthc -- ./target/release/victory run <exe> --execute
```
Leave `VICTORY_STAGE_TIMERS` unset on both sides (add a third side with `VICTORY_STAGE_TIMERS=0` for the timer cost). Read `perf cpu`
busy ms/frame of guest-23..27, `tex_prep.{queued,prefiltered,looked,made}` and `readable.probe`. Expected: ~2-4 ms/frame CPU on each
job thread (of ~44 busy); the frame moves only as far as those threads are the critical path.
