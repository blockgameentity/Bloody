# Cold-cache flag and an E-core warmer, 2026-12-20 (CPU-proved only)

Loads w194, w195 and w196 ran on a half-warm SPIR-V cache (translator build `fcdbb4bff6fb5354`, folder held
2231 of ~3070 entries). The in-process book warmer (`Lane::Warm`, `pipeline-warm-0`) translated the rest during
play, 83-93 % of a core, and nothing in the report said so.

## What the report says now

`victory-soak` (`crates/victory-harness/src/cache_state.rs`, streamed from the run's log + `perf.threads`) adds a
`cache` line after the two `score` lines and a top-level `cache` object in `report.json`:

- `shader translation time` lines: count and summed `translate_ms`, for the run and inside the steady window
  (the last `perf.steady_s` seconds of the log);
- `cached=false` compute compiles;
- the book warmer's last `warm book started|progress|finished done= total= translated= cached= refused= ms=` line
  (new, `warm_book.rs` + `warm_tally.rs`: every 50 records and at the end; translated/cached is
  `precompile_container`'s `Ok(hit)` per container; `warm_tally::split()` for in-process readers);
- `pipeline-warm-*` CPU (ms/frame, % of a core) from the existing `perf` thread table.

**Cold** = translations inside the steady window, or the warmer unfinished with `translated > 0`. Then the line reads
`cache  NOT WARM: ... (perf numbers include translation; warm with scripts/warmd using the load's
VICTORY_CACHE_DIR/VICTORY_PIPELINE_STORE/VICTORY_RAYTRACING first)`, the first score line says `steady (cold cache)`,
and `RunHealth.cold_cache` makes the run invalid for comparisons: `--vs` / `--ab-live` baseline checks, and
`history.tsv` (new last column `cache` = `warm`/`cold`/`-`; the trend shows `COLD`, such a row is never `best` and never
the baseline of a later `REGRESSED`). Old history files without the column read as `-`. `--rereport DIR` fills the
object from the run's log when the old `report.json` has none.

### w196-relief (`victory-soak --rereport target/loop/w196-relief`)

```
score         10.3 fps steady (cold cache), 300 fps is x29 to go | CPU-bound (GPU busy 57%): table_stamp 70.0 ms/frame (stamp-defer-2 17.0)
cache         NOT WARM: 23 translations (74.2 s) in the run, 13 (39.7 s) in the steady window; 621 compute binds compiled on a cache miss (cached=false); warm book: no log lines (older build, or it never ran), pipeline-warm-* 91.0 ms/frame (92% of a core) (perf numbers include translation; ...)
```

The w196 log predates the warmer lines, so only the translation, `cached=false` and CPU facts are there; a fresh run adds
`warm book N/M records STILL RUNNING (T translated, C cached, R refused)`.

## Warmer pinning (`VICTORY_WARM_CPUS=e|inherit`, default `e`)

`Lane::Warm` was *not* held on the E-cores: its worker called `topology::pin_compile_worker()`, whose default
(`VICTORY_COMPILE_CORES=auto`, `compile_boost`) starts on the E-cores but spreads every registered worker over all
28 CPUs, P-core SMT siblings included, as soon as the title uses under half of the P threads for 1 s (a world load
does). `SCHED_IDLE` there still takes shared execution units and cache from the guest threads. Now `Lane::Warm` and
`Lane::Background` call `topology::pin_idle_worker()`: E-cores only (`pin_background_worker`, topology detected from
sysfs / CPU sets, never registered with `compile_boost`), `SCHED_IDLE` as before. No E-cores, `VICTORY_PIN_CORES=0` or
`VICTORY_WARM_CPUS=inherit`: the old `pin_compile_worker` policy, affinity unchanged. Unit test:
`topology::tests::warm_cpus_pick_the_e_cores_and_leave_other_machines_alone`.

Not measured on a live load (CPU-only work). To check: `pipeline-warm-0` in `perf` threads should stay on CPUs 16-27
(`taskset -pc <tid>`), and the guest threads' ms/frame should not change when the warm runs.
