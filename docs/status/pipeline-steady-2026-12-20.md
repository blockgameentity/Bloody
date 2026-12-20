# Pipelines the title keeps creating in the steady window (w208), 2026-12-20

CPU-proved only (log reading + unit tests); no game load was run for this change.

Source: `target/loop/w208-critpath-waitpatch` (`report.txt`, `run-1-1.log`, `counters-1-1.json`),
`VICTORY_PIPELINE_STORE=binary VICTORY_RAYTRACING=off`, GPL on, async pipelines on, warm caches, 0 translations.
Its banner also shows **`VICTORY_STORE_PREFETCH_MAX_PSS_MIB=1536`** (see 3 below).

## What the log says

Steady window = log time >= 17:31:05 (158 `pipeline-wait|made` lines of the run's 860).

| | n | wait p50 / p90 / max (ms) | queue p50 / p90 | work p50 / p90 |
|---|---|---|---|---|
| pure link (work <= 2 ms) | 33 | 13 / 58 / 176 | 13 / 57 | 0 / 0 |
| made parts from the store (work > 2 ms) | 125 | 111 / 341 / 657 | 35 / 252 | 49 / 104 |

* **It is bursts, not a constant stream.** 118 of the 158 are in 17:31:05-09 (scene change: ~45 `PS_STUDIOSHOT_PBR_*`,
  vehicle livery, ped, `PS_DeferredTextured` permutations); then 1-3 a second. The 125 imports are 7.9 s of
  worker time landing in ~4 s on 3-4 workers per lane: that is the 300-600 ms queue of the burst.
* **Relinks, store writes and background work are not the cause.** `pipelines.made.optimized` 0 (with
  `VICTORY_PIPELINE_STORE=binary`, `relink_default` is off), `pipeline_binary.published` 0, `compiled` 0,
  `pipeline_cache.saves` 0, no `a ... part was compiled` line, no `driver storm`. `Lane::Background` (1 idle-priority
  worker, E-cores) had nothing to do, and `driver_gate` admits every store hit.
* **The first link is already a fast link** (no `LINK_TIME_OPTIMIZATION`: `library::optimized()` is `VICTORY_GPL_LTO=1`
  only) and takes under a millisecond when the parts exist (the 33 jobs above: work 0 ms). What costs tens of ms is
  *making the parts*, per part: a store read (a zstd file with a per-thread dictionary, ~2 MB decoded on average, XXH3 check, an
  `open`+`set_modified` write to refresh the mtime), `vkGetPipelineKeyKHR` (the driver hashes the SPIR-V), and
  `vkCreatePipelineBinariesKHR` + the part create. Counters: `pipeline_binary.hits` 2140, `import_us` 38.9 s (18 ms
  each), 4.45 GB read. The report's "881 fast links (slowest 80538 us)" is `MADE_US`, which includes the part imports
  of the build, not the link alone.
* **A pipeline's two parts were imported one after the other on one worker** (`gather` made pre-rasterization, then
  fragment). Work p50 49 ms is about two imports.
* **Idle workers of other lanes noticed the backlog only at their next 200 ms poll** (`lane_borrow::POLL`; the loop
  borrowed only on a timeout) and only past 6 cheap jobs queued. The queue p90 of 252 ms is one poll plus the drain.
  458 borrows over the run, so it works, late.
* **A pure link waited behind imports.** It went to the *front* of the 4-worker fast lane, but a worker finishes the
  import it has (50-100 ms) first; 176 ms worst. A job that was queued before its parts became ready (the usual case:
  the pre-raster part of the same vertex shader was in flight on another worker) stays in the scored queue.
* **The size hop is counted as queue.** A non-mesh pipeline goes to `FastGraphics`, sizes its SPIR-V
  (`combined_spirv_len`: the cached SPIR-V of every stage) and re-queues on `Lighting`/`Graphics`; `waits::worked` only
  covered the final build, so the sizing was in the `queue` column. Now it is `work`.
* **`pipe_wait` on the critical path (3.07 ms/frame submit + 0.73 job)** is `Slot::wait_for_mode` waiting up to
  `VICTORY_SUBMIT_PIPELINE_WAIT_MS` (20 ms) for a pipeline a worker is on (queued ones are skipped after 500 us). It
  shrinks when imports finish sooner; the limit itself is unchanged.

## 3. The boot prefetch never ran in this load

`store prefetch: finished planned=1361 done=6 ... stopped_low_memory=true ms=447`, 6 entries in 120 ms: the run
passed `VICTORY_STORE_PREFETCH_MAX_PSS_MIB=1536`, which the title's PSS was over at once (the default is 9216).
So all 2140 imports happened on bind. The log said only "stopped_low_memory" for either cause. Read the banner of a
diagnostic load before blaming the lanes: with the default the waited book is imported ahead of time and a bind only
links.

## Change (all runtime, none keyed: no translator hash change, no warm)

| switch | default | what |
|---|---|---|
| `VICTORY_PARALLEL_PARTS` (`par_parts.rs`) | on, `=0` old | the pre-rasterization and fragment parts of a build are made at the same time (a scoped thread, `pipeline-part`) when the build is a store hit (`known_hot`, the warm book): cold compiles stay serial (two compiler IR graphs at once is the RAM risk the lanes are sized for). A transient `VK_ERROR_UNKNOWN` the second part noted is forwarded to the build (`driver_retry::forward`). |
| `VICTORY_LINK_LANE` (`Lane::Link`, `pipeline-link`, 2 workers, `VICTORY_LANE_WORKERS=link=N`) | on, `=0` old (front of the fast lane) | a bind whose parts all exist (`parts_ready`) links on its own lane, never behind an import. Not a borrower, not a donor. |
| `VICTORY_LANE_BORROW_POLL_MS` | 50 (was a fixed 200) | idle borrower poll. |
| `VICTORY_LANE_BORROW_NUDGE` | on, `=0` old | a push of a cheap job that leaves >= `VICTORY_LANE_BORROW_BACKLOG` (6) cheap jobs on a lane wakes the idle workers of the other borrower lanes at once; a woken worker looks for work to borrow on any wake, not only a timeout. |
| `VICTORY_STORE_PREFETCH_RAM_WAIT_S` | 20 (`0` = stop at once) | a prefetch importer that sees `MemAvailable` under `VICTORY_STORE_PREFETCH_MIN_MIB` waits for it (500 ms steps) before giving up for good; a spent PSS cap is final. |
| (log) `store prefetch: stopped, ...` | | names the reason (`LowRam { avail_mib }` / `Pss { pss_mib }`) and the entry index. |
| (diagnostic) `waits::worked` | | the SPIR-V sizing before a lane hop counts as work, not queue. The `pipeline-wait` line format is unchanged. |

Foreground workers: 20 -> 22 (the link lane's 2, idle most of the time); `COMPILE_WORKER_CAP` 22.

Tests (`cargo nextest run -p victory-gpu`: 1608 passed, 43 skipped; `pipeline::` 283 passed):
`par_parts::tests::*` (both halves meet at a barrier = truly concurrent; second half on another thread, first here;
a transient refusal crosses the thread; a panic propagates; permission is scoped to the guard and needs a store hit),
`async_make::tests::a_link_runs_while_every_fast_worker_is_busy`,
`a_backed_up_lane_gets_its_cheap_jobs_taken_by_other_lanes`, `lane_borrow::tests::a_backlog_wakes_the_idle_borrowers_...`,
`the_poll_is_short_by_default`, `store_prefetch::tests::the_stop_names_its_reason_and_only_low_ram_is_waited_out`.

## Not done

* A queued job whose parts become ready *after* it was queued is not promoted to the link lane (it links when its
  worker gets to it). Needs a part-completion hook that finds the waiting slots.
* `combined_spirv_len` decompresses every stage's SPIR-V from the cache each time just to pick a lane; a per-hash length
  memo would take it off the hop (its cost is unmeasured: it was hidden in `queue`).
* The store read itself (`read_uncached` + dictionary zstd + `set_modified`) is unchanged; only its parallelism and
  placement moved.

## What the next diagnostic load should read

Same flags as w208, but **without** `VICTORY_STORE_PREFETCH_MAX_PSS_MIB=1536` (or A/B it: it is the biggest lever).
Pair each side with `VICTORY_PARALLEL_PARTS=0 VICTORY_LINK_LANE=0 VICTORY_LANE_BORROW_NUDGE=0 VICTORY_LANE_BORROW_POLL_MS=200`.

1. `pipeline-wait|made|` lines in the steady window (>= 5 s after the first lit frame): split by `work <= 2` (links) and
   the rest. Expect links `queue` p90 < 5 ms (was 57), imports `queue` p50/p90 well under 35/252, `work` p50 from
   ~49 toward ~25 (two imports at once; more if the driver or the disk serialise them: then the gain is the nudge only).
2. `counters-*.json`: `lane_borrow.borrowed` (higher, earlier), `pipeline_binary.import_us` per hit (does it grow
   with two imports in flight? a driver lock would show as 18 -> 30+ ms), `pipeline_binary.hits`.
3. `perf crit`: `submit hook pipe_wait` (was 3.07 ms/frame) and the job threads' `pipe_wait` (0.73).
   `frame pipe_wait` row (was 4.66 ms/frame) and `t.pipe_wait.all.p99_us` (184 ms).
4. `store prefetch: stopped, ...` line, or `finished planned=N done=N`: with the default PSS cap the prefetch should run
   (entries `done` close to `planned`), and fewer `pipeline-wait` lines remain.
5. Picture and `slot_wait` unchanged; RSS/PSS not higher beyond the part libraries the prefetch keeps (~+1.2 GiB for ~2000).
