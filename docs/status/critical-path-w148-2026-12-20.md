# Critical path of one frame, read from w148-ab (2026-12-20)

CPU-only analysis of `target/loop/w148-ab/{0-plain,2-plain}` (10.8 / 11.1 fps, frame ~92.6 ms, `VICTORY_STAGE_TIMERS=cpu`,
`--profile-threads` 99 Hz, depth 8, `VICTORY_VRAM_SHADOW` on). Numbers are the steady window (last 40 s, 431 frames of
0-plain) unless said otherwise. The queue timeline's CPU clock was joined to the GPU clock with the `behind==0` rows.

**Honest summary:** no CPU-provable change with a large, certain fps effect exists in this data. The title is *not*
throttled by its own frame latency, the GPU is idle 35 ms/frame because the title's next burst of work arrives late
(title-late 23 ms), and the one owned stall class (submission steps that block for 10-538 ms) is worth at most ~5.5 ms/frame
(~+0.65 fps). What was delivered is diagnostics that name that blocker at the next live run, plus a ranked A/B list.
The delivered change has expected fps effect 0.

## 1. The path, ms per frame (0-plain)

| stage | ms/frame | what |
|---|---|---|
| title-main (guest, `title-main`) | ~0 busy | 99 % waiting (78 % at +0x56a0d, the title's own wait on the job system) |
| render thread guest-19 | ~12 % busy | 85 % waiting in the job system |
| job threads guest-23..27 | 40.1 / 39.4 / 39.2 / 39.0 / 34.6 CPU each (sum ~192, ~10 % of it is the `thread_cpu_ns` syscall cost of `STAGE_TIMERS=cpu`) | ~54 % busy, ~45 % waiting in the title's job system (+0x43c421e 20 %, +0x50bb278 9 %, +0x4fb0ac4 8-10 %); busy time is mostly our hooks (`table_stamp` 40.8 summed = 21 %, `execute_indirect`, `on_dispatch`, `readable_cap`, `roots_of`, `stamp_*`) |
| submit thread guest-20 (inline path) | head 7.7 + lane turn 2.5 + **slot wait 10.7** + record/submit 7.7 = 28.6; title is inside `ExecuteCommandLists` 34.2 ms/frame (p90 2.7 ms, max 297 ms) | 62 % of samples waiting (45.6 % in the title's own wait, ~13 % nanosleep in the driver = the ring slot wait), 38 % busy (title ~22 %, ours ~16 %) |
| xqueue-release (held / merged submissions) | slot wait 12.8 ms over 26 submissions | off the title thread |
| GPU | **busy 57.6 (63 %), idle 35.4** | |

Frame structure: ~29 submissions per frame in ~4.4 bursts (1.46 "big" bursts of >= 30 lists). Two long GPU-idle gaps per
frame (15-20 ms each) wait for the title's next burst.

## 2. GPU idle, classified (gaps > 1 ms, 34.8 ms/frame)

| class | ms/frame | share | meaning |
|---|---|---|---|
| title-late (the next call arrives after the GPU drained) | 23.2 | 67 % | title's own CPU cycle: render thread -> job system -> recording |
| ender had `exec` > 10 ms (record / submit stall) | 5.5 | 16 % | 26 events in 40 s, owned by us |
| held > 5 ms in the value-wait backlog | 4.0 | 11 % | `xqueue` holds (title ordering by in-list value waits) |
| called before the GPU drained, other | 2.2 | 6 % | |

## 3. Answers

**(1) What is "slot-wait" on guest-20, and is the title's frame-latency throttle the limiter?**
`Recorder::slot_wait(n)` -> `SlotWait::wait` on the graphics/compute timeline for submission k - depth (depth 8,
`overlap.rs`). It only blocks when 8 submissions are in flight, i.e. while the GPU is *busy*. In 0-plain the S-line wall wait
sums to 23.5 ms/frame over 33 submissions (28.7 in 2-plain): 10.7 ms inline on the title thread (6.6 submissions),
12.8 ms on `xqueue-release` (26.4). `perf frame` "slot-wait 0.4" is the same stage in *CPU* time (`STAGE_TIMERS=cpu`),
the wall figure is the S-line one. I could not reproduce "41-47 ms/frame" in any w148 report; the closest figure is
the whole inline path, 28.6 ms, or `ExecuteCommandLists` 34.2 ms. No slot wait ever ended a GPU gap > 1 ms (0 gaps) — a
slot wait cannot idle the GPU, it can only throttle the title thread while the GPU has 8 submissions queued.

The title's own throttle is **not** the limiter: the delay from GPU completion of submission k-j to the title's next call has
an IQR of 27-35 ms for every j = 1..40 (no lock to any j); `fence.event_*` = 0, `fence.polls` 1772 (it does not wait on
CPU-visible fences); the report's `title lock` says "not locked", mean think 15.3 ms. What limits the frame is the title's CPU
cycle, which *alternates* with the GPU phases instead of overlapping with them.

**(2) Job-thread time on the path.** ~54 % busy of the ~92 ms frame ~ 50 ms per job thread, ~85 % of it ours (rough keyword
classification of noisy stacks; the 99 Hz stack scan has stale-frame noise, use only qualitatively). `table_stamp` (40.8 ms
summed) is the biggest single item; earlier work (`VICTORY_TABLE_TRANSIENT`, witnesses) already cut it from 93. The GPU is
57.6 ms of the 92.6; the 35 ms difference is the serialised hand-over: job threads record, submit thread submits, GPU runs,
repeat. Replay of the same frame (report): K = inf 72, K = 16 87, K = 8 92, K = 4 102 ms/frame run time against a 57.6 ms GPU floor.

**(3) The single biggest change.** Ranked by ms/frame that could be recovered, with what I can and cannot prove on the CPU:

| lever | ceiling ms/frame | status |
|---|---|---|
| title-late 23.2 (job-thread recording cycle, mostly our hooks) | unbounded by this data | needs per-hook CPU cuts; each already worked (`table_stamp`, witnesses...). Next biggest owned item per thread: `execute_indirect`, `on_dispatch`, `readable_cap`, `roots_of` — read them with `--profile-threads` + the new `STAGE_TIMERS=cpu` rows, not stacks |
| submission steps stalling (`exec` > 10 ms) 5.5 | ~+0.65 fps | **cause not yet named**; the diagnostics below name it |
| value-wait holds 4.0 | | `VICTORY_VALUE_WAIT_HOLD` is the console order; cannot be shortened without breaking ordering |
| deeper ring | K = 16 would be ~-5 | `MAX_DEPTH` 8 is bounded by `sanitize_publish::GENERATIONS` (64, baked into translations) >= 8 x depth and `remap::MARGIN` 256 >= 32 x depth (`banks::tests::the_other_rings_are_sized_for_the_deepest_overlap`); a raise needs a warm |
| `VICTORY_SUBMIT_ASYNC=1` at depth 8 | replay K = inf bound 72 ms ~ 13.9 fps; realistic 11.5-12.5 | **unmeasured**: it took the title thread off the 10.7 ms inline slot wait, but the one live run (w116) combined it with MERGE and depth 6 on a loaded machine and ran worse |

I name **`VICTORY_SUBMIT_ASYNC=1` alone at depth 8** as the best-bet fps lever and it already exists; it needs one live A/B,
not new code. The fps change I could implement with CPU proof alone is not large enough to justify new behaviour code.

## 4. The stalls inside `execute` (what the change does)

S-line `exec` wall 17.4 ms/frame (CPU 6.4). Events > 10 ms: 42 in 40 s = 4.6 ms/frame; > 50 ms: 6 events = 3.0 ms/frame (max 538 ms).
Whole-run `exec_phase` (0-plain): record 8.24 s (max 47 ms), **pre_submit 5.20 s (max 1247 ms)**, submit 1.20 s (max 25 ms);
2-plain: record 8.70 s (max 22 ms), pre_submit 1.90 s (max 145 ms), submit 1.38 s (max 22 ms). So stalls > 50 ms are inside
`pre_submit`, whose three steps are the seam flush (`vram_tiles::seam_flush_before_submit`, opt-in, normally a no-op),
`heap_roots::flush_urgent` (serial `URGENT_FLUSH` mutex, restamps) and `sparse_window::flush_for_submit` (takes
`queue_lock`). Which one was not recorded. In time the exec stalls coincide with the `stamp-stall` log bursts (00:03:06
exec 731 ms <-> stamp stalls 00:03:05-06; 00:03:12-13 <-> 296 ms; 00:03:32-34 <-> 249 / 538 ms): heap-stamp jobs sitting in
`madvise(MADV_POPULATE_WRITE, 2 MiB)` (wchan `faultin_page_range`), others on `futex` / `vm_mmap_pgoff` / `fdget_pos`.
`prefault.rs` holds no lock across the madvise (2 MiB slices), so the madvise time is kernel-side.

**Hypothesis, unproven:** cgroup reclaim/swap stalls near the 24 GiB cap. `victory-heavy.slice` memory.max 24 GiB,
`memory.events max` 239,389 (cumulative, the slice, not the run), swap max 4 GiB (10.9 of 64 GiB used on the machine). End of
0-plain: current 21.6 GiB, headroom 3.5 GiB (2-plain 22.6 / 2.56), file 12.6 of which shmem 11.0 (the title memfd) so only
~1.6 GiB is clean reclaimable cache; anon 6.8-9.1, driver malloc `hblkhd` 5.4 GB. PSI full total (slice lifetime) 106 s,
avg300 0.38 % — not conclusive.

**What changed (branch `t3/09cc59f3`):**
- `record/exec_phase.rs`: `Laps::sub` times the three pre-submit steps separately: counters `exec_phase.pre_seam|pre_urgent|pre_sparse.{count,sum_us,max_us}`
  (`pre_submit` stays their sum). Unit test `sub_steps_are_parts_of_the_lap_that_follows_them`.
- `record.rs` (surgical): `list::stamp_stall` guards around record, the three pre-submit steps and `vkQueueSubmit` (kinds
  `ExecRecord/ExecSeam/ExecUrgent/ExecSparse/ExecSubmit`, test `a_submit_step_is_named_in_the_stall_table`). The existing watcher
  (`VICTORY_STAMP_STALL_WATCH`, default on, `=0` off; `VICTORY_STAMP_STALL_MS`, default 300) now logs
  `a submission step has run past the stall limit kind=... value=<submission> wchan=... syscall=... headroom_mib=... psi_some_ms=...
  psi_full_ms=... max_events=...` for these.
- `victory-core/pagecache.rs`: `psi_baseline`, `psi_delta`, `memcg_headroom_kb`, parsers (tests `pressure_and_events_parse`,
  `the_baseline_is_taken_once_and_deltas_never_go_negative`); counters `cgroup.psi_some_us`, `cgroup.psi_full_us`,
  `cgroup.max_events` (deltas since the run's first stall-watch start), and `stamp_stall.headroom_min_kb` (the cgroup's
  lowest headroom sampled every 500 ms).
- Cost: one registered entry per step (the guards already used by heap stamping), the watcher samples every 100 ms; `=0` removes it.
- Tests run (CPU only): `cargo nextest run -p victory-core -p victory-gpu -E 'test(pagecache) | test(stamp_stall) | test(exec_phase) ...'`: 14 / 14 pass.

## 5. What the runner should do

1. A/B for the fps lever (runtime switches, no warm):
   `scripts/gpu ./target/release/victory-soak --ab-live 'plain,VICTORY_SUBMIT_ASYNC=1' --ab-skip-warm ...` (same flags as w148,
   `VICTORY_STAGE_TIMERS=cpu` off for the fps read). Expect 11-12.5 fps against ~11 plain; the depth-8 pipelining is what to read
   (`perf queue ring:`, slot wait on guest-20 -> ~0).
2. On any plain run read: the `a submission step has run past the stall limit` lines (kind, wchan, `headroom_mib`, `psi_full_ms`),
   counters `exec_phase.pre_{seam,urgent,sparse}.max_us`, `cgroup.psi_full_us`, `cgroup.max_events`,
   `stamp_stall.headroom_min_kb`. If `headroom_mib` is under ~1000 and `psi_full_ms` / `max_events` climb during the stalls the
   cause is the 24 GiB cap: then lower the working set (title anon, driver malloc ~5.4 GB) or raise the slice for game loads.
   If the kind is `ExecSparse` with wchan on `queue_lock` the sparse window flush waits for another thread's queue use;
   if `ExecUrgent`, the urgent restamp is sitting behind heap-stamp page faults.
3. Expected ms saved by the delivered change: 0. The ceiling its findings point at: ~5.5 ms/frame (~+0.65 fps).
