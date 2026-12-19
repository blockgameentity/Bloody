# Keeping the GPU fed: ring depth, in-flight reading, null-bound clamp (2026-12-19, CPU-proved only)

Input: `target/loop/w123-ab/0-plain` (clean GPU-bound plain run: 9.14 fps, frame 109 ms, GPU busy 89.5 + idle 20.2) and
`w116-ab` (depth 3 / 6 / 8 / async+merge). Nothing here ran on the GPU.

## 1. What limits submissions in flight today

* **Recorder ring (`record/banks.rs`, `overlap.rs`).** A submission of `n` lists records into one *bank* of `width` (64) command
  buffers and may only do so after the submission that last used that bank has been *reached* on the timeline. `depth` banks, so
  submission `k` waits for `k - depth` (default 3, `VICTORY_QUEUE_OVERLAP`, up to 8). The wait is taken outside the queue lock
  (`record/shared.rs::slot_wait`, called from `queue_issue::issue` holding only the lane turn); record + `vkQueueSubmit`
  follow (p50 0.21 ms). The unit is a *submission*: w123 had 32.4 a frame, 4.9 lists each, the GPU 2.8 ms of work per
  submission on average but most of it in a few big ones. A bank holds a one-list copy as well as a 24 ms lighting
  submission, so three tiny ones leave the GPU dry: when the wait for `k-3` ends, `k-2` and `k-1` are done a few hundred
  microseconds later and the GPU idles through `k`'s record + submit.
* **Why it is safe above 1 (and why it was not before).** The 2026-12-11 `rr1` freeze was unbounded rotating slots *and* fences
  told at the call: the title rewrote memory the GPU still read. `overlap.rs` makes that one policy: depth > 1 forces
  (a) queue `Signal`s told when the GPU passed them (`fence_async`, also against `VICTORY_FENCE_ASYNC=0`) and
  (b) bottom-of-pipe writes held until their submission completed (`list::defer_write`). Root-parameter slices have their own
  wait on the value that named them (65,536-slice ring, `slice_overwrites_inflight` 0 in every run at depth 3, 6, 8), the staging
  ring and the timestamp pools wait per slot, the guard table has 64 generations (one publish per submission at most) and
  `remap::MARGIN` is 256 submissions: `banks::tests::the_other_rings_are_sized_for_the_deepest_overlap` pins 8.
  `VICTORY_RING_DEPTH` alone gets the same coupling. Depth 3 is the default since `aad7fa59`.
* **Depth 6 and 8 have run live and clean** (w116-ab sides 2/3: log `queue overlap: 6/8 submissions in flight`, `slice_overwrites_inflight`
  0, no Xid, ran past `--for`) but never in a GPU-bound run: both were title-bound (w116: frame 125 vs 128 vs 160 ms, `title (nothing
  handed over)` idle 25 -> 36 -> 64 ms), so the fps did not move while our own idle did: `queue ran dry before` 23 % -> 12 %,
  idle from our path 12.0 -> 4.4 ms (record + submit 7.3 -> 1.0) at depth 6. The anatomy line's "ring depth 4 found by the clock join"
  for both is the join's inference on a title-bound run, not the depth the ring had.
* **Async submit (`VICTORY_SUBMIT_ASYNC`) is a different lever** (it unhooks the *title's thread* from the slot wait) and ran worse
  in w116 (6.3 fps, GPU +17 ms): stays off.

## 2. What the w123 numbers say a deeper ring can buy

`perf queue` of w123: idle 20.2 ms = title 5.2 (nothing handed over) + our path 12.8 (prep/hold/turn 4.0, record + submit 8.7) +
driver 2.3. Run-ahead: "before 88 title-late gaps the GPU still had p50 1.7 / p90 15.0 ms queued when the title's last call
returned, and its next call came p50 16.4 / p90 46.1 ms later". The title returns from its last call of a burst only when the
slot wait ends, i.e. with ~2 submissions left on the GPU, then thinks for 16 ms (p90 46): so *the ring is what makes the title late*
and 5.2 of the 20.2 ms are this run-ahead gap, not a slow title. "Title lock: not locked" (next call 12.2 ms, sd 14.3, after the
GPU end of k-1, sd 14.3 after the GPU ran dry, sd 17.4 after its own return): the title thinks on its own clock, so a queue that holds
more than its think time of GPU work (16 ms median, 46 p90; submissions average 2.8 ms) overlaps it, nothing more is gained past that.
Replay (optimistic): K=3 109 (the run), K=4 105, K=8 99, K=16 96, K=inf 90 = GPU busy 89.5 floor. **The most a ring can give is
19 ms (17 %); depth 8 gets ~10 of it.** The rest of the frame is GPU work.

## 3. What this change adds (all runtime switches, no warm)

| switch | default | effect |
|---|---|---|
| `VICTORY_QUEUE_OVERLAP=auto` | off (default depth stays 3) | all 8 banks allocated, 3 in rotation; one more bank per 64-submission window in which >= 3 submissions *waited for their slot and then found the GPU idle* (`record/adapt.rs`). Never goes down. Same honest fences/held writes as any depth > 1. Log: `queue overlap auto: ... one more bank`. |
| `ring.*` counters (always on, 1 `vkGetSemaphoreCounterValue` per submit) | on | `ring.in_flight_0..9` = submissions the GPU still held when each began to record (0 = ran dry on our path), `ring.in_flight_sum`, `ring.dry`, `ring.eff_depth`, `ring.grown`; report line `perf queue    ring: ...` |
| `VICTORY_CLAMP_SKIP_NULL` | on (`=0` old) | no indirect-clamp batch in front of an indirect dispatch/draw whose pipeline bind is null (`indirect_clamp/null_skip.rs`) |
| `null_interval.*` (gpu-stats, with `VICTORY_GPU_TIMESTAMPS=1`) | on with timestamps | what the interval a null bind opens holds: barriers, pass opens/closes, clears, copies, clamp batches, dropped draws/dispatches |

Tests: `record::adapt` (grows one bank a window, never for a late title or a ring that still has work queued, clamped),
`record::banks::tests::a_growing_rotation_never_records_into_a_slot_in_flight_and_is_bounded_by_its_depth` (random list counts,
adversarial GPU, rotation growing mid-run: no slot recorded in flight, unfinished <= banks in rotation, widening drains first),
`overlap::tests::auto_*`, `record::inflight`, `queue_timeline::ring`, `indirect_clamp::tests_null` (6), `null_census`.

## 4. `(no pipeline bound)`: 3.0 ms/frame, 114.5 binds/frame, 26 us each

`timestamps.rs` writes a mark at every `Command::BindPipeline` and charges the next interval to that handle; a null handle (a pipeline
still being made on a worker, refused, or taint-dropped) is label 0. The recorder then drops every draw/dispatch until the next real
bind, so such an interval holds only the non-draw work between two binds plus the mark's own `ALL_COMMANDS` drain (O7: ~5.5 us each,
so ~0.6 of the 3 ms). Counters of w123: 292,314 null *compute* binds against 669 graphics (60 a frame over 4.9k frames), 463k indirect
dispatches and 340,960 clamp batches (70 a frame, 3.7 a frame closing a render pass). The indirect-clamp plan did not know about null
binds: it put a batch (pre-drain barrier, clamp dispatch, barrier behind it, and a close/reopen of an open pass) in front of dispatches
and mesh draws the recorder then dropped, and that work lands in the null bind's interval. `VICTORY_CLAMP_SKIP_NULL` removes exactly
those. Expected: part of the 3 ms (the census says how much: `null_interval.clamp_batch` against `.barrier`/`.pass_open`) plus the
CPU time of ~70 batches a frame on the recording thread. The remainder is the title's own barriers/pass opens whose draws are dropped
(eliminating those means eliminating the pipelines that are not made: warm/taint policy, not the recorder).

## 5. GPU A/B for the runner (plain, `VICTORY_GPU_TIMESTAMPS=1`, warm, no translator change: no re-warm)

Clean machine (load < 8), steady window, two replicates each:

```
scripts/gpu ./target/release/victory-soak --window --seed-data ~/.cache/victory/data --max-rss 20480 --for 90 \
  --ab-live 'plain,VICTORY_QUEUE_OVERLAP=4,VICTORY_QUEUE_OVERLAP=6,VICTORY_QUEUE_OVERLAP=8,VICTORY_QUEUE_OVERLAP=auto,VICTORY_CLAMP_SKIP_NULL=0' \
  --ab-skip-warm --out target/loop/q2 -- ./target/release/victory run /home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/game_scarlett_master.exe --execute
```

(same env as w123: `VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1 VICTORY_PIPELINE_STORE=binary VICTORY_RAYTRACING=off`.) Side `plain` is
the new build with defaults (clamp skip on, depth 3); `VICTORY_CLAMP_SKIP_NULL=0` is the old plan against it. Read per side:
`perf queue    ring:` (in-flight histogram: does it reach the depth, how many records began dry), `anatomy` idle split and the replay,
`slot wait`, `(no pipeline bound)` ms/frame in `perf gpu`, `indirect.clamp_skipped_null` / `indirect.clamp_batches` and `null_interval.*` in
`gpu-stats`, `ring.eff_depth` on the auto side (must settle between 3 and 8), `slice_overwrites_inflight` 0, no Xid, `fence_async.*`, the
lit-world line and `shown.png` unchanged.

Expected, from the replay on w123: depth 4 -4 ms, 6 about -8, 8 about -10 of 109 ms/frame (9.1 -> 10.0 fps); `auto` -6 to -10 once settled;
clamp skip -1 to -2 ms GPU (and less CPU on the recording thread). A side whose `title (nothing handed over)` idle grows while ours
shrinks is title-bound: judge by the in-flight histogram, not fps (w116).
