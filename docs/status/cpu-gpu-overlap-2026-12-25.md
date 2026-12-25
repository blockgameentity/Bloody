# CPU/GPU Frame Overlap Analysis (2026-12-25)

Branch: `t3/cpu-gpu-frame-overlap` (base `c6c51bde`). Data: `w254-wave30-quiet`, `w257-free`, `w258-defer-record`.

## Verdict

CPU and GPU are **already ~1-frame pipelined**; they do not serialize end-to-end. In `w254` (report: 57.0 ms/f, GPU busy 50.7 + idle 6.2 ms/f; 890-frame steady window 27560..28450: 59.81 ms/f wall, true union busy 52.54 + gap 7.28 ms/f), `critpath` reports ~40 ms CPU + 15.4 ms GPU-wait because `guest-19` runs frame N+1 CPU while the GPU runs frame N, then sleeps for the remainder of frame N-1's fence. Across 409 `delta==11` pairs in `w254`, `cpu` (p10/p50/p90 28.7/35.7/52.4 ms, spread 23.7) and `wait` (9.1/23.4/32.5 ms, spread 23.4) anti-correlate (`cpu+wait` spread 13.9 ms).

## Frame Graph (`w254`, `t = 0` at `P 28000`, aligned on `beh==0` `gpu_start >= cpu_sub_end`)

Each frame is **53 subs / ~190 lists** ending in an `L=19` burst (~1.8 ms GPU) that signals fence `0x20008af0010` (+11/frame). `guest-19` spins in `Sleep(0)` at `game_scarlett_master.exe+0x4fb0c27` for the previous frame's `L=19` end.

```text
ms:    0         40        80        120       160       200       240       280       315
CPU:   [F28000: 53 subs]P1--wait(68021)                                                 (P 28001 @ 69.5)
       v=105401..105453     [F28001: 53 subs]P2--wait(68032)                            (P 28002 @ 135.2)
                            v=105454..105506     [F28002: 53 subs]P3--wait(68043)       (P 28003 @ 189.0)
                                                 v=105507..105559     [F28003: 53 subs] (P 28004 @ 235.7)
GPU:   [...F27999 L=19]     [F28000: 80.9..143.2] [F28001: 143.3..198.7] [F28002: 198.8..256.9] [F28003..313.6]
       ends 80.75 (68021)   62.29ms (dry=7!)      55.40ms (dry=0)        58.12ms (dry=0)        56.66ms (dry=0)
```

In `F28001..28003`, `dry=0` and inter-frame GPU gaps are **0.07-0.08 ms**. In `F28000`, `exec` spiked to 34.2 ms (vs 18.0-23.2 ms) on burst `v=105430..105441` (12 tiny `L=1..4` segs from one call `enter_us`), draining `beh` 14->0 (`dry=7`, ~5.4 ms GPU idle).

## Checklist (all 8 causes)

1. **Mid-submission completion write**: No. The spun address `0x20008af0010` (`w254`) / `0x2000ad00010` (`w258`) is the graphics queue's `ID3D12Fence`, signaled *after* the 1.8 ms `L=19` burst (`v=105400`, `105453`, `105506`). `write_t` tracks `gpu_end` within 0.01-0.10 ms.
2. **Ring/slot waits standing in for title waits**: Indirectly via `xqueue-release`. `ring.eff_depth=16`; `slot_wait` is 25.1 ms/f (`w254`, `L=1` alone is 21.3 ms/f) and 30.0 ms/f (`w258`), off the title thread (`VICTORY_SUBMIT_ASYNC` default on, `async_admit_blocks=0` in `w254`). Hidden when `beh>0`, but filling banks with `L=1` subs delays `xqueue-release` recording of later bursts.
3. **Value writes held behind our copies**: No. `queue_issue.rs` hands `writes` to `fence_async::write_after` right after `vkQueueSubmit`; no copy pass precedes the signal.
4. **Poll/wake latency**: Negligible. `spin_end - write_t`: `w254` p50 -0.1 us / p90 0.0 / max 0.1 us; `w258` p50 -0.2 / max 0.1 us. `fence_async.told_us` averages 1.1 us/due (`blocked_n=0`, `late_n=1.9%`).
5. **Present/swapchain waits**: Zero (`xqueue.present_waits=0`, `present_deferred=0` in `w254` and `w258`, `VICTORY_PRESENT_DEFER=1`).
6. **Submissions merged/split unhelpfully**: **Yes.** `VICTORY_SUBMIT_MERGE` is default on, yet **`xqueue.submits_merged=0` and `copy_submits_coalesced=0`** across all 129,002 submits (`w254`) and 106,413 (`w258`). Four causes: (a) `value_hold.rs:219` passes the whole call's `value_wait` (72.7% `w254`, 78.2% `w258`) to every segment, and `submit.rs`/`model.rs` unconditionally refuse to merge `value_wait` even when `VICTORY_LABEL_JOIN` (`precise`) is on and `Model::ticket` ignores `value_wait`; (b) `value_hold` cuts insert `Item::Wait` between segments (8.7 extra subs/f share exact `enter_us`, cap 24 lists); (c) `batch.rs` requires `prev.writes.is_empty()` (246,168 label writes / 129,002 submits in `w254`); (d) `tile_writes.is_some()` only affects `VICTORY_VALUE_WAIT_HOLD=0`.
7. **Uploads inserted before first pass**: `sparse_window::flush_for_submit` is non-blocking (chains via timeline semaphore, `pre_sparse` 3.57 s CPU / ~29 us/sub). `pre_urgent` is 2.50 s (max 77.9 ms, matching `v=110661` `exec=78.1 ms`, 72.1 ms GPU gap).
8. **True GPU idle gap anatomy** (interval union, not per-slot diff): `w254` 890 frames = 7.28 ms/f (same-sub 0.85, `beh>0` 1.66 [`>500us` 0.39], `beh==0` 4.77 [`exec>=g/2` 1.73, `ep>=g/2` 2.33]). `w258` = 8.56 ms/f (same-sub 0.89, `beh>0` 1.79, `beh==0` 5.88 [`exec>=g/2` 3.16, `ep>=g/2` 3.03]; `w258` also had 1335 MiB swap). Big `w254` `beh==0` outliers: `92499` 502 ms (title gap), `106857` 426 ms (`ep=469 ms`), `114501` 191 ms (`ep=252 ms`), `110661` 72 ms (`exec=78 ms`), `93534` 63 ms (`exec=64 ms`).

## Change Implemented

- `crates/victory-gpu/src/record/xqueue/model.rs`, `live/submit.rs`: allow `Model::merge_tail` and `submit_pending_in` to merge adjacent `value_wait` submissions when `self.precise` (`VICTORY_LABEL_JOIN`) is on. Rollback: `VICTORY_SUBMIT_MERGE_VALUE_WAIT=0|off|false` (default on).
- Safety preserved: `Item::Wait`/`Signal`/`Run`/lane/queue boundaries, `prev.writes.is_empty()` (no delayed writes/completions), `skin`/`tile_writes`/list cap, and `prev_vw |= value_wait` (only mutated when `append_merged` runs). When `precise` is off, `value_wait` still refuses merging.
- Tests: updated `model/merge_tests.rs` and `xqueue/merge_tests.rs`, added 200-trial deterministic randomised model test checking exact order, boundaries, writes, epochs, and cross-lane invariants (`nextest run -p victory-gpu xqueue`).

## Bound & What Is Not Proved

- **Bound with today's times and perfect overlap**: `max(CPU, GPU)` = **~50.8-52.5 ms/f** (`w254`: GPU busy 50.7 report / 52.54 union vs critpath CPU ~40 ms; `w257-free`: GPU 40.6 vs CPU ~31 ms; `w258`: GPU 53.8 vs CPU ~44 ms). Only the ~6.2-7.3 ms/f GPU idle gaps can be removed by overlap/submission work. Reaching **8.5 ms/f** requires cutting *both* GPU (50.8 -> <= 8.5 ms) and CPU (40 -> <= 8.5 ms, including the title's own 18-19 ms/f floor; `w254` `job title 18.1`, `w258` `19.2`, `w257-free` `13.7`), and lifting the title's 1-frame-in-flight fence cadence (+11 signals/frame on `0x20008af0010`) requires title-side parallelism or faster GPU frames.
- **Expected savings from this fix**: up to a fraction of the 1.73 ms/f `exec>=g/2` starved gap + 0.75 ms/f `<100us` `beh>0` boundaries, plus lower `slot_wait` (25.1 ms/f). **Not proved offline**: `queue-timeline-1-1.txt` does not record per-submission `writes.is_empty()`, so we cannot count how many of the 93,824 `value_wait` submits in `w254` also pass `prev.writes.is_empty()` and have no intervening `Item::Wait`. We deliberately did *not* relax `prev.writes.is_empty()` because that would delay completions.
- **One game load should read**: `xqueue.submits_merged`, `xqueue.submit_lists_merged`, `ring.dry`, `perf queue` (`slot wait`, `beh==0` starved gap, `exec>=g/2`), and `critpath` frame time.
