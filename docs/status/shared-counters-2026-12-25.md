# Shared counters in system memory, prices of single commands, first paired A/B (w276..w279, 2026-12-25)

## The finding: one atomic a workgroup on a counter in system memory costs 28 ns, one after the other

Gate G27 (`scripts/gpu env VICTORY_GATES=G27 cargo nextest run -p victory-vulkan g27_ --no-capture`), RTX 4090:

| workgroups, one `buffer_atomic_add` each | counter in system memory | in video memory |
|---:|---:|---:|
| 2,560 | 53 us | 3 us |
| 14,400 | 402 us | 9 us |
| 57,600 | 1,675 us | 31 us |

Loads of the same words cost nothing extra; the adds are serialised per cache line. The title's counters (52, 64, 88, 4, 128, 80 bytes)
stayed in system memory because their 64 KiB page also holds indirect arguments (`host.not_promoted reason=indirect_args`).
91 programs of a frame add to such counters: 9.74 ms/frame in w276.

`VICTORY_SHARED_COUNTERS` (default on, runtime, `=0` = only `raybin.rs`'s counter; `vram_shadow/counters.rs`) serves them from small VRAM shadows.

us per dispatch, w276 -> w279: `b2c93c42` 2442 -> 1043, `0c9f3d9e` 1490 -> 465, `4f426e1f` 864 -> 97, `52ca6a87` 635 -> under 97,
`9c6a0916` 589 -> 103, `f3e2d16a` 563 -> 115. **The frame did not get shorter** (`scene-diff` +0.0 %, quartiles -9.5..+117 %): w279 was CPU-bound
(critical path 42.3 ms: job hooks 18.1, GPU wait 10.4, title 9.6) and had 4 GB in swap. Picture at 100 s: right.

**A fault of w279, fixed after it:** 586 of 784 shadows were 32-byte ranges inside the title's 174 MB arena view (`0xf5200000`), sent home on the job
threads with GPU waits, and they filled the 512-entry watch table. `standing.rs` now keeps small shadows out of arena views for good, and a range the
watch table does not hold gets no shadow.

## Prices of single commands (G25, G26)

- A barrier with `INDIRECT_COMMAND_READ` 2.23 us, without 0.67 us (about 0.5 ms/frame if only given where needed: not done).
- Colour to stencil: one image copy with `VK_KHR_maintenance8` instead of the buffer route (`VICTORY_STENCIL_COPY_DIRECT=0` = old), ~0.14 ms/frame expected.
- `VICTORY_GPU_MARKS=kinds`: a mark per command outside a pass. Per-kernel marks do not lengthen the frame (w275 `submit` against w276: -3.6 %, noise).

## The paired A/B inside one load works (w278, 81 pairs)

`--warm-auto --ab-variants 'SIDE,SIDE' --ab-hashes @<file>`; `VICTORY_WARM_RUNS=<dir with a hot-pipelines.txt of only those kernels>` keeps each side's warm short.

- `VICTORY_CHEAP_BOUNDS=0` against on: no difference.
- `VICTORY_LEGACY_ASSUME_FINITE=1` (what an exact, cheaper legacy multiply could give at most): ~0.4 of 44 ms. Not worth building.
- `LANE_UNIFORM`, `IMAGE_QUERY_NESTED`, `INLOOP_RESOLVE_LCA`, `LANE_FF1_REUSE`: only `3971f541` gains (-47 %, 0.08 ms/frame).

Conclusion: polishing shader code does not reach the goal; placement and the CPU path do.

## After the arena fix (w280, w282) and the profile-guided build (w281)

- Straddle demotions 586 -> 1 a run, small shadows made 642 -> 58, bans 91 -> 0. ms/frame at the same scene: w282 against w279 +2.4 % (noise).
- `cargo xtask build-pgo` (profile + thin LTO + one codegen unit): **no gain** (w281 against w282 +8.9 %, quartiles +4.1..+21.8; us per hook call the same).
  The record hooks wait for memory, not for instructions.
- GPU frame of w282, 34.3 ms: compute 21.9 ms in 813 binds (249 of them 15-40 us, 5.8 ms; 12 over 300 us, 5.7 ms), mesh 6.7 ms, vertex 4.4 ms. No pipeline over 1 ms.
- Swap: 3.7 GB of the game, but memory pressure stopped everything for 2.4 s of 120 (`cgroup.psi_full_us`): not the main brake.
- The clock reads of our own timers are ~4 % of the job threads' active samples.

## Afterwards (w283, w284, 2026-12-25)

- **The change had a cost of its own, now gone.** Each small shadow was copied back to host memory four times a second with its own
  allocation, command pool, submission and fence (58 shadows, 230 a second). The driver's locks they took made every
  `vkQueueSubmit` of the title's queue 115 us instead of 44, and `vkQueueBindSparse` 71 instead of 45 (`exec_phase.*`, w276..w278
  against w281..w283). `victory_vulkan::gather` + `vram_shadow/refresh.rs`: one submission a tick for all of them, objects kept.
  w284 against w282 at the same scene: **-9.2 % ms/frame** (26.0 fps, 39.6 ms); submit 40 us, sparse 39 us; GPU idle 10.0 -> 5.0 ms/frame.
  One load a side, both with ~4 GB in swap; picture at 100 s right.
- **`perf queue anatomy` was wrong for every run with a ring deeper than 4** (the clock join tried depths 1..4; the ring is 16): the
  offset was 8 ms off, and the GPU's wait for our recording and submitting was booked as "queued". Fixed (1..16).
- `VICTORY_DEFER_RECORD=1` (w283): +0.8 % against w282, noise: the title's time fell, the wait for the recorders took its place. Off.
- **w285** (`VICTORY_DEFER_RECORD=1 VICTORY_GPU_TIMESTAMPS=submit`, after the fix): 38.4 ms/frame, -4.3 % against w284, within noise. The title's threads
  are free of the hooks, but the frame then waits for the workers (`wait.defer_drain` 11.1 ms, 7.2 of it for one long list) and the GPU alone needs
  31.4-33.5 ms. Stays off. **The GPU is the limit now**; CPU work alone cannot take the frame under ~33 ms.
- `compute_hooks::run` is no longer contended (record-hooks note, blocker 1): w284 `t.ch.total` 3.3 us a call, 1.8 of it the table walk
  (`walk_memo` 70 % hits), the book 0.18.
- `1e0c7e3e` (InstanceRotationFixup) and `61cbb9df` (PrescalarizeLightLoop) hold **no atomics**: they are no counter kernels. Only `8301c3da` is.
