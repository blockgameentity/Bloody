# The GPU long tail: what ranks 41..N cost, why, and the tools to see it (2026-12-19, CPU only)

Question: w141's per-pipeline GPU time sums to 76.3 ms/frame, the top 40 are 40.5, the other ~36 ms is hundreds of pipelines nobody
had looked at. Nothing here ran on the GPU.

## 0. Findings in five lines

1. **The tail was never recorded** in w141/w142 (`VICTORY_GPU_TIME_TOP` = 40 by default, one log line per 5 s window). Two older runs
   did record all pipelines (`target/loop/w47-diag`, `w45-views`, `VICTORY_GPU_TIME_TOP=4096`); w47-diag is the data below
   (Dec 18, 114.6 ms/frame, 3.6 fps). Its tail is 40.1 ms/frame, **the same absolute size as w141's 35.8** while its top-40 fell
   from 74 to 40 ms: the tail is now ~47 % of GPU time and nobody optimised it.
2. **The tail is flat, not a few big things**: 1,272 pipelines past rank 40, 1,914 binds/frame; ranks 41-100 are 18.1 ms,
   101-200 10.7, 201-400 7.8, 401-1313 3.9. No single tail kernel is above 0.53 ms/frame.
3. **~2,950 binds/frame, every one preceded by an `ALL_COMMANDS` timestamp drain.** The smallest intervals sit on a hard floor of
   5.4 us (the 10th-30th percentile of tiny dispatches is exactly 5.4 us). A floor of 3-5.4 us per bind is 7.6-11.6 ms/frame of the
   114.5 (tail share 5.0-8.0 ms): **a measurement artifact of the profiler until G16 (already written, never run) says what a drain costs.**
4. **The rest of the tail is not ALU**: of the 412 tail computes seen in the dumped frame, 307 (13.6 ms/frame) explain < 30 % of
   their time even with an 8x translation expansion over the console instruction count; their time is a per-dispatch latency of
   ~22 us over the floor, independent of thread count (median 12-18 us from 512 to 262k threads) and uncorrelated with static
   size, loads or calls (|r| <= 0.3). Merging dispatches could save < 1 ms (section 4).
5. **The report's `/frame` counters divide by presents, not world frames.** `barriers 56/frame (866007 calls over 15479 frames; last
   frame 1581)`: 15,479 presents are mostly the loading screen at ~400 fps; the world frames (~10 fps) carry ~1,600 barriers and ~2,000-3,000
   marks each. The w141 note "barrier or submit lever has ~1 ms" (`gpu-fixed-cost-and-idle-w141`, section 1) used the 56; redo it with 1,581.

## 1. The distribution (w47-diag, steady 8 windows, 147 frames = 114.57 ms/frame, 1,313 pipelines)

| ranks | ms/frame | compute | graphics | binds/frame | us/bind |
|---|---|---|---|---|---|
| 1-10 | 43.4 | 40.5 | 0.0 | 751 | 57.8 |
| 11-40 | 30.6 | 18.4 | 12.2 | 113 | 270.8 |
| **41-100** | 18.1 | 9.8 | 7.9 | 417 | 43.4 |
| **101-200** | 10.7 | 6.4 | 4.3 | 312 | 34.3 |
| **201-400** | 7.8 | 4.5 | 3.3 | 461 | 16.9 |
| **401-1313** | 3.9 | 2.5 | 1.5 | 894 | 4.4 |

Tail (ranks 41+) by ms per bind:

| us/bind | pipelines | ms/frame | binds/frame |
|---|---|---|---|
| < 10 | 779 | 4.85 | 1,337 |
| 10-20 | 162 | 3.96 | 282 |
| 20-50 | 163 | 8.60 | 287 |
| 50-100 | 82 | 6.40 | 96 |
| 100-300 | 64 | 10.02 | 66 |
| 300-1000 | 18 | 6.04 | 15 |
| >= 1000 | 5 | 0.67 | 0.4 |

By kind: compute 523 pipelines 23.1 ms (707 binds), graphics 749 pipelines 17.0 ms (1,206 binds; 7.4-8 us/bind for the many small
families `VS_TiledLighting` x180 pipelines, `MS_VS_TransformD` x75, `MS_VS_Transform` x28), `(before the first bind)` 0.5.
Biggest tail families (ms/frame, pipelines): `scattering_transmittance_system` 4.25 (104, the `CS_Gather_Classified_N` / raymarch variants,
~38 us/bind), `MS_VS_TransformD` 1.73, `indirect_diffuse_lighting` 1.66 (16), `compute_graph_ops` 1.36 (23), `VS_TiledLighting` 1.34 (180),
`indirect_light_probes` 1.30 (56), `meshlet_culling` 1.26 (12, five 1-group kernels in a chain, 8.9 passes/frame at 6-20 us each),
`MS_VS_PedTransformPreSkinD` 0.94, `shader_binning_utils` 0.85, `smh_sim_1` 0.84 (4 pipelines, 3 binds, 278 us each: real work).
Full lists: `docs/status/gpu-long-tail-w47-top300.tsv` (ranks 1-299 with console instruction counts) and
`gpu-long-tail-w47-compute.tsv` (every compute pipeline joined with its dumped dispatch grid, LocalSize, SPIR-V facts, ideal time).

## 2. Per-bind fixed cost against work (compute, tail, joined with `w47-diag/frame-dump.txt` dispatch grids and the cached SPIR-V)

`ideal` = groups x LocalSize x console instructions / 41 T lane-ops/s (RTX 4090 FP32 floor; real kernels reach 30-50 %, the translated
code is 3-9x the console's instruction count).

| groups / dispatch | pipelines | ms/frame | binds/frame | us/bind | ideal us/bind | measured / ideal |
|---|---|---|---|---|---|---|
| <= 1 | 136 | 2.01 | 180 | 11.2 | 0.00 | - |
| 2-15 | 49 | 1.98 | 102 | 19.5 | 0.02 | 1,178 |
| 16-255 | 76 | 5.09 | 145 | 35.0 | 0.21 | 164 |
| 256-4095 | 90 | 5.29 | 111 | 47.7 | 1.44 | 33 |
| >= 4096 | 61 | 5.00 | 59 | 84.5 | 15.3 | 5.5 |

By threads per dispatch: <= 64 threads 117 pipelines median 5.4 us (the floor), 64-512 median 12.4, 512-4k 14.8, 4k-32k 17.8, 32k-262k 16.9,
> 262k 51.1. The median is flat from 512 to 262,144 threads: **a per-dispatch latency of 12-18 us, ~7-12 us above the drain floor,
that does not scale with work.** Tail computes where ALU (x8 expansion) explains < 30 % of the time: 307 pipelines, 13.6 ms/frame, 492 binds/frame,
of which 2.6 ms is the floor and **11.0 ms/frame is excess, mean 22 us per bind**. Only the >= 4096-group class (5.0 ms) looks ALU-bound.
Static correlations of log(us/bind) with log(1+x) over 261 small tail computes: groups +0.34, calls +0.28, LDS vars +0.24, barriers +0.19,
console instrs +0.07, SPIR-V size +0.06, global loads -0.01, loops -0.03: none explains the cost, so it is not helper calls, size or
loop structure (the opposite of the top-10, where calls +0.48 and size +0.43).

## 3. Candidate systemic causes, ruled in or out with what the CPU can see

| candidate | verdict |
|---|---|
| profiler drain (`ALL_COMMANDS` timestamp before every bind) | **in, floor 3-5.4 us x ~2,950 binds = 7.6-11.6 ms/frame of the sum, 5-8 of the tail.** Measured nowhere: G16 (`ts all/top/bottom`) exists and has never run. Marks also remove the overlap of back-to-back independent dispatches, so a profiled frame is longer than an unprofiled one |
| root block -> table -> view guard chain per thread | plausible for the excess (the root block ring is `DEVICE_LOCAL|HOST_VISIBLE` = VRAM, but the tables and views are the title's host-memory imports, PCIe ~1.5-3 us per dependent hop, 4-8 hops = 10-20 us); not provable on the CPU. g14 shows it for one kernel (`fa264909`: 3.91 ms live placement vs 0.046 VRAM). Tail views are not in any `[VIEWS]` dump (only the top ~40 were dumped), so no placement census exists for them: `VICTORY_DUMP_VIEWS=top:300` would give it |
| workgroup 64 vs host wave 32 | out for the floor class: median 5.4 us for 1-group 32/64-thread kernels alike |
| LDS declarations | out: exact (`VICTORY_LDS_EXACT`), 0-2 variables on tiny kernels, correlation +0.24 only through barriers |
| barrier drain between tiny dependent dispatches | **in, and bigger than assumed**: ~1,581 barriers per world frame (45 % mixed->mixed full flushes), see section 0 point 5. Their tails sit inside kernel intervals |
| cold L2 / launch latency | consistent with the flat 12-18 us, unmeasurable here |
| translation expansion | out for the latency class (no correlation with instruction count), in for the >= 4096-group class (5.5x ideal, typical of x3-9 expansion) |

## 4. Can merging dispatches cut it?

Dispatches of <= 64 threads: 117 pipelines, 145 binds/frame, 1.48 ms/frame; <= 512 threads: 54 pipelines, 113 binds, 1.96 ms. Even if every one of
the ~260 binds of <= 512 threads cost only the 5.4 us floor, the saving is (10.2-5.4) x 145 + (17.4-5.4) x 113 = **2.0 ms/frame at the very
most, 0.7 ms for the <= 64-thread class alone**. Chains like `meshlet_culling` (five 1-group kernels, 8.9 x/frame) would save 0.3 ms. Merging
title-issued dispatches needs a generated fused module per chain (GPU-driven args, indirect clamp batches in between) for under 1 ms: not worth it.
The excess (11 ms) is per-dispatch latency a merge does not touch; it moves with placement (host -> VRAM views), which is the tiles/shadow work.

## 5. What was implemented (all runtime, no warm, `=0`/unset = old)

* **`VICTORY_GPU_TIME_ALL=1`** (off): every pipeline of every window as rows of `gpu-time-all-<suffix>.tsv` beside `VICTORY_COUNTERS`
  (`window end_unix_ms window_s ms binds label`; `=<file>` picks the path) and the `GPU time by pipeline` log block lists all of them
  (`gpu_time_all.rs`, `gpu_time.rs`). `VICTORY_GPU_TIME_TOP=<n>` already did the log half.
* **Always on with `VICTORY_GPU_TIMESTAMPS=1`: a `GPU time intervals:` event per window** (22 buckets, 1 us steps to 16 us, then 20/30/50/100/300/open;
  count and ms per bucket) and **`perf tail` lines in `report.txt`** (`perf_tail.rs`, 3 unit tests): `ranks 41+: X ms/frame = Y % of Z`,
  the listed tail split by us/bind, and `N marks/frame ... under 6 us K marks = M ms/frame` so the mark floor is read from every run.
  Checked on the w47-diag log: `ranks 41+: 40.1 ms/frame = 35% of 114.6 ms GPU/frame | 1272 pipelines listed: 40.1 ms/frame, 1914 binds/frame`.
* **`VICTORY_GPU_TS_HOT=<n>`** (off; `victory_vulkan::timestamps`): marks only the `n` busiest pipelines of the previous window on their own;
  consecutive binds of any other pipeline share one `GROUP` mark (label `(tail group ...)`), so the profiler's drains fall from one per bind to
  one per hot/tail transition. Every `VICTORY_GPU_TS_HOT_REFRESH`-th window (default 4) runs unfolded so a pipeline that became heavy
  re-enters the set. Purpose: **measure the drain's real cost** as the difference of `GPU in submissions` (perf queue) and `timestamp marks/frame`
  between the plain side and the HOT side; it is not an attribution mode (folded windows lump the tail, so read the top-40 from the plain side).
  Proof: folding rule and "marks written for binds 1,3,4,0,2 = 1, GROUP, 2" unit test; 382 harness tests, timestamps/gpu_time tests pass.
* `scripts/gpu_tail.py` (distribution of a log or TSV by rank band, us/bind bucket, kind and family; `--console` adds console instruction counts) and
  `scripts/gpu_tail_join.py` (compute rows joined with a frame dump's dispatch grids and the cached SPIR-V's LocalSize, loads, calls, barriers).
  Both run under `scripts/shell python3 -I`.

Not implemented, and why: no translator lever. Nothing in the static data separates the tail kernels from each other except size of dispatch
(correlations above), so there is no codegen change to prove; a switch that changes SPIR-V for a flat 523-kernel population without a measured cause
would be guessing. The levers with a number are measurement (the drain) and placement (the latency excess).

## 6. For the GPU runner (no warm: runtime switches only)

```
# 1. the drain, measured on the card (a gate, ~seconds): ts all vs top vs bottom, barrier shapes
scripts/gpu env VICTORY_GATES=G16 cargo nextest run -p victory-vulkan g16_barrier_shapes --no-capture
# 2. one A/B, windowed, same flags as w141: the tail listed, the drain removed, the drain moved
--ab-live 'plain,VICTORY_GPU_TIME_ALL=1,VICTORY_GPU_TS_HOT=40,VICTORY_GPU_TIMESTAMP_STAGE=bottom,VICTORY_GPU_TIMESTAMPS=0' --ab-skip-warm
```
Read: side 2 (`TIME_ALL=1`): `perf tail` lines and `gpu-time-all-*.tsv` (run `scripts/shell python3 -I scripts/gpu_tail.py <run log> --ms-per-frame <perf steady GPU ms/frame> --console ~/.cache/victory/cache/shader-tax/console.tsv`);
side 3 (`HOT=40`): `timestamp marks/frame` (expect ~3x fewer), `perf queue GPU in submissions`, steady fps; side 4 (`bottom`): the same with the mark not draining later
commands; side 5 (`TIMESTAMPS=0`): steady fps only (no GPU numbers). **If GPU in submissions falls by more than ~5 ms/frame from side 1 to 3, or fps rises on side 5, the profiled GPU
numbers of every run since w47 were inflated by that much and the tail floor above is the profiler; if nothing moves, the tail's fixed cost is real and the
12-18 us per dispatch is a latency to cut by placement.** Also `VICTORY_DUMP_VIEWS=top:300` on one frame dump gives the placement of the tail's views (`victory-soak --placement`).
Expected ms saved by this work: 0 on the title (measurement only); the A/B sizes a potential 5-12 ms of profiler overhead in the GPU numbers.
