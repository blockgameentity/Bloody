# Frame budget: 60 fps and 200x, from the w232 data (2026-12-22, CPU only, no code change)

Data: `target/loop/w232-pcf-quarantine` (13.5 fps, ray tracing off), 25 recorded runs `w208`..`w232`,
`docs/status/gpu-long-tail-w47-compute.tsv` (dispatch sizes, another frame), `victory-soak --tax --top 300` on a
scratch copy. Nothing ran on a GPU. Every figure is **[M]** measured, **[D]** derived from measurements, or
**[A]** assumed.

## Answers

* **No ceiling is proved, on either side, at any millisecond level that matters.** "13.4 ms of title code, so at
  most 38x" is an observation of one schedule, not a bound.
* **200x** (2.56 ms frame, 2.2 ms GPU against p17) is **not credible** on present evidence on either side. That is a
  judgement from estimates, not a proof.
* **60 fps** is **not shown reachable**. The cuts listed below do not add up to 16.7 ms on either side.

## Baselines

| run | frame ms | GPU ms |
|---|---:|---:|
| p17 [M] | 511.6 | 439.9 |
| p18 [M] | 695.7 | 511.7 |
| p19 [M] (SPIR-V override) | 520.1 | 481.9 |
| w232 [M] | 76.8 | 59.5 |

200x of p17 = 2.56 ms frame, 2.20 ms GPU. The three baselines differ by up to 36 %, and they hold a runaway loop
(`ptfx_CS_lightAtlas_Sprite`, 91-115 ms a frame, 0.17 ms in w232). w232 is 6.7x (frame) and 7.4x (GPU) from p17 [D].

## 1. GPU

### Lowest plausible

* Console: about 1440p internal and a 30 fps target on Series X, so at most 33.3 ms of GPU a frame [A, secondary
  reports of Digital Foundry: [neoteo](https://www.neoteo.com/en/gta-vi-targets-30-fps-on-ps5-and-xbox-series-x-but-series-x-holds-steadier-in-digital-foundrys-comparison),
  [gagadget](https://gagadget.com/en/735795-gta-vi-runs-steadier-on-xbox-series-x-than-on-base-ps5-amp/)]. Our
  targets are 2560x1440 with a 3840x2160 composite [M].
* RTX 4090 over Series X: FP32 6.8x (82.6 / 12.15 TF), bandwidth 1.8x (1008 / 560 GB/s), games about 3-4x [A].
* **At the console's efficiency: 8-11 ms [A]. At the peak FP32 ratio: 4.9 ms [A].** With ray tracing on, inside the
  console's 33 ms. Our run has it off.
* We are at 59.5 ms [M], so 5-7x above a native-quality frame [D].

### Why 2.2 ms is implausible, and why that is not a proof

2.2 ms is 15x the console's throughput, more than any hardware ratio (6.8x at most). It would need the console to use
at most 45 % of its ALU, or 12 % of its bandwidth, over its frame [D]. We have no console utilisation figure.

Lower bounds from the hardware, all far under 2.2 ms:

| bound | ms | status |
|---|---:|---|
| Pixels and bandwidth: output written once, G-buffer and depth written and read once | about 0.2 | [D]; colour compression can beat it |
| Commands: 832 compute and 1,460 graphics binds, about 2,200 clamp dispatches, at G13's 0.17 us (0.78 with barrier) | 0.5-3 | [D]; batching changes the count |
| ALU: console static instructions x threads at 100 % of 41 T lane-op/s, joined computes | 2.3 | [D]; static, not executed; graphics not included |

None is a proof about "this frame": a translator can remove or merge work.

### What the 59.5 ms is

Compute 39.9, graphics 18.9, no pipeline 0.7 [M, windows 12-22, 690 frames]. Ranks 41 and below: 31.1 ms over
1,243 pipelines [M]. Top families, ms [M]: scattering/transmittance 6.8, indirect diffuse 6.3, G-buffer 5.8,
shadowmask 4.5, depth prepass 3.9, meshlet culling 2.7, tiled lighting pixels 2.4, light probes 2.2.

It is measured with a timestamp at every bind. G22 found marks cost about 0 in isolation and w145 gained no fps with
them off, but no clean run with them off exists. Treat it as an upper bound of unknown slack [A].

Static tax [M]: SPIR-V function instructions over console instructions, 3.7x for the top 10, 4.7x for the top 39
(27.1 ms). It is not executed instructions and not NVIDIA machine code.

### Kernels above their hardware-scaled share

No console timing per kernel exists. The yardstick here is **3 x the ALU floor, at least 1 us a bind** [A], with
dispatch sizes from another frame (w47) [A]. Indirect sizes may differ.

| kernel | ms [M] | ALU floor [D] | excess [D] |
|---|---:|---:|---:|
| `CS_GenerateShadowMasks_Checkerboard_NoHair` | 3.07 | 0.28 | 2.2 |
| `CS_GatherRaymarchedLocalLightsClassified16` | 1.79 | 0.02 | 1.7 |
| `CS_SSSPrefilterHalf_MaterialTiles` | 0.75 | 0.01 | 0.70 |
| `CS_ReconstructRaymarchClassifiedNoAlpha` | 0.80 | 0.04 | 0.69 |
| `CS_Primary_RegisterAllocationRequests` | 0.68 | 0.001 | 0.68 |
| `CS_BatchCullInitArgs` (41 binds, 15 instructions) | 0.64 | 0.000 | 0.60 |
| `ptfx_CS_PreRenderSprite` | 0.59 | 0.000 | 0.59 |
| `CS_Gather_Classified_18` | 0.52 | 0.001 | 0.52 |
| `CS_Tree_BatchCull` | 0.50 | 0.002 | 0.49 |
| `CS_DepthProcessingHBO` | 0.57 | 0.03 | 0.49 |

All computes with a known size (33.0 of 39.9 ms): ALU floor 2.3 ms, yardstick 7.3 ms, **excess 25.7 ms** [D].
Without a size: `ScreenProbes_ActivateRays` 1.64, `FinalGather` 1.1, `RayMiss` 0.69.

"Excess" means far from the yardstick, not a known cut: `scattering-family-exec-2026-12-22.md` found nothing over 0.3 ms in
exec-mask, control-flow or register traffic of the scattering, SSS and tiled-setup computes (`SSSPrefilterHalf` included).

### Memory placement

687 MB read and 141 MB written over PCIe a frame, against 5.2 and 7.6 GB in VRAM [M]. These are view lengths, not
bytes touched, and include dropped dispatches. `placement-2026-12-22.md` found no GPU time it could pin on them.
The ms here are unknown.

## 2. CPU

Path 73.8 ms [M]: job hooks 34.2, title 21.2 (13.35 running, 0.34 runnable, 7.51 blocked), GPU wait 9.0, submit 5.6,
wake 1.7, other 2.1.

| if free | path ms [D] | fps |
|---|---:|---:|
| hooks and submit | 34.0 | 29 |
| and GPU wait | 25.0 | 40 |
| and title blocked | 17.5 | 57 |
| and wake and other | 13.7 | 73 |

This holds the path's shape fixed, which a real cut would not.

### The "13.4 ms floor, at most 38x" argument

**Dependencies.** Our lock and slot waits do not make the walk jump threads (they are spans inside hooks), and fence
wakes are booked as GPU wait. The 9.5 jumps a frame follow the title's own events [M, `walk.rs`]. But:
* program order on a job worker between two independent jobs is a resource edge, not a data dependency;
* which chain is longest is decided by our hook times. With hooks free, the schedule and the path change.

So 13.35 ms is one chain of today's schedule, not the title's longest data chain.

**Is it the title's code?** Mostly. Leaf samples in the title are 26.5 % of a job thread's running samples [M]; the
path's share is 28 %. So about 0.7 ms of the 13.35 is our unrecorded code [D] (descriptor creation is 2-3 % of running
samples; `CopyPageMappings` mmaps were about 0.9 ms on `guest-19`, fix on `t3/title-runtime-mmap-hotpath`, unmeasured
live). The `clzero` traps are fixed (5 emulated, 5 patched).

**Is its speed inflated?** Yes, by an amount the data do not bound.

| run | fps | title leaf ms/frame per job thread | of which descriptor copy `+0x4d9efd0` |
|---|---:|---:|---:|
| w222 | 15.1 | 8.7 | 3.3 |
| w227 | 13.6 | 9.0 | 5.8 |
| w232 | 13.5 | 9.1 | 5.2 |
| w228 | 11.7 | 14.5 | 10.0 |
| w226 | 11.0 | 14.5 | 10.3 |
| w230 | 6.3 | 18.6 | 11.6 |

[M, samples of `guest-23..25` x frame time.] The same title code costs 8.7 to 19 ms. Load explains part, not all
(w226 ran at load 11-14). The samples are wall time, so preemption and memory stalls count.

Across 25 runs "title running on the path" is 11.4 to 21.1 ms and stays near 18 % of the path (14-25 %) [M]. A fixed
per-frame amount would not scale with frame length. Possible causes, none separated: cache and coherence pressure from
our threads, SMT and core contention, spin code booked as running, and the walk's apportioning (it splits a stretch's
CPU time between hooks and title by wall share, so blocked title time can be booked as running).

The measuring itself: sampled threads were stopped 5.5 % of the time [M], mostly seen as blocked time.

**Error bar.** Runs at 13 fps or more: 11.4-14.1 ms. The lower end is **unknown**.

**A work bound, also not proved.** Five job threads with about 9 ms of title code each need at least about 9 ms a
frame with perfect overlap, at the speed seen in the best runs [D; 3 of 5 threads sampled]. Against p17 that is 57x.
The largest part is descriptor copying through three dependent loads; prefetching or replacing that title function
would change the bound [A].

**Verdict: "at most 38x" is not proved.** What is measured: with today's overheads and unmodified title code, the best
runs hold 11-14 ms of title running on the path and about 9 ms of title work per job thread. 2.56 ms would need that
code 3.5x faster than ever seen plus free hooks [D].

## 3. Async compute

* The title's own compute queues: **about 0 ms**. With `VICTORY_ASYNC_COMPUTE=1` (w146) the compute lane carried
  about 1 submission and 0.0 ms of GPU work a frame, 0 % overlapped [M, `w136-w137-h3-2026-12-19.md`; ray tracing
  off]. w232 ran one lane (`xqueue.cross_waits` 0).
* Arithmetic ceiling if we found independent work ourselves: 18.9 ms (all graphics hidden under compute) [D]. Not
  reachable in practice: the two share shader cores, and the title records about 800 barriers a frame which we make
  full ones. How many separate independent work is not in the data.

## 4. 60 fps

Ranked by ms. CPU ms are of the 73.8 ms path, GPU ms of 59.5. Targets are [A] unless said. Cuts overlap and are not
additive with certainty.

| # | side | cut | ms | depends on | proof needed |
|---|---|---|---:|---|---|
| 1 | GPU | Per-dispatch latency of small kernels: root -> table -> view chain and tables in host memory | about 11 [D, 12-19 tail study] | cause not yet proved | one tail kernel timed with its tables and views in VRAM against live placement |
| 2 | CPU | `table_stamp` 11.2 -> 3 | 8 | branch `descriptor-stamp-structural-cuts` | same stamped bytes; critpath line |
| 3 | CPU | dispatch, set-pipeline and other record hooks 11.7 -> 4 | 8 | or move translation off the job threads (would also take 2 and 5) | stream equivalence; critpath |
| 4 | CPU | Title blocked 7.5 -> 1.5 (mmap lock, `lock.reg.remap`, page maps) | 6 | part is split by cause, most is not | critpath blocked time; `mmap queued` |
| 5 | CPU | `execute_indirect` 8.4 -> 2 | 6 | merged clamp work | critpath |
| 6 | GPU | Translation tax in ALU-bound kernels (guard code, image arms; legacy multiply is at its exact floor) | 1-5 | `shader-stats` on a device | ms/bind A/B |
| 7 | GPU | Buffers still in host memory (`banned`, `cooling`) | 0-8, unknown | attribution run | `placement-kernel` lines, then A/B |
| 8 | CPU | Submit hooks 5.6 -> 2 | 3.5 | queue ordering | critpath |
| 9 | GPU | Guard chain per pixel and vertex (depth prepass 3.9, G-buffer 5.8) | 2-4 | reach computed per draw | `shader-stats --graphics`; A/B |
| 10 | GPU | Register spills: shadow masks 4.5, raymarch gather 1.8 | 2-3 | keyed switches, a warm each | registers and ms/bind |
| 11 | GPU | Barriers and clamp dispatches (about 1,450 and 2,200 a frame) | 1-3.5 (G22: 2.4 us a barrier) | barrier census | `barrier_ask_*`, A/B |
| 12 | CPU | Title running: keep our threads off its cores and lines; descriptor-copy prefetch or patch | 2-4 | a per-title patch if patched | the measurement below |

The GPU wait on the path (9.0 ms) goes when the GPU rows do.

**Sums [D].** CPU rows: about 34 ms, leaving about 31 ms with no GPU wait (32 fps). Taking translation wholly off the
path gives about 25 ms (40 fps). GPU rows: about 25-27 ms, leaving 32-35 ms. So 16.7 ms needs more than this list on
both sides.

**Suspected, not proved:** the GPU can get under 16.7 ms, because a native-quality frame is 8-11 ms. The CPU is the
tighter side: it fits only if translation leaves the path and title time falls as the frame shortens.

**Ray tracing on is not costed at all.** No recorded run has it, the BVH builder is off by default, and traversal
is unfinished. Every figure above is without it.

## The measurement that settles it

**A null-recording load** (CPU; needs a diagnostic switch that does not exist): every record and submit hook returns
at once, fences complete at submit, everything else unchanged. Its frame time is the floor of the title plus the HLE
on this host. Under about 14 ms, 60 fps is possible on the CPU; over 16.7 ms it is not without changing title code.
Caveats: the picture is gone and GPU readbacks are zeros, so check draw and dispatch counts against a normal run.

For the GPU, without new code, first the true frame time:
`scripts/load w233-submit VICTORY_GPU_TIMESTAMPS=submit`, reading `perf steady` GPU ms/frame and
`perf queue GPU in submissions`.
