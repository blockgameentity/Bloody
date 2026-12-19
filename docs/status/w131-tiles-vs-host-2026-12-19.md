# w131: did promoted VRAM tiles make the kernels slower? (2026-12-19, CPU-only read of `target/loop/w131-ab`)

Question: side 2 (`VICTORY_HOLE_PROBE=1`, agent A's texture switches) cut host PCIe from 410/230 to 44/25 MB/frame but
GPU ms/frame rose 96 -> 132, `eed314ce` (`CS_Primary_GatherCopy`) 6.8 -> 27.5 ms/bind, others +30-310 %.
**Answer from the data: the evidence does not show a tile effect. Three things explain the table, none of them sparse
binding.** No GPU run was made; the one thing the logs cannot settle is covered by the new gate G19 (below).

## 1. Both sides ran tiles; side 2 did not change GatherCopy's placement

`overrides` of every side, plain included: `VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1`. Side 0 is not "host
memory", it is tiles with fewer pages promoted. `VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce` logs a view whenever its
class changes. GatherCopy has a ping-pong pair of 6 MiB R8 UAVs (read one frame, written the next):

| buffer | side 0 | side 1 | side 2 | side 4 | side 5 |
|---|---|---|---|---|---|
| `0x7379940000` (aligned) | tile | tile | tile | tile | host first, tile from 18:01:08 |
| `0x73760bdf00` (page offset `0xdf00`) | host (cooling, then `unpromoted_other` from 17:54:09) | host | host (cooling) | host | host |

The skewed buffer is in host RAM **in every side, all run** (its first page, `0x73760b0000`, is shared with CPU-written
memory: the known seam case; `VICTORY_VRAM_TILES_SEAM_WT` / `VICTORY_VRAM_SHADOW` are the fixes and are off). Whatever the
hole probe does, it did not touch the one view that costs. Half of GatherCopy's dispatches write that host buffer, half read it.

## 2. The A/B cannot see a 30 % GPU difference on this machine

Load was 15-32 (other builds), every side CPU-bound. Same-config and CPU-only pairs, `ab-live.txt` "equal work" lines
(sum of the shared top-list pipelines vs side 0):

| side | what differs from side 0 | shared pipelines ms/frame |
|---|---|---|
| 5 plain | nothing | +8.4 % (16 of 32 moved > 15 % per bind) |
| 4 `SLOT_WITNESS=0` | a **CPU** stamping switch | **+32.7 %** (20 of 35 moved > 15 %) |
| 1 BVH skip off | | +13.6 % |
| 2 hole probe | promotion policy | +60.6 % |

Per kernel the CPU-only side 4 reproduces most of side 2's "slowdown": ScreenProbes_RadianceSpatialFilter +65 % (side 2
+45 %), RayBinning +44 % (+69 %), shadowmask +16 % (+85 %), VS_TiledLighting+TL_PS +25 % (+130 %), GatherCopy 11.7 ms
(27.5). Per-bind time is also not stable inside one run: 5 s windows of `GPU time by pipeline` (script: group the
`GPU time by pipeline` blocks of `run-*.log` by window), GatherCopy ms/dispatch:

| side | windows (ms/dispatch) |
|---|---|
| 0 plain | 9.1, 1.5, 1.9, 11.8, **19.4**, 2.3, 4.2, **17.3** |
| 5 plain | 2.8, 11.2, **29.4**, 8.7 |
| 2 hole probe | 9.4, **30.0, 36.0, 36.6**, 13.1 |

`fa264909` (the other tile-sensitive kernel, its UAV never leaves the host) reads 3.9-4.7 ms/dispatch in every window of
every side, so the card's clock is not what moves GatherCopy; its own window-to-window swing (2 -> 36 ms, with 12-50
dispatches per window) is workload (indirect group count, which of the two parities the census sees) and the placement of
the skewed buffer. The window means of side 2 sit at the top of the plain sides' range, not outside it.

## 3. Candidates, quantified

| | verdict | evidence |
|---|---|---|
| (a) sparse 64 KiB page-table / TLB cost | **cannot be told from the logs; gate G19 measures it.** Argument against it being 4x: the live kernel touches ~16 MiB = 256 pages (any TLB holds that), and the gates measured 0.007 ms in VRAM against 27 ms host; 64 KiB pages would have to cost 1000x. | G19 |
| (b) tile copies / `vkQueueBindSparse` serialising against the graphics queue | **not inside the timed interval.** `timestamps.rs` marks are per command buffer (`ALL_COMMANDS`); binds, readbacks and tile copies are separate submissions/bind calls between them. They show as GPU idle (queue anatomy: "driver latency" 3.7 -> 13.5 ms/frame in side 2), not as kernel ms. Side 2 did 2.5x the bind calls (6,931 vs 2,760, 154,812 vs 66,947 tile binds). | `counters-*.json` `sparse.*`, `perf queue anatomy` |
| (c) demote / re-promote churn | **real but a CPU/idle cost.** `vram_tiles.demoted` 29.8k (side 2) vs 10.4k / 8.7k (plain), readback 23.9k vs 29.0k / 11.8k tiles. A readback is its own submission; it does not run inside a dispatch's interval. | counters |
| (d) GPU clocks | **not measured in w131** (no sample was taken). `fa264909` constant to 5 % says the clock did not step. New: `footprint     GPU clocks` line (below). | |
| (e) different guard / resolve path for tile views | **no.** The SPIR-V is keyed by the translator only; a tile address and a host address are both 64-bit BDA values through the same `ptr_check` / view resolution (placement is chosen at record time in `stamp_device_address`). | `vram_tiles_coherent.rs` header |

What *is* different from G14/G16 and not yet measured: those gates read the source from VRAM. In every w131 side one of the
two 6 MiB UAVs is a host buffer that GatherCopy **reads** with 6 one-byte loads per lane (2.1 M non-posted PCIe reads per
dispatch of 11,168 groups). G19's `*<-hostsrc` cases time exactly that.

## 4. Changes (all CPU-proved)

| | |
|---|---|
| `crates/victory-vulkan/src/gates/g19_sparse_scatter.rs` (new, opt-in `VICTORY_GATES=G19`) | the G16 `u8x6` GatherCopy kernel over host / dedicated VRAM / sparse-window tiles (contiguous, one tile per slab, bound 256 GiB into the window, `0xdf00` skew) and over a host-memory source. Two passes in opposite order. Prints ms per case and the ratio to `vram`; verdict says whether tiles are within 1.5x of a dedicated allocation. Unit tests: tile plan (distinct slabs/slots, skew needs one tile more). |
| `crates/victory-harness/src/gpu_clocks.rs` + `vram_proc.rs` + `footprint.rs` + `soak_run.rs` | the 1 Hz VRAM sampler thread asks `nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks.mem,pstate,utilization.gpu` every other tick (the same 10 s-deadline helper, halted with the sampler on card trouble). `report.txt`: `footprint     GPU clocks (nvidia-smi, every 2 s): SM <median> MHz median, <min> min, N of M samples below 80 % of max ... · busy samples (>= 30 % util): ... · pstates ...`. `SOAK_GPU_CLOCKS=0` turns it off (default on: one more ~36 ms spawn per 2 s on the sampler thread). Two sides whose busy-sample medians differ by > 10 % measured the clock. |

## 5. Commands for the GPU runner

```sh
# 1. the gate (one GPU job, ~1 min; needs glslangValidator, which scripts/shell has)
scripts/gpu env VICTORY_GATES=G19 cargo nextest run -p victory-vulkan g19_sparse_scatter --no-capture
#    read the `G19 sparse-window scatter` table and the `GATE G19 PASS/FAIL` line. VICTORY_G19_GROUPS=2000 for a short run.
# 2. next live A/B of tile policies: same flags as w131 side 0/2, and read, per side,
#    `footprint     GPU clocks` and the GatherCopy `placement-kernel|` lines (state changes of 0x73760bdf00).
```

How to read G19:
- `tiles-contig/scatter/far/skew` within 1.5x of `vram` -> sparse tiles are not the cost; the 27 ms regime is the host
  view (`host`, `*<-hostsrc` rows are 100x `vram`). Fix = get the skewed buffer into VRAM: `VICTORY_VRAM_TILES_SEAM_WT=1`
  (w103 stalled on it; the bounded-retry fix `67e251dd` is CPU-proved only, one live A/B wanted) or `VICTORY_VRAM_SHADOW=1` (w131 side 3 exited non-zero before the
  world). Expected: GatherCopy 6.8-27 ms -> ~1-2 ms/bind = **5-25 ms/frame**.
- a tile case > 1.5x `vram` -> a hot GPU-written buffer should get its own dedicated VRAM allocation (the design change the
  gate would justify); the ratio gives the size of the prize.
