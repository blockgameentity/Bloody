# bvh_skinning kernels: what they cost, who reads them (2026-12-19, CPU only)

Front C. Evidence: `target/loop/w122-ab/0-hole_probe-0/report.txt` (8.0 fps, GPU 101.8 ms/frame), `w45-views`
(`[VIEWS]` of the kernels), console programs (`victory shader-info --disasm`), cached SPIR-V (`guard_census`).

## The kernels
| hash | name | native instr | SPIR-V instr (own / expanded) | DontInline calls | ms/frame (ms/bind) |
|---|---|---:|---|---:|---|
| 90ca9ea3 | PedBlendShapesSecMotionVelocity | 10308 | 64.7k / 91.5k | 211 (132 resolve, 150 reach) | 5.8 (11.8) |
| fbbc5d5f | PedVelocity | 7873 | 54.3k / 78.0k | 190 | 4.2 (4.2) |
| 4a386dc3 | PedBlendShapesVelocity | ~7.5k | 59.2k / 84.6k | 202 | 0.5 (2.1) |
| b5cb7235 | RigidVelocity | 1785 | 14.7k / 14.7k | 0 (inlined whole) | 2.2 (1.3) |
| 66061e8b | DefaultVelocity | ~1.8k | 16.6k / 16.6k | 0 | 1.7 (0.36) |

No loops (`loop calls 0`): straight-line code, one vertex per lane (32 threads/group). Each kernel stores three things
(console disasm): one `buffer_store_dwordx3` (skinned position, UAV `table1+0xe0`, stride 12, 37.7 MB at w45
`0xf0f2120000`) and two `buffer_store_format_xyzw` through the bindless heap (packed normal/tangent). Inputs are all
root-table SRVs in host memory (w45: 227-230 MB of views: 43 MB stride-48 vertex source, 182 MB stride-4 weights/deltas,
1-2 MB bone/instance tables), i.e. read over PCIe; the position UAV is a VRAM pool view in w45.

## Where the ms go (reasoned, not measured on a device)
- Work size is not it: 594-1597 groups (19-51k vertices) in 4-15 ms is 5-7 us per group for the Ped kernels against
  ~0.3 us per group for RigidVelocity (4138 groups, 1.3 ms). Per vertex the Ped kernels do 4.4x the console instructions
  but cost ~20x as much per group.
- What differs: the Rigid/Default kernels fit the `VICTORY_GUARD_INLINE=auto` byte cap and have every resolve/reach inlined;
  the Ped ones are over it and keep 190-211 real `DontInline` calls (guard census: 22 % of the expanded size), each a
  scheduling barrier for the 300-400 dependent host (PCIe) loads. Plausible: serial PCIe latency x call barriers. Not proven.
- `VICTORY_GUARD_INLINE_BUDGET=100` would inline all three Ped kernels (expanded 78-92k instructions <= 100k).

## Do the raster paths read the output? (data flow)
- Raster skinning is `ped_skinning_cs:CS_PedStandardSkinning_*` (d296ec86, 68 dispatches in w45; output = 32-byte header +
  positions, read by `MS_VS_PedTransformPreSkinD` in the G-buffer, `skin_alloc.rs`) and the skinning inside the mesh programs
  (`MSNC_VS_TransformSkinD`). Screen velocity is written by `PS_VelocityFill`/`CS_CombineVelocityTextures` (docs/vodka-rules.md).
- The bvh_skinning outputs go to `BuildRaytracingAccelerationStructure` (vodka's changelog: "geometry decoding, builds and
  copies"). `scripts/range_consumers.py` over w45: NO CONSUMER among 5 other programs, but that dump holds views for only 5.
  No `all-named` dump and no `.vcap` exists, so a whole-frame proof is not possible on the CPU.
- Therefore the skip is a default with a run-time safety net instead of a proof: `bvh_audit.rs`.

## Change
`VICTORY_SKIP_BVH_SKINNING` = `auto` (default), `1` = always, `0` = old (kernels run). `auto` drops the kernels with ray
tracing off until a census frame sees a non-bvh dispatch or sampled draw whose views overlap a range a bvh_skinning dispatch
wrote (the views of a dropped dispatch are still resolved), then runs them again. `VICTORY_BVH_AUDIT=1` audits with the
kernels running. Counters `bvh_audit.*`, log lines `bvh-audit|consumer ...`. Net off when `VICTORY_PLACEMENT_STATS=0`.
Gaps: IA vertex/index buffers, `CopyBufferRegion` sources, the heap-bound typed UAVs.

## GPU runner (one load each, scripts/gpu, windowed; no warm needed for the first two, runtime switches)
Sides (`--ab-live`): `plain` (auto: skipped) | `VICTORY_SKIP_BVH_SKINNING=0;VICTORY_BVH_AUDIT=1` (kernels run, audit sees real data)
| `VICTORY_SKIP_BVH_SKINNING=0;VICTORY_GUARD_INLINE_BUDGET=100` (keyed: needs `--ab-warm-only`; tests the inlining theory).
Read: plain = `bvh_audit.consumed` 0 and `bvh_audit.producer_dispatches` > 0 (else the audit saw nothing), GPU ms/frame -10..-14,
`--dump-at` pictures of peds/props unchanged vs side 2. Side 2 must show `bvh_audit.consumer_*` = 0 (the proof).
Side 3 vs side 2: per-bind ms of 90ca9ea3/fbbc5d5f; if it does not drop the inlining theory is dead.
