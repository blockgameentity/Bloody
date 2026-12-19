# Occupancy of the top-40 compute kernels (w88-plain-ts, 2026-12-19)

Static table from `occupancy_table` (crates/victory-shaders/examples): console program from shaders.rpf, cached SPIR-V of
spirv-6e16c59cb15f0c2d-w32, dispatch kinds from target/loop/w47-diag/frame-dump.txt (one frame: `disp` = dispatches, `Ni` = indirect).
Fold columns are what `wg_fold` decides at 64 threads with `VICTORY_WG_FOLD_MAX_KIB=100000` (no size cap): direct, indirect,
subgroup (`VICTORY_WG_FOLD_SUBGROUP=1`, subgroup 32). ms/fr is w88-plain-ts `perf gpu`. `estLive` is a crude SSA-liveness count, NOT registers.

```
hash              ms/fr name                                         wave     group ldsHdr  ldsSpv  vgpr estLive fold direct    fold indirect  fold subgroup       KiB  disp subgroup ops / barriers / atomics
eed314cee7b7ecba  16.49 indirect_light_probes:CS_Primary_GatherCopy    32     8x4x1      0       0    32      42 k=2            k=2            k=2                  59  1/1i - / 0 / 2 builtins [41]
7de70a3e90f83bf1  15.54 indirect_diffuse_lighting:CS_ScreenProbes_Tr   32    32x1x1   2048    2052    71     626 workgroup mem  workgroup mem  workgroup mem       505  1/1i ballotx6,shufflex5,shuffleXorx2 / 0 / 16 builtins [41]
2f302729c5fe20e4   8.12 GpuParticleUpdate:CS_UpdateParticles           64    64x1x1    512    1028    72     192 workgroup alr  workgroup alr  workgroup alr      1282 74/74i ballotx5,shufflex21,shuffleXorx14 / 21 / 9 builtins [41]
b5cb7235fd7c0d20   7.58 bvh_skinning:CSComputeSkinningRigidVelocity    32    32x1x1      0       0    70     196 a subgroup op  a subgroup op  k=2                 248  3/0i broadcastFirstx17 / 0 / 4 builtins [41]
151fe94a551b2bbe   6.17 indirect_diffuse_lighting:CS_ScreenProbes_Ev   32    32x1x1      0       0    44     127 k=2            k=2            k=2                  95  1/0i - / 0 / 4 builtins [41]
d296ec86f929151f   5.14 ped_skinning_cs:CS_PedStandardSkinning_0       32    32x1x1      0       0    48     110 k=2            k=2            k=2                 296 114/0i - / 0 / 0 builtins [41]
fbbc5d5f246a65de   4.79 bvh_skinning:CSComputeSkinningPedVelocity      32    32x1x1      0       0    65     408 a subgroup op  a subgroup op  k=2                1085  2/0i broadcastFirstx59 / 0 / 26 builtins [41]
88fdebeea29ef943   4.78 GpuParticleUpdate:CS_DrawBatch                 64    64x1x1    512    1028    65     135 workgroup alr  workgroup alr  workgroup alr       400 74/74i ballotx2 / 6 / 2 builtins [41]
fa264909039d99a6   4.78 deferred_tiled:CS_ComputeDerivedLightCluster   64    64x1x1      0       0     5      21 workgroup alr  workgroup alr  workgroup alr        24  1/0i - / 0 / 2 builtins [41]
8e2d50089bcc03b5   4.50 scattering_transmittance_system:CS_Reconstru   32     8x8x1   2048    2060    89     362 workgroup alr  workgroup alr  workgroup alr       421  1/1i broadcastFirstx4 / 2 / 2 builtins [41]
66061e8b81ad4c12   4.03 bvh_skinning:CSComputeSkinningDefaultVelocit   32    32x1x1      0       0    67     204 a subgroup op  a subgroup op  k=2                 287 23/0i broadcastFirstx18 / 0 / 8 builtins [41]
4105abc0ddf4ac32   3.51 smh_sim_3:CS_SolvePerVertConstraint            64    64x1x1      0     512    65     143 workgroup alr  workgroup alr  workgroup alr       280  5/0i ballotx3,shufflex2 / 3 / 0 builtins [41]
90ca9ea3ce73db9d   3.20 bvh_skinning:CSComputeSkinningPedBlendShapes   32    32x1x1      0       0    77     494 a subgroup op  a subgroup op  k=2                1299  1/0i broadcastFirstx77,ballotx6 / 0 / 26 builtins [41]
7428c92024b0f938   2.86 GpuParticleCollision:CS_CollisionRaytraced     64    64x1x1   4096    4612    85     444 workgroup alr  workgroup alr  workgroup alr       485 58/58i broadcastFirstx30,ballotx3 / 3 / 2 builtins [41]
b2c93c42aec7b260   2.57 shadowmask:CS_GenerateShadowMasks_Checkerboa   32     4x8x1    512     516    87     412 workgroup mem  workgroup mem  workgroup mem       819  1/0i broadcastFirstx4,ballotx87,shufflex63,shuffleXorx22 / 0 / 4 builtins [41]
f5ee6f5f09a0dc08   2.38 indirect_light_probes:CS_Primary_GatherVBuff   32     8x4x1   2048    2052    72    1143 workgroup mem  workgroup mem  workgroup mem       895  1/1i broadcastFirstx34,ballotx1,reducex1 / 0 / 13 builtins [41]
4411bf2b1c8762c9   2.22 smh_sim_3:CS_WavePerSplineConstraint_32        32    32x1x1      0       0    48     110 a subgroup op  a subgroup op  k=2                  53  5/0i shufflex26 / 0 / 0 builtins [41]
f2a28c4c3a4cbe6f   2.21 indirect_diffuse_lighting:CS_ScreenProbes_Ra   32     8x8x1    512     524    48     345 workgroup alr  workgroup alr  workgroup alr       272  1/0i broadcastFirstx7 / 2 / 10 builtins [41]
8a807bf7cf216f60   1.98 tiled_lighting:CS_GenerateMaterialMasks        64    64x1x1      0     512    71     162 workgroup alr  workgroup alr  workgroup alr       241  1/0i ballotx3,shuffleXorx4 / 4 / 0 builtins [41]
4a386dc3e85cd427   1.79 bvh_skinning:CSComputeSkinningPedBlendShapes   32    32x1x1      0       0    67     483 a subgroup op  a subgroup op  k=2                1178  1/0i broadcastFirstx77,ballotx6 / 0 / 26 builtins [41]
76222acdb93f0d2f   1.78 smh_gen_385:CS_InterpolateStrands              32    32x1x1      0       0   128     239 k=2            k=2            k=2                 315 10/0i - / 0 / 0 builtins [41]
30c0886eacc6b1a1   1.57 scattering_transmittance_system:CS_Gather_Cl   32     8x4x1      0       0   141     294 k=2            k=2            k=2                 385  1/1i - / 0 / 0 builtins [41]
1272562a74595d7d   1.30 compute_graph_ops:CS_ZeroOperation             64    64x1x1      0       0     3      21 workgroup alr  workgroup alr  workgroup alr        15 102/0i - / 0 / 2 builtins [41]
e93df6716fe499af   1.28 scattering_transmittance_system:CS_GatherRay   32     8x4x1      0       0   112     404 a subgroup op  a subgroup op  a subgroup op       735  1/1i broadcastFirstx3,reducex7 / 0 / 0 builtins [41]
52ca6a87d5b59d67   1.21 indirect_light_probes:CS_Primary_RegisterAll   64     4x4x4      0     512    22      46 workgroup alr  workgroup alr  workgroup alr        48  1/0i ballotx9,shufflex9,reducex1 / 13 / 3 builtins [41]
0c9f3d9ebbfdbfb6   1.19 shadowmask:CS_GenerateShadowMasks_HairOnly     64     8x8x1    512    1028    74     403 workgroup alr  workgroup alr  workgroup alr       866  1/0i ballotx76,shufflex47,shuffleXorx17 / 97 / 4 builtins [41]
19f092b5c239b260   1.10 indirect_diffuse_lighting:CS_ScreenProbes_Ac   32    32x1x1    512     516    49    2738 workgroup mem  workgroup mem  workgroup mem      8154     - broadcastFirstx48,shufflex5 / 0 / 19 builtins [41]
44f784901bf473c5   1.08 compute_graph_ops:CS_GatherOperation           64    64x1x1      0       0    16      92 workgroup alr  workgroup alr  workgroup alr       112  4/0i - / 0 / 4 builtins [41]
8df13f178f238e11   0.98 ped_skinning_cs:CS_PedStandardSkinning_9       32    32x1x1      0       0    78     239 k=2            k=2            k=2                1038  9/0i - / 0 / 0 builtins [41]
42f6cfdfc6e90dc0   0.96 smh_modify:CS_InterpolateStrandStyle           64    64x1x1      0     512    27      61 workgroup alr  workgroup alr  workgroup alr        57 33/0i ballotx3,shufflex1 / 4 / 0 builtins [41]
82bcf49ea3b36393   0.90 bvh_skinning:CSComputeSkinningSlodPed          32    32x1x1      0       0    50     167 a subgroup op  a subgroup op  k=2                 193 26/0i broadcastFirstx15 / 0 / 4 builtins [41]
aae719f5892b1ff9   0.88 smh_sim_0:CS_CachePrevPosition                 64    64x1x1      0       0     4      11 workgroup alr  workgroup alr  workgroup alr        11 15/0i - / 0 / 0 builtins [41]
ffdf73bddb63bc03   0.86 indirect_diffuse_lighting:CS_ScreenProbes_In   32     8x8x1   3072    3084    51     335 workgroup alr  workgroup alr  workgroup alr       322  1/0i broadcastFirstx8,shufflex84 / 2 / 13 builtins [41]
b142316da07bf40a   0.84 compute_graph_ops:CS_MatMulAlignedOperation    64   16x16x1  16384   16388    64     211 workgroup alr  workgroup alr  workgroup alr       219     - - / 4 / 2 builtins [41]
120d128596b86238   0.83 ped_skinning_cs:CS_PedStandardSkinning_8       32    32x1x1      0       0    64     228 k=2            k=2            k=2                1183 17/0i - / 0 / 0 builtins [41]
a6e9e407473e7d9f   0.78 ped_skinning_cs:CS_PedStandardSkinning_1       32    32x1x1      0       0    55     134 k=2            k=2            k=2                 444 71/0i - / 0 / 0 builtins [41]
b1d22af099700d48   6.55 cascadeshadows_rendering:CS_ShadowRenderTile   64    8x16x1      0    1024    72     194 workgroup alr  workgroup alr  workgroup alr      1648     - ballotx31,shufflex28,shuffleXorx4 / 37 / 2 builtins [41]
```

## What the table says

- **LDS is exact everywhere in the top 40.** No kernel declares 64 KiB: `ldsSpv` equals the console header (+4 B) or is the
  exact plan's exchange slots (header 0, SPIR-V 512 / 1024 B on wave64 `[64,1,1]` and `[8,16,1]`/`[8,8,1]` programs).
  Nothing to fix there (`VICTORY_LDS_EXACT` default holds).
- **Console wave64 kernels are already whole host workgroups** (`[64,1,1]`: UpdateParticles, DrawBatch, CollisionRaytraced,
  SolvePerVertConstraint, ComputeDerivedLightClusters, GenerateMaterialMasks): two warps, nothing to fold.
- **32-thread groups are the occupancy problem.** An Ada SM holds at most 24 resident blocks, so a `[32,1,1]` or `[8,4,1]`
  kernel peaks at 24 of 48 warps (Pascal: 32 of 64). Folded to 64 threads the block limit stops binding. Whether the kernel is
  *register*-bound instead is the SASS question: 65536 / (32 x regs) < 24 warps when regs > 85, and then the fold buys nothing.
  Console VGPR counts (`vgpr`) are 44-78 for the skinning family, 141 for `Gather_Classified_2`, 128 for `InterpolateStrands`.
- **Already folded (direct), default on:** PedStandardSkinning_0/1/8/9 (6.2 ms in the list), ScreenProbes_EvaluateRayRequests,
  InterpolateStrands. `142` pipelines folded in w88, `38,655` folded dispatches, `9,321` indirect dispatches left unfolded.
- **Not folded and why (ms from w88):**
  - *a subgroup operation* - the bvh_skinning velocity kernels and `smh_sim_3:CS_WavePerSplineConstraint_32` (RigidVelocity 7.6,
    PedVelocity 4.8, DefaultVelocity 4.0, PedBlendShapes 3.2 + 1.8, WavePerSpline 2.2, SlodPed 0.9 = **24.5 ms**): all
    `[32,1,1]` with `broadcastFirst`/`shuffle` on the 32-lane subgroup. New `fold_subgroup` (below) folds them.
  - *module too large* (cap 512 KiB) - PedVelocity 1085 KiB, PedBlendShapes 1.2-1.3 MiB, PedStandardSkinning_8/9, GatherVBuffer,
    GatherRaymarchedLocalLights, shadow masks: 89 pipelines / 63 ms in the whole book. `VICTORY_WG_FOLD_MAX_KIB` lifts the cap.
  - *workgroup memory* - TraceRays (the #2 kernel, `[32,1,1]`, 2 KiB LDS + 6 ballots, 16 atomics), GatherVBuffer,
    shadow masks, ActivateRays. Folding needs a per-slice LDS partition and barrier uniformity across the folded groups
    (a barrier inside a loop whose trip count differs per group would hang): not attempted, see "Not done".
  - *workgroup already wide* - 8x8, 16x16, 4x4x4 groups.
- **Indirect dispatch.** In the frame dump the indirect ones are GatherCopy (`[8,4,1]`, 16.5 ms), TraceRays, UpdateParticles/DrawBatch/
  CollisionRaytraced (`[64,1,1]`, 0-2 groups each: not an occupancy problem, a launch of 1-2 blocks), ReconstructRaymarch (`[8,8,1]`),
  Gather_Classified_2 (`[8,4,1]`), GatherVBuffer, GatherRaymarchedLocalLights. Foldable among them: **GatherCopy and
  Gather_Classified_2** only. `VICTORY_WG_FOLD_INDIRECT` already exists (opt-in, runtime): the folded pipeline keeps the GPU-written
  grid and every surplus group exits at its first instruction (X groups of 64 threads, X/2 do work); no argument rewrite is
  needed, and a rewrite would need the original X on the GPU to mask the tail anyway.

## What was added (all runtime switches, no translator key, no re-warm of the base pipelines)

| switch | default | effect |
|---|---|---|
| `VICTORY_WG_FOLD_SUBGROUP=1` | off | `wg_fold::fold_subgroup`: `[n x 32,1,1]` modules with `Scope Subgroup` ops, `SubgroupLocalInvocationId`, `SubgroupSize` fold (device subgroup width must divide local x). Refuses `SubgroupId`, `NumSubgroups`, `LocalInvocationIndex`, Workgroup-scope group ops, barriers, LDS. |
| `VICTORY_WG_FOLD_MAX_KIB=<n>` | 512 | size cap of a module that gets a folded sibling (second compile). |
| `VICTORY_WG_FOLD_INDIRECT=1\|<hash prefixes>` | off (existing) | indirect dispatches use the folded sibling with the GPU-written grid; surplus groups exit. |

Defaults stay off: nothing here is measured on the GPU yet. Both new switches are in `warm_auto::PIPELINE_VARS` and, when on, in the
warm-index key of a foldable module (`warm_index::key`), so `scripts/warmd`/`--ab-live` warms build the siblings.
The sibling's driver statistics are logged as `shader stats ... wgfold-k<K>-<direct|indirect>:<hash>` next to the base's `compute:<hash>` line.

## CPU proof

- `cargo nextest run -p victory-vulkan wg_fold`: 13 tests (rewrite rules, scope/shape of the subgroup fold, size cap).
- `tests_wg_fold_subgroup.rs` (no archive): a hand-built module doing `ShuffleXor 1`, `BroadcastFirst`, `SubgroupLocalInvocationId` and a
  store per invocation; K=2 groups of 32 vs one folded group of 64 (two host subgroups), grids 1/2/5/7/11 (tails), **every stored byte
  equal, 128 B per group, values pinned to the hand-computed ones**; a Workgroup-scope op is refused.
- `ARCHDIFF_FOLD_MODE=direct|indirect|subgroup|subgroup-indirect` (+ `ARCHDIFF_FOLD_FILTER=<name part> ARCHDIFF_FOLD_LIMIT=n`) on
  `tests_wg_fold` against the real archive, `cargo nextest run -p victory-spirv-emit wg_fold --run-ignored all --no-capture`:
  - direct (b13 defaults): identical, as before.
  - **indirect**: `eed314ce` GatherCopy (4,057-8,905 stores per grid), `30c0886e`, `151fe94a`: identical on grids 5/11/(7x3)/(5x2x2).
  - subgroup: `b5cb7235`, `66061e8b`, `82bcf49e`, `4411bf2b` fold (k=2), validate with spirv-val and run on the simulator
    identical, **but random memory reaches no store in them (0 stores; also all 24 `smh_sim_*` kernels)**: that is a rewrite/validity
    check, the equivalence evidence is the synthetic module above.

## Runner commands (GPU; nothing was run on the GPU here)

SASS registers of the top kernels, base and folded siblings (one plain-ish load, `scripts/gpu`, `--max-rss 20480`, as the w88 command
plus these):

```sh
VICTORY_SHADER_STATS=1 VICTORY_GPL=0 VICTORY_GPU_TIMESTAMPS=1 \
VICTORY_WG_FOLD_SUBGROUP=1 VICTORY_WG_FOLD_MAX_KIB=2048 VICTORY_WG_FOLD_INDIRECT=eed314ce,30c0886e \
  scripts/gpu ./target/release/victory-soak <w88 flags> --out target/loop/occ-sass -- ./target/release/victory run <title.exe> --execute
rg "shader stats" target/loop/occ-sass/run-*.log | rg "compute:(eed314ce|7de70a3e|b5cb7235|66061e8b|4411bf2b|fbbc5d5f|90ca9ea3|d296ec86|151fe94a)|wgfold-"
```

A rule of thumb for reading it: the fold can only help when the base has `regs` <= ~85 on Ada (block limit 24 binds before the register file
at 65536 / (32 x regs) >= 24 warps); above that leave it off for that kernel.

Live A/B (after one run of each side so the siblings are in the pipeline cache; the report's top-40 delta names each hash):

```sh
scripts/gpu ./target/release/victory-soak <w88 flags> --out target/loop/occ-ab --ab-live \
 'plain,VICTORY_WG_FOLD_SUBGROUP=1,VICTORY_WG_FOLD_SUBGROUP=1;VICTORY_WG_FOLD_MAX_KIB=2048,VICTORY_WG_FOLD_INDIRECT=eed314ce,30c0886e' \
 -- ./target/release/victory run <title.exe> --execute
```

Expected, honestly: the subgroup set is 24.5 ms of the top-40 (14.7 ms within the default cap: `b5cb7235`, `66061e8b`, `4411bf2b`,
`82bcf49e`; 9.8 ms need `VICTORY_WG_FOLD_MAX_KIB`: `fbbc5d5f`, `90ca9ea3`, `4a386dc3`) and the cap alone frees 1.8 ms more (`PedStandardSkinning_8/9`).
A fold changes the time only by the share that was occupancy-bound, so 10-30 % of those 26 ms is **2.6-8 ms/frame (1-4 % of 207 ms)**, and
nothing if the SASS says they are register-bound. The indirect fold is under 1 ms (GatherCopy is PCIe-bound, see the placement notes).

## Not done

- LDS kernels (`TraceRays` 15.5 ms, GatherVBuffer, shadow masks): folding needs each folded slice to get its own copy of every `Workgroup`
  variable (array of K, index by the slice) and **barriers that every folded group reaches the same number of times**; a barrier in a
  loop with a group-dependent trip count would hang the GPU (Xid 109), so it needs a uniformity proof first.
- Rewriting indirect arguments to `ceil(X/K)`: the guard needs the original X to mask the tail, which a divided record no longer holds.
- Pascal (GTX 1060, block limit 32, 2048 threads/SM): the 64-thread fold already fills it; wave 64 hosts (Deck) refuse the subgroup fold
  (`local x % 64 != 0`).
