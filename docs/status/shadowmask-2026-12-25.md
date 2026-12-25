# Shadow-mask compute cost: three keyed general passes (2026-12-25, CPU only)

Targets: `b2c93c42aec7b260` `CS_GenerateShadowMasks_Checkerboard_NoHair` (4.17 ms/frame in w247, 6,177 native insts, 168 regs in plain / 128 regs +11% SASS with `LICM_VARS=1`) and `0c9f3d9ebbfdbfb6` `CS_GenerateShadowMasks_HairOnly` (1.37 ms/frame in w247, 5,608 native insts, 168 regs).

## Native vs translated classification & ruled-out items

- Native RDNA2 (`shader-info --disasm`): `b2c` 6,441 lines (95 `image_sample`, 19 `image_load`, 7 `image_store`, 0 `image_get_resinfo`, 0 `s_barrier`, 4 early-outs to `s_endpgm`); `0c9f` 5,871 lines (73 `image_sample`, 18 `image_load`, 3 `image_store`, 0 `image_get_resinfo`, 0 `s_barrier`, 4 early-outs).
- Base SPIR-V (`ab2`): `b2c` 30,564 lines (190 `ImageSample*` = 2× alias arms, 90 `ImageQuerySizeLod`, 10 `ImageQueryLevels`, 2,899 `Select`, 2,872 `ExtInst`, 1,158 `Bitcast`, 841 `BranchConditional`, 423 global loads, 21 `UDiv`, 0 barriers, 2 `Workgroup` ACs); `0c9f` 35,567 lines (146 `ImageSample*`, 59 `ImageQuerySizeLod`, 11 `ImageQueryLevels`, 2,785 `Select`, 2,780 `ExtInst`, 1,274 `Bitcast`, 1,140 `BranchConditional`, 430 global loads, 23 `UDiv`, 96 barriers, 172 `Workgroup` ACs, 3,453 `Load` / 2,395 `Store`).
- Ruled out (do not repeat): 16-bit types (0 native f16/i16/u16/`_pk_` arithmetic ops; only 3 `v_cvt_f32_f16`), early-out flattening (4 native early-outs already emit `OpBranchConditional -> OpReturn`), legacy multiply (driver yields no `FMUL.DNZ`), `COMPARE_MASK` / `PCF_SHARED_TAIL` (already on), `VICTORY_LICM_VARS=1` (shadowmasks stay plain under `auto`).

## New keyed switches (all default off, `=0` rollback, all require a warm)

Registered in both `crates/victory-shaders/src/emitter.rs` (`KEYED`) and `crates/victory-shaders/src/fast_cache.rs` (`PROBE_VARS`).

1. **`VICTORY_LANE_UNIFORM=1`** (`crates/victory-spirv-emit/src/emitter/lane_uniform.rs`, hooks in `lane_batch.rs`, `post_licm.rs`): proves 32-lane disjoint shuffle/permlane tree reductions subgroup-uniform for `lane_batch`, and runs `lane_batch` before `reg_opt` (which otherwise forwarded `xphase` stores). Caveat: `NMin`/`NMax` `-0.0`/`+0.0` matches `OpGroupNonUniformFMin/FMax`; `FAdd` excluded (non-associative).
2. **`VICTORY_IMAGE_QUERY_NESTED=1`** (`crates/victory-spirv-emit/src/emitter/image_query_nested.rs`, hook in `image_query_cse.rs`): nested-guard sibling CSE up to depth 4 (e.g. `if (!hw) { if (is_array) ... }`), emitting `OpPhi` chains with `OpConstantNull` on untaken edges so no hardware-path work is added and `VUID-07752` holds.
3. **`VICTORY_INLOOP_RESOLVE_LCA=1`** (`crates/victory-spirv-emit/src/emitter/inloop_lca.rs`, hook in `post_licm.rs` before `inline_loops::apply`): in-loop per-cluster dedup/hoist of `roles.speculable` calls grouped strictly by `(enclosing_loop, return_ty, callee, structural_arg_classes)`. Never hoists across a loop header (preserves `licm_budget`); handles `OpMemberDecorate NonWritable` and plain/`Aligned` loads only; clones small (`<=16` op) pure/invariant-load argument chains at `lca`.

## Static A/B (`ab2`, `target/release/victory` + `scripts/kernel-static`, all `spirv-val=OK`)

| Config | Shader | Lines | `QSizeLod` | Barriers | `UDiv` | Global loads | Peak dw | Loop#0 lines |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | `b2c93c42` | 30,564 | 90 | 0 | 21 | 423 | 260 | 23,996 |
| `lane_uniform` | `b2c93c42` | 30,564 | 90 | 0 | 21 | 423 | 260 | 23,996 |
| `iq_nested` | `b2c93c42` | 30,437 | **42 (-48)** | 0 | 21 | 423 | 261 | 23,868 |
| `inloop_lca` | `b2c93c42` | 30,117 | 90 | 0 | **18 (-3)** | **403 (-20)** | 260 | 23,549 |
| `all3` | `b2c93c42` | **29,990 (-574)** | **42 (-48)** | 0 | **18 (-3)** | **403 (-20)** | 261 | **23,421 (-575)** |
| `base` | `0c9f3d9e` | 35,567 | 59 | 96 | 23 | 430 | 260 | 29,457 |
| `lane_uniform` | `0c9f3d9e` | 35,542 | 59 | **82 (-14)** | 23 | 430 | 260 | 29,431 |
| `iq_nested` | `0c9f3d9e` | 35,536 | **43 (-16)** | 96 | 23 | 430 | 260 | 29,425 |
| `inloop_lca` | `0c9f3d9e` | 34,992 | 59 | 96 | **19 (-4)** | **405 (-25)** | **252 (-8)** | 28,882 |
| `all3` | `0c9f3d9e` | **34,946 (-621)** | **43 (-16)** | **82 (-14)** | **19 (-4)** | **405 (-25)** | **252 (-8)** | **28,834 (-623)** |

(Both shadowmasks keep live-in counts unchanged: `b2c` 109 dw / 95 values, `0c9f` 105 dw / 91 values. `ab2` also had `b2c` 28→24 and `0c9f` 30→25 `resolve_table_bounds_root` sites before inlining.)

## Archive reach (3,083 cached hot modules; 1,141 compute)

- `VICTORY_IMAGE_QUERY_NESTED`: **1,550** candidate modules (**597** compute) with ≥2 `ImageQuerySizeLod`/`Levels`. Live fires (4/5 present in `shaders.rpf`): `b2c93c42` 90→42, `0c9f3d9e` 59→43, `e532da7903e15833` 310→262 (-95 lines), `b1d22af099700d48` 274→242 (-63 lines); all `spirv-val=OK`. `4641096a9ebe016b` unchanged.
- `VICTORY_INLOOP_RESOLVE_LCA`: **549** compute candidates (`OpLoopMerge > 0 && OpUDiv >= 2`; compute-only pass). Live fires: `b2c93c42` (`UDiv` 21→18, global loads 423→403) and `0c9f3d9e` (`UDiv` 23→19, global loads 430→405, peak 260→252 dw). No-op on 5 other top-`OpUDiv` compute shaders (`0f82c700`, `90ca9ea3`, `4a386dc3`, `9b615028`, `3c9f9131`).
- `VICTORY_LANE_UNIFORM`: **29** candidates (**25** compute) with `ControlBarrier > 0 && GroupNonUniformShuffleXor > 0` (of 258 compute shaders with barriers). Live fires (2/7 top tested): `0c9f3d9e` 96→82 barriers, `4aca98a22d97d995` (`CS_IrradianceCache_IntegrateIrradianceSH`) 53→52 barriers.

## Tests & equivalence (`archdiff cfg_ab`, `ARCHDIFF_PROD=1`)

- Unit tests: 16/16 passed (`image_query_nested`, `lane_uniform`, `lane_batch`, `image_query_cse`, `switch::tests`, `key_audit_tests`).
- `VICTORY_LANE_UNIFORM=1`: `4aca98a2` seeds 7–8 `Match { invocations: 64, stores: 56 }`; `0c9f3d9e` seeds 7–8 `Match { invocations: 64, stores: 0 }`.
- `VICTORY_IMAGE_QUERY_NESTED=1`: `b1d22af0` seeds 7–8 `Match { invocations: 128, stores: 2 }`; `e532da79` seed 7 `Match { invocations: 128, stores: 6 }`, seed 8 `Match { invocations: 128, stores: 2 }`; `b2c93c42`/`0c9f3d9e` seeds 7–8 `Match { stores: 0 }`.
- `VICTORY_INLOOP_RESOLVE_LCA=1`: `b2c93c42`/`0c9f3d9e` seeds 7–8 `Match { stores: 0 }`.
- Combined `all3`: `4aca98a2` seeds 7–10 `Match { invocations: 64, stores: 56 }`; `b2c93c42` (25,982→25,346 insts, -2.45%) and `0c9f3d9e` (30,527→29,809 insts, -2.35%) seeds 7–10 `Match { stores: 0 }`. All `valid true`.
- No captured `.vcap` shadowmask fixture exists in the checkout; shadowmask random seeds early-out with `stores: 0`.

## Derived expected ms/frame & what is not proved

- Conservative static scaling from w247 (ignoring non-linear barrier/occupancy/query-latency gains): `b2c` -2.45% insts (-48 size queries, -20 global loads, -3 `UDiv`) ≈ **~0.08–0.15 ms**; `0c9f` -2.35% insts (-14 barriers, -16 size queries, -25 global loads, -4 `UDiv`, -8 peak dw) ≈ **~0.05–0.15 ms** (higher if HairOnly is barrier/spill-bound inside the light loop). Combined shadowmask estimate: **~0.13–0.30 ms/frame** (plus unmeasured gains on `cascadeshadows_rendering` and `indirect_light_probes`).
- **Not proved**: actual NVIDIA SASS instruction count, register tier/spills, occupancy, and live frame timing under `all3`; dynamic execution equality of shadowmask's light loop (`stores: 0` on random seeds; no `.vcap` capture available).
- **One game load should read** (`--ab-live 'plain,VICTORY_LANE_UNIFORM=1;VICTORY_IMAGE_QUERY_NESTED=1;VICTORY_INLOOP_RESOLVE_LCA=1'`, warm required): `shader-stats` regs / local_b / shared_b / SASS for `b2c93c42` and `0c9f3d9e`, plus `GPU_TIME_TOP` ms/frame for `b2c93c42`, `0c9f3d9e`, `e532da79`, `b1d22af0`, and `4aca98a2`.
