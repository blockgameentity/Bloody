# Shadow-mask kernels: where the 5-7x SPIR-V comes from, and what was cut (2026-12-20)

CPU-only work (static SPIR-V, `archdiff`, unit tests); nothing here ran on the GPU. Host wave 32, `scripts/kernel-static`.

Kernels (`target/loop/w220-critpath-hooks`, top of the GPU list):

| hash | name | native RDNA2 | SPIR-V | driver (`sass-stats.tsv`) |
|---|---|---|---|---|
| `b2c93c42aec7b260` | `CS_GenerateShadowMasks_Checkerboard_NoHair` | 6,177 | 33,301 (5.4x) | **168 regs**, 144 B local (spill), 8,336 B shared, SASS ~23.5k |
| `0c9f3d9ebbfdbfb6` | `CS_GenerateShadowMasks_HairOnly` | 5,608 | 41,616 (7.4x) | **168 regs**, 176 B local, 16,656 B shared, SASS ~26k |

Shape of the native program: an outer loop over 32-light mask words (`image_load` of a 3D tile mask, `v_readfirstlane`),
an inner loop over the set bits (`s_ff1`); per light, uniform `s_buffer_load` light records feed PCF shadow taps,
cube-map ops and legacy multiplies. 811 `v_mul_legacy_f32`, 624 `v_fmac`, 483 `v_fma`, 109 `v_rcp`, 61 `image_sample_lz`,
34 `image_sample_c_lz`, 88 `s_load_dwordx4`, 17 `v_readlane`, 16 `ds_bpermute`.

## 1. Where the instructions come from (b2c93c42)

`VICTORY_EMIT_CENSUS=1` (before the post passes, 48,267 instructions) and `scripts/spirv_mix.py` on the final module.

| origin | instructions | share | note |
|---|---|---|---|
| `v_mul_legacy_f32` (818 ops) | 7,368 | 15 % | exact `select(\|a\|<MIN \|\| \|c\|<MIN, 0, a*c)`; 1,008 zero tests in the final module = 16 % of the effective instructions. Already at its exact floor (`legacy-mul-facts-2026-12-19.md`): loads and samples carry no facts; `VICTORY_LEGACY_ASSUME_FINITE` is not NaN-safe. |
| `image_sample_c_lz` (34, 135 each) | 4,596 | 9.5 % | PCF emulation: gather + 4 compares + `ImageQuerySizeLod` + `Fract` + bilinear blend, twice (the two-armed 2D-array alias). Needs a comparison sampler (`VICTORY_SAMPLER_STATE`, host side) to go away. |
| `v_cubesc/tc/ma/id` (50 each) | ~4.2k | 8.7 % | ~21 instrs per op, recomputed per op; the driver CSEs most of it. |
| `s_load_dwordx4/x8`, `s_buffer_load_*` | ~7.5k | | each a guarded per-lane load: 5-word descriptor header, magic test, `UDiv`, `ptr_check_reach` call. |
| `v_rcp_f32` (112) | 856 | | 13 rounded-`rcp` corrections (`rcp_round.rs`). |

Final module, main function (35,808 instructions, 24,625 effective): float ALU 6,112, compare 4,800, select 4,235, int ALU 3,505,
`var_ld_st` 2,610, bool 1,600, control 777, global memory 454, texture 340, subgroup 176. Hot inner loop: 28,256 lines,
**266 global loads, 0 calls**, ~11 inlined `ptr_check_reach` binary-search loops (22 lines each), 38 in the whole kernel.
17 % of the pure instructions are exact repeats (the driver removes them), 62 of the 266 hot-loop loads repeat an earlier address.
`0c9f3d9e` is the same shape plus 96 barriers: 48,104 lines, hot loop 37,722 lines / 282 loads.

The big structural cost is therefore not the arithmetic but **descriptor resolution inside the light loop**: 35 resolve sites
(`resolve_table_bounds_root`) in the loop, of only **5 distinct** `(table, offset)` pairs (224 x5, 1344 x3, 0 x2, 704, 32).

## 2. The change: `VICTORY_LICM_DEDUP` (default on, `=0` = old; keyed)

`licm.rs` hoisted every invariant resolve on its own and priced each one separately against the per-loop register cap
(`VICTORY_LICM_REGS`, 96 dwords). On this kernel round 1 saw 34 candidates and room for 51 words, hoisted ~22 copies, and the
other 12 stayed in the loop. Now (`licm_dedup.rs`) invariant calls are numbered structurally (callee + argument structure:
pure chains, loads of an unstored `Function` variable, root-block loads); the first site of a class is priced and hoisted, every other
site of the class is replaced by its result id (the call is deleted). The resolves are pure and the classes are equal only for
structurally equal invariant arguments, so the value is the same at every site. Where an operand pattern is not understood the
whole round is refused (`licm_dedup::rewritten`).

Keys: `emitter.rs` `KEYED`, `fast_cache.rs` `PROBE_VARS`, `key_audit_tests.rs`. **A translator change: needs a re-warm.**

### Static before/after (`scripts/kernel-static`, wave 32)

| variant | b2c93c42 lines | hot loop lines | hot loop loads | all loads | 0c9f3d9e lines | hot loop lines | hot loop loads |
|---|---|---|---|---|---|---|---|
| old (`VICTORY_LICM_DEDUP=0`) | 39,197 | 28,256 | 266 | 463 | 48,104 | 37,722 | 282 |
| **new default** | **36,530 (-6.8 %)** | **26,525 (-6.1 %)** | **178 (-33 %)** | 343 (-26 %) | **45,113 (-6.2 %)** | 35,689 (-5.4 %) | **178 (-37 %)** | 344 (-28 %) |
| new + `VICTORY_RESOLVE_SPECULATE=1` | 31,559 (-19.5 %) | 22,095 (-21.8 %) | 178 | 343 | 40,284 (-16.3 %) | 31,433 (-16.7 %) | 178 |
| new + `VICTORY_LICM_REGS=off` | 34,277 | 26,367 | 170 | 233 | 42,860 | 35,531 | 170 |
| new + `VICTORY_LICM_REGS=64` | 37,967 | 29,018 | 306 | 415 | 46,550 | 38,182 | 306 |
| new + `VICTORY_LICM_REGS=48` | 38,361 | 30,433 | 378 | 436 | 47,268 | 39,913 | 394 |

Guard binary-search loops: 41 -> 21 loops in b2c93c42; calls stay at 13. `spirv-val --target-env vulkan1.3` passes on all of these.
Only the table-resolve loads in the loop move: light-record loads (`s_buffer_load` as guarded calls) stay (SMEM LICM is a separate opt-in).

### Register pressure (`scripts/spirv_live.py`, an estimate, not a register count)

Text-order liveness of the final module: dwords per value (bool = 0), a value defined outside a loop and used in it is live to the
loop's merge. **Not the driver's number** (the driver rematerialises, CSEs and drops unused struct members: the 9-dword resolve
results that dominate the live-in are used for 3-4 members); use it only to order variants.

| variant | b2c93c42 peak live | inner-loop live-in | 0c9f3d9e peak live | inner-loop live-in |
|---|---|---|---|---|
| old | 286 | 189 | 258 | 183 |
| **new default** | **273 (-4.5 %)** | **176 (-7 %)** | **241 (-6.6 %)** | **166 (-9 %)** |
| + `RESOLVE_SPECULATE=1` | 280 | 185 | 261 | 178 |
| + `LICM_REGS=off` | 282 | 185 | 250 | 175 |
| + `LICM_REGS=64` | 214 | 117 | 182 | 107 |
| + `LICM_REGS=48` | **162 (-43 %)** | 65 | **130 (-50 %)** | 55 |

`LICM_TRACE` (`b2c93c42`, round 2, hot loop live-in words by the cap's own estimate): old 120, new 115. Round 1 priced 34 candidates
(old) vs 14 (new) against the same 51 words of room and left 12 resolves in the hot loop (old) vs 1 (new).

What is live into the hot loop (new default, b2c93c42): 13 whole resolve structs of 7-9 dwords (10 x 9 + 3 x 7 + 1 x 9 = 120 of 176
dwords), then ~40 scalars (select/extract/and of view words), 12 predicates. So **the 168-register footprint is chiefly the hoisted
descriptor structs**; the default cap trades them (fewer loads per trip) against occupancy. This change makes the same trade cheaper
(33 % fewer in-loop loads at 7-9 % fewer live dwords) but does not decide it: `LICM_REGS=48` halves the estimate and puts 380 loads
back in the loop. That choice needs the device.

## 3. Proof

* `tests_licm_dedup.rs`: two sites of one value become one preheader call and the sum reads one id twice; `=0` keeps two; two different
  values stay two calls; every output validates (`spirv-val`).
* Whole workgroup `archdiff` (`ARCHDIFF_CFG_AB='VICTORY_LICM_DEDUP=0' ARCHDIFF_FILTER=CS_GenerateShadowMasks ARCHDIFF_SEEDS=4`): all
  5 shadow-mask programs `Match` on 4 seeds each, all valid. **Weak evidence, said plainly:** `b2c93c42`/`0c9f3d9e` diverge from the console
  model at `S(25)` after instruction 5 (a wave-mask register, `registers: 2144/5184`, `stores: 0`), so the simulator never reaches the light
  loop. The proof for the loop body is the structural argument above and the unit tests, not a real-capture run.
* `cargo nextest run -p victory-spirv-emit -p victory-spirv -p victory-shader -p victory-shaders`: 1110 passed.

## 4. Archive-wide effect

Census (`ARCHDIFF_CFG_AB='VICTORY_LICM_DEDUP=0' ARCHDIFF_SEEDS=0 ARCHDIFF_LIMIT=100000`, `cost()` of `translate_program`, host wave 32,
SPIR-V instructions new vs `=0`). **Partial: the first 771 compute programs of `shaders.rpf` in file order** (families `billboard_*` ..
`InstanceCulling` `CS_Grass_*`; ~2 programs/s, stopped by hand because the debug test build needs hours for the giants; the rest is
not measured):

* 189 of 771 programs change (25 %); 0 grow, 0 gain calls, 0 fail `spirv-val`.
* Total -157,318 instructions; 10 programs shrink by >= 1 %. The big ones:

| program | before -> after | |
|---|---|---|
| `InstanceCulling:CS_Prop_BatchCullReflect` / `CS_Prop_BatchNoCull` | 73,130 -> 26,445 | **-63.8 %** each |
| `InstanceCulling:CS_Tree_BatchCullReflect` / `CS_Tree_BatchNoCull` | 91,043 -> 72,649 | -20.2 % each |
| `compute_graph_ops:CS_TransposeMatMulOperation` | 30,783 -> 22,360 | -27.4 % |
| `compute_graph_ops:CS_FormulaOperation` | 24,026 -> 18,468 | -23.1 % |
| `ped_standard:CS_RaytracingResolve_ae7b7f3c` | 102,368 -> 94,930 | -7.3 % |
| `GpuParticleEmit:CS_Emit_Dynamic_Model_Skinned` | 32,775 -> 30,316 | -7.5 % |
| `CS_ScreenProbes_ActivateRays` (19f092b5) | 418,695 -> 418,578 | -117 instrs |

* The other ~170 change by 1-20 instructions (every `CS_RaytracingResolve`, `FinalGather`, `hair_resolve`: one repeated resolve each).
* The `InstanceCulling` batch-cull kernels are on the GPU top lists: put `Prop_BatchNoCull` / `Tree_BatchNoCull` in the device A/B as well.

## 5. What was not done, and why

* **Cheaper exact legacy multiply:** `fmin`-based tests give the same SASS count; `finite.rs` has no facts for loads and samples. Stays 16 %.
* **PCF shared tail across the two alias arms:** static size only (~-1.2k), a deep refactor of `image_sample.rs`/`gather.rs`.
* **Cube-op sharing** (~-2.1k before optimisation): the driver already CSEs it.
* **Hoisting across the loop's stores/atomics:** 41 loop-invariant addresses exist but the loop holds `OpStore`/`ImageWrite`/atomics; no alias proof.
* **`BroadcastFirst` for `v_readfirstlane`:** unsound unless the exec variable equals the true active set.
* **`RESOLVE_SPECULATE=1` is -19 % total but raises live-in by 9 dwords**; left opt-in until a device A/B.

## 6. Device A/B for the GPU runner

Measure `b2c93c42aec7b260`, `0c9f3d9ebbfdbfb6` (and the InstanceCulling `CS_Prop_BatchNoCull` `88b0aa8822448623`, `CS_Prop_BatchCullReflect` `db7b3a22b7e6cb55`, `CS_Tree_BatchNoCull` `c5a3b4c87dc74c90`; `41722aab93d7db2a`, `932b14b749039ca5`, `61e7a4f76d6e04b8`, the other shadow-mask
variants); read **registers, local (spill) bytes, SASS count, ms/dispatch**. Baseline: 168 regs, 144/176 B local, 3.7 / 1.6 ms.

```
--ab-live 'plain,VICTORY_LICM_DEDUP=0,VICTORY_RESOLVE_SPECULATE=1,VICTORY_LICM_REGS=64,VICTORY_LICM_REGS=48'
```

`plain` is the new default. Every side but the last is a keyed translator change: one warm per side (`--ab-live ... --ab-warm-only` first).
`sass-stats` (`victory shader-stats`) gives registers per variant without a load.

## Tools added

`scripts/spirv_mix.py` (instruction cost classes and idioms of main / hottest loop), `scripts/spirv_loads.py` (global loads in a line range
by canonical address, repeats and invariants), `scripts/spirv_dups.py` (repeated pure expressions), `scripts/spirv_live.py` (liveness estimate,
`--livein` lists what is live into the hot loop); `ARCHDIFF_LIMIT` for `cfg_ab`.
