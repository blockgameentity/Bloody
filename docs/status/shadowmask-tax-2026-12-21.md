# Shadow-mask translation tax: where it comes from, and the first cut (2026-12-21)

Static, CPU-only (no game load, no device, no shader-stats). Kernel: `b2c93c42aec7b260`
`shadowmask:CS_GenerateShadowMasks_Checkerboard_NoHair` (top GPU cost, 3.0-4.6 ms/frame), siblings
`0c9f3d9ebbfdbfb6` (HairOnly) and six more shadow-mask variants. Wave 32 host
(`VICTORY_HOST_MAX_WAVE=32 VICTORY_HOST_WAVE=32`), `cs_dump` / `scripts/kernel-static`, `scripts/spirv_mix.py`.

## The tax

Console: 6,177 RDNA2 instructions. Ours (main, before): 33,141 SPIR-V instructions, 22,870 *effective*
(`spirv_mix.py`: without bitcasts, extracts, phis, labels...; effective ~ 0.92 x the SASS estimate, ~21k SASS,
168 regs). The driver CSEs pure repeats, so only duplication separated by branches or structure really costs SASS.

Final-module classes (effective, before): float_alu 6112, compare 4442, select 4046, int_alu 3030,
var_ld_st 2214, bool_alu 1455, ctrl 705, tex 340, mem_global 334, subgroup 176.

By console opcode (`VICTORY_EMIT_CENSUS=1`, whole-program emit counts; console count -> ours):

| console op | console | emitted | why |
|---|---|---|---|
| `v_mul_legacy_f32` | 818 | 7,368 | `\|x\|<2^-126` zero tests (2 FSETP + FMUL + FSEL = 4 SASS), at the floor already (`legacy-mul-facts-2026-12-19.md`); no facts for loaded data |
| `image_sample_c_lz` | 34 | 4,596 (135 each) | PCF emulation (gather + 4 compares + size query + weights + blend) **emitted in both image-alias arms** |
| `s_load_dwordx4` | 88 | 4,245 | guarded/bounded scalar loads |
| `v_fmac` / `v_fma` | 624 / 483 | 3,220 / 2,631 | 1:1, but `NoContraction` + signed-zero rules stop the driver folding |
| `image_sample_lz` | 61 | 2,625 | same alias arms |
| cube ops (50 sets) | 200 | ~4.2k | already tight and CSE'd (`valu_more.rs::cube`) |
| `v_cvt_u32_f32` | 76 | 618 | 7-line saturation expansion per site |

Ablation (SPIR-V disassembly lines, base 36,531): `VICTORY_PTR_CHECK=0` -877 (2.5 %), `LOAD_BOUNDS=0` -295,
`LIFT_LEGACY_MUL=0` +465, `VIEW_BOUNDED_LOADS=0` 0, `VICTORY_SAMPLE_C_PCF=0` **-4,115 (11 %)**. So the guard and
bounds are *not* the tax of this kernel; the PCF emulation is the biggest single translation-only block, and half of
it was a pure duplicate: every `image_sample_c*` of a plain 2D descriptor is emitted twice (`image_ext::two_armed`:
the 2D-array alias and the plain 2D alias), and each arm carried the *whole* filter.

## The change: `VICTORY_PCF_SHARED_TAIL` (default on, `=0` = old, keyed)

The arms now stop at what depends on the image type: the gather's four texels and the base level's width/height
(`pcf_share.rs`, `pcf.rs::pcf_size`/`pcf_weight`/`pcf_lerp`). The merge block joins them with a phi (every other
input -- coordinate, reference, compare function, point-filter flag -- is joined only when the two arms really
produce different ids, normally they are the same id), and one copy of compare, weights, blend and the register
stores (`store_sample_result`, moved out of `image_sample_as`) runs after the merge. Arithmetic and its order are the
arms' (`pcf_blend` is now `pcf_size` + `pcf_weight` x2 + `pcf_lerp`), so a lookup returns the same bits.

Only the two-armed path of a base-level `_c` lookup takes it (compare, no gather/derivs/lod, no heap sample, scalar
sampler, `SAMPLER_STATE` off, both aliases `gather::fits`); single arm, heap sample, comparison-sampler path and every
other sample are untouched. Registered in `shaders/emitter.rs` KEYED, `fast_cache.rs` PROBE_VARS and
`key_audit_tests` (needs a warm; read per lookup site so the archdiff A/B can flip it in-process).

## Numbers (static, wave 32, `spirv-val --target-env vulkan1.3` OK on every module, both sides)

| hash | bytes `=0` -> `=1` | main effective `=0` -> `=1` |
|---|---|---|
| `b2c93c42aec7b260` NoHair | 682,396 -> 654,940 (-4.0 %) | 22,870 -> 22,020 (-850, -3.7 %); insts 33,141 -> 32,003 |
| `0c9f3d9ebbfdbfb6` HairOnly | 806,472 -> 776,520 (-3.7 %) | 28,726 -> 27,448 (-1,278, -4.4 %) |
| `7e89f4add3601622` | 803,332 -> 773,380 (-3.7 %) | 28,599 -> 27,321 (-1,278) |
| `48f5bc83236988ca` | 803,040 -> 773,088 (-3.7 %) | |
| `4cccd416edb80d20` | 679,272 -> 651,816 (-4.0 %) | |
| `0ded4f8853a9e352` | 677,092 -> 649,636 (-4.0 %) | |
| `41722aab93d7db2a` | 718,308 -> 693,348 (-3.4 %) | |
| `61e7a4f76d6e04b8` | 636,812 -> 608,660 (-4.4 %) | |
| `932b14b749039ca5` | 721,460 -> 696,500 (-3.4 %) | |

b2c classes after: float_alu 6112 -> 5534, compare 4442 -> 4306, select 4046 -> 3910 (the `fract`s of the PCF 144 -> 76);
hot loop 18,561 -> 17,711 effective. At ~0.92 SASS per effective instruction expect ~-780 SASS (-3.7 %) on b2c; the
registers are not expected to change (the joined values are the four texels, live only across the merge).

## Archive (prologue_census, wave 32, `scripts/heavy` + `nice -n 19`, 25,889 programs, `=0` vs `=1`)

* **3,685 programs change** (2,763 Ps, 917 Cs, 5 Vs): exactly the programs that hold a two-armed `image_sample_c*`.
  The other 22,204 are byte-identical.
* Over the changed programs: module words 651.3 M -> 647.5 M (-0.6 %), instructions 128.9 M -> 128.0 M (-0.7 %);
  median change -0.81 %, mean -0.92 %, best -13.5 % (`b8f7ed42bd4012e5` Ps), largest absolute: `02765e480405d562` Cs
  154,408 -> 149,263 insts, `761c7957143f6f0b` Cs 122,765 -> 119,501.
* **5 programs get bigger** (`e487eeefb91eccbf` Ps 36.7k -> 51.2k insts, `b88b50862e363f56` 32.3k -> 46.5k,
  `b0effd5f76070a38` 32.9k -> 47.1k, `5a24546b0d1cfdfe` Cs 80.5k -> 88.0k, `70c98744e973664a` Ps +0.5 %). Cause found by a
  per-site bisect and ablation: not the PCF code. Sharing the tails shrinks the hot loop under
  `VICTORY_TYPED_UNSWITCH_MAX` (16000 instructions), and `typed_unswitch` then emits that loop twice (the
  typed-format-free copy). With `VICTORY_TYPED_UNSWITCH=0` the same programs *shrink* with the switch on
  (`e487eeef` 32,153 -> 31,688, `5a24546b` 76,291 -> 73,834). It is the deliberate unswitch copy (branch-free plain
  loop), not a regression of the cut; these five need a shader-stats look (regs, ms/bind) because the module is
  bigger but the hot loop has fewer branches.


## Proof

* `spirv-val` passes on every module above, both sides; `=0` reproduces the old module byte for byte
  (b2c main 33,141 / 22,870 identical to the baseline from `main`).
* Unit tests (`tests_image_lowering.rs`): a two-armed shadow sample has 2 gathers, 2 size queries and **one** compare
  of four texels (ps, cs, cs+d16); `=0` has 8 compares (the doubled tail); the single-arm test is unchanged.
  `cargo nextest run -p victory-spirv-emit -p victory-spirv -p victory-shader -p victory-shaders`: 1147 passed
  (including `key_audit_tests`).
* archdiff A/B (`ARCHDIFF_CFG_BASE='VICTORY_PCF_SHARED_TAIL=0' ARCHDIFF_CFG_AB='VICTORY_PCF_SHARED_TAIL=1'
  ARCHDIFF_HASH=b2c93c42`): insts 31,170 -> 30,032, valid, registers match 2208 / 32 invocations on both seeds.
  **Weak evidence**: the simulator has no image sampling (it treats gather/sample as opaque host answers), the two
  shadowmask runs end early with `stores: 0`, so execution equality of the filter itself is *not* shown by the
  simulator; it rests on construction (same functions, same emission order, phi-joined inputs) and the tests above.
  A GPU/replay picture diff is the real check (shadow output must be bit-identical: `victory replay --ab
  VICTORY_PCF_SHARED_TAIL=0,...` on a capture, 0 px changed expected).

## Not done (ranked by static estimate, for the next cuts)

1. `v_cvt_u32_f32` saturation (76 sites x ~6 effective): droppable where the input range is provable (cube face
   id 0..5, clamped coordinates). Needs a range fact for the producer; ~-400 effective here.
2. `NoContraction` FMul+FAdd in the PCF blend: a `fma` is not bit-identical, so only a console-side fma would allow it.
3. bool <-> int round trips (333 `INE(Select(c,1,0),0)`): the driver folds them, compile-time gain only.
4. `VICTORY_RESOLVE_SPECULATE=1` -19 % but raises live-in registers (see `shadowmask-regs-2026-12-21.md`).
5. Legacy multiply (7.4k sites archive-wide for 818 console ops) is at its 4-SASS floor; only facts about the
   operands (finite, non-denormal) can remove it.

## Re-measure on a device (`victory shader-stats`, through `scripts/gpu`, after a warm)

`b2c93c42aec7b260 0c9f3d9ebbfdbfb6` (also `7e89f4add3601622 48f5bc83236988ca 4cccd416edb80d20 0ded4f8853a9e352
41722aab93d7db2a 61e7a4f76d6e04b8 932b14b749039ca5`) with `VICTORY_PCF_SHARED_TAIL=0` and `=1`: read `regs`, `local_b`,
`shared_b`, `sass_insts` and the GPU ms/bind. Expected: sass_insts about -4 %, regs equal, ms/bind within noise to
-4 %. Other PCF programs worth a look: the lighting-shadow / cascade pixel programs that use `image_sample_c_lz`.
