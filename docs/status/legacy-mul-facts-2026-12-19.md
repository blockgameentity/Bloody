# Legacy multiply: exact facts (`VICTORY_LEGACY_MUL_FACTS`, 2026-12-19, CPU only)

Goal: cut the cost of `v_mul_legacy_f32` / `v_mad_legacy_f32` without changing a result bit. Only these two are emitted: `v_mac_legacy_f32`,
`v_fma_legacy_f32` and `v_fmac_legacy_f32` are decoded but have no emitter arm, and none occurs in the seven kernels below.

Reference for "exact": the expansion the emitter has always kept, `(|a| < 2^-126 || |c| < 2^-126) ? +0.0 : a * c` (a denormal operand is a
zero to the console; the 4090 offers no f32 denormal mode, so the module tests the magnitude itself).

## Where the legacy ops are (census, `ARCHDIFF_LEGACY_CENSUS=1`, products the old lattice left to the expansion)

| kernel | legacy / expanded | same value, equal modifiers | one constant side | clamp bit | cone has only constants/ints/bounded ALU |
|---|---|---|---|---|---|
| `b2c93c42` GenerateShadowMasks | 811 / 791 | 65 | 152 | 15 | 90 |
| `8a807bf7` GenerateMaterialMasks | 400 / 369 | 31 | 74 | 35 | 24 |
| `2b015763` PS_CompositeNMBNoise | 174 / 173 | 1 | 53 | 12 | 8 |
| `7989d90b` light proxy PS | 1156 / 1086 | 190 | 97 | 60 | 20 |
| `000d0757` TL_PS_NoDir_PBR_MATERIAL_STANDARD | 637 / 589 | 68 | 60 | 29 | 41 |

The dominant producers of the other operands are ALU chains over loaded data (`mul_legacy x mul_legacy`, `fma x rsq`, `fmac x fmac`,
`const x image_load`): their cones reach buffer/image loads or interpolants in 80-97 % of the products, so no value-range lattice proves them
finite. The last column is the *upper bound* of what an exponent-bound lattice could reach (a bounded cone is not yet a proof of
finiteness); it was not built (see "Not done").

## Rules (all exact against the expansion for every bit pattern, denormals included; `legacy_facts.rs`)

| rule | when | emitted | saved |
|---|---|---|---|
| `SameValue` | both factors read one SSA value with equal `neg`/`abs` (`x*x`, `-x * -x`, `|x| * |x|`) | plain `OpFMul` | FAbs x2, compare x2, or, select |
| `SameMagnitude` | one value, different modifiers (`x * -x`, `|x| * x`) | the expansion with **one** magnitude test | one FAbs, one compare, the or |
| `ZeroConstant` | a literal / inline constant with a zero exponent field (`+-0`, denormal, inline integer 1..64 read as a float) | the constant `+0.0` | the whole expansion |
| `FmaAddZero` | `finite` proves both factors finite (the old `AddZero`) | `fma(a, c, +0.0)` | one of `fmul` + `fadd +0.0`; also fixes a sign: a product of two nonzero factors that underflows to `-0.0` stays `-0.0` as in the expansion (the pair gave `+0.0`) |

Why `x*x` is exact: `+0` for `+-0`, `+0` for a denormal (the expansion's answer) because its square underflows to `+0` on any host,
`+inf` for `+-inf`, NaN only for NaN. With other modifiers (`x * -x`) a zero gives `-0.0`, so that case keeps its select.

Not exact, so not here: any rule that assumes the unknown factor is not denormal. For a constant `k`, `fma(a, k, +0)` differs from the
expansion when `a` is a denormal on a host that keeps denormals (`VICTORY_LIFT_LEGACY_WIDE`, `VICTORY_LEGACY_ASSUME_FINITE` keep that trade,
opt-in). The same holds for the clamp-bit idea (a denormal factor times a huge finite one survives the clamp as a tiny positive number where the
console gives `+0`). The existing default `AddZero` (both finite) already has this denormal exposure; this change does not widen it.

## Measured (static, `ARCHDIFF_COST`, host wave 32, switch on vs `VICTORY_LEGACY_MUL_FACTS=0`)

| kernel | rule hits (same / magnitude / zero const / fma) | SPIR-V body instructions | legacy products emitted plain |
|---|---|---|---|
| `b2c93c42` | 81 / 0 / 0 / 0 | 36,999 -> 36,775 (-0.6 %) | 21 -> 86 |
| `8a807bf7` | 36 / 0 / 0 / 12 | 11,980 -> 11,883 (-0.8 %) | 32 -> 63 |
| `2b015763` | 1 / 0 / 0 / 1 | 7,182 -> 7,177 | 1 -> 2 |
| `7989d90b` | 250 / 0 / 0 / 10 | 93,763 -> 92,457 (-1.4 %) | 70 -> 260 |
| `000d0757` | 81 / 0 / 0 / 3 | 14,281 -> 14,069 (-1.5 %) | 48 -> 116 |

(`c56a2e3d` / `5fff6d1e`: no pixel or compute program of that hash in the archive, so no count; the pixel halves `2b015763` / `7989d90b` stand for them.) All ten modules pass
`spirv-val --target-env vulkan1.3`. The SASS saving is smaller than the SPIR-V one (not measured, there is no SASS here): the driver likely merges the repeated `|x| < 2^-126`
tests of one register, so what disappears per `x*x` is ~3 SASS (FSETP, FSETP.OR, FSEL). Expect well under 1 % of the entry-point instructions
of these kernels, i.e. a few hundredths of a millisecond; this is a cleanup, not a lever.

## Proof (CPU)

* `tests_legacy_facts.rs` (11 tests): every rule over 26 edge values (`+-0`, denormals, `+-inf`, NaN with payload, tiny and huge normals,
  a normal whose square underflows) in the SPIR-V simulator, compared bit for bit with the expansion *and* with `victory-isa-ref`'s
  `v_mul_legacy_f32` (denormal results aside); module checks count the instructions each rule saves; `=0` restores the old module and the old
  `+0.0` for the underflow case; mads (`x*x + d`, `0 + d`) match the legacy mad.
* `cargo nextest run -p victory-spirv -p victory-spirv-emit -p victory-isa-ref -p victory-shaders`: 1044 passed (incl. `key_audit`).
* archdiff whole-workgroup, 8a807bf7 (64 invocations) scan at stride 150: no prefix diverges, switch on and off. `b2c93c42` diverges in both
  modes at the same place (`S(25)` after instruction #5, a wave-mask register that is live to the end), so its scan sees nothing past it.

## Switch, key, warm

`VICTORY_LEGACY_MUL_FACTS` (default on, `=0` = the previous emission): registered in `KEYED` (`victory-shaders/src/emitter.rs`) and
`PROBE_VARS` (`fast_cache.rs`). **It changes the translator's output, so it needs a warm** (`scripts/warmd` with the load's own cache/store
env; 7 min after a translator change). The hit counters are `legacy_facts::hits()` / `ARCHDIFF_COST` (`legacy facts:` line).

## Not done

* An exponent-bound lattice (|x| <= 2^E through `mul/add/fma/min/max/cndmask/floor/fract/cvt/clamp` with widening) to prove more products finite:
  census upper bound 2-11 % of the expanded products, and every product it would lift is `AddZero`-class, i.e. inexact for denormal operands
  on a host that keeps them. Not worth the lattice for ~1 % of the entry-point instructions.
* `v_rsq_f32` / `v_rcp_f32` results as `NZN` when their input is finite: no input in these kernels is provably finite.
