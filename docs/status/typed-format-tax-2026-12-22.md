# Typed-format translation tax, 2026-12-22

Static, CPU only. No device, no GPU run, no warm.

## Result

Two fixes, both keyed (default on, `=0` old, both need a warm):

| switch | what |
|---|---|
| `VICTORY_LICM_LITERALS` | The LICM rewrite compared every operand word with the replaced call results, so an `OpConstant` whose literal equalled one of those ids "used" it. The rewrite then refused, and the whole resolve hoist round was thrown away. Outside the entry body instructions are now copied as they are. |
| `VICTORY_TYPED_ALIGN_CALLEE` | The typed view alignment moved from every access site into the outlined `typed_ld`/`typed_st` helper (only when typed helpers are outlined). |

Most of what looked like typed-format cost in `19f092b5c239b260` was the first bug: 128 descriptor-resolve copies, about 101
of them one descriptor (`table0+1600`) resolved again inside the hot loop.

## Cost of typed format per access

Entry-point instructions of a minimal program with one access, typed format off -> on. Every access also adds 3 blocks,
1 conditional branch and 1 call.

| access | off | on, old | on, align in callee |
|---|---|---|---|
| load x1 / x2 / x3 / x4 | 73 / 141 / 169 / 197 | 102 / 167 / 198 / 229 | 92 / 157 / 188 / 219 |
| store x1 / x2 / x3 / x4 | 66 / 122 / 143 / 164 | 92 / 146 / 169 / 192 | 82 / 136 / 159 / 182 |

So 10 of the 29 instructions of a one-dword load move out of the site. The test is
`tests_typed_format/census.rs::aligning_in_the_callee_shrinks_each_site`; the table is its `#[ignore]` sibling
`typed_access_census`.

## Three programs, container translation (`cs_dump`, wave 32, all `spirv-val` vulkan1.3 clean)

Entry-body instructions, both off / hoist fix only / both. Base `794b9c97`.

| program | instructions | bytes | loops | resolve copies |
|---|---|---|---|---|
| `19f092b5c239b260` | 71,195 / 55,177 / 50,677 (-29 %) | 1,437,324 / 1,119,252 / 1,025,652 | 141 / 23 / 23 | 128 / 7 / 7 |
| `80bde45d873a79e8` | 36,578 / 36,578 / 33,128 (-9 %) | 767,432 / 767,432 / 695,672 | 6 | 2 |
| `219a73b6ce4f6867` | 34,761 / 34,761 / 31,321 (-10 %) | 724,476 / 724,476 / 652,924 | 2 | 2 |

`19f092b5`: conditional branches 4136 -> 3710, labels 10,073 -> 8,979.

## Archive census (`prologue_census`, translator `18d914e6ee001cbe`, base `794b9c97`)

26,503 programs, 195 refused with the switches off and on. 11,568 changed (Ms 6444, Ps 2277, Cs 1847, Vs 1000):
10,809 smaller, 759 larger. All instructions 241,513,267 -> 240,657,176 (-0.35 %).

- 756 of the larger ones gain at most 20 instructions (read as the helper bodies now holding the alignment; not checked
  one by one).
- `44fce9e4fd8826ba`, `a551bc83835b7446`, `a346d217e25412cc` gain 1,600-2,300. This is the census path only:
  `prologue_census` calls `translate_full`, without the container. Through the container translation that a run and a warm
  use, all three give byte-identical modules with the hoist fix on and off.
- Largest cuts: `c5a3b4c87dc74c90` / `ff0b7d6a98516c65` -62.7 %, `88b0aa8822448623` / `db7b3a22b7e6cb55` -62.6 %,
  `3e7600ef850250df` -39.4 %, `19f092b5` -27.3 % (census path).
- So the census is not byte-for-byte what a run makes. The three named programs above were measured through the container
  path.

## Checks

- `cargo nextest run -p victory-spirv-emit -p victory-spirv -p victory-shader -p victory-shaders`, on `main` at
  `2c0ab3d1`: 1173 run, 1173 passed, 98 skipped.
- `cfg_ab`, both switches off against on, `ARCHDIFF_PROD=1`, release, on `main` at `85276835`; no mismatch and no invalid
  module in any pass:

| pass | programs | modules with another size | seed matches | simulator skips |
|---|---|---|---|---|
| hashes the census changed | 40 | 25 | 82 | 0 |
| first compute programs | 100 | 23 | 191 | 11 |
| `HALF4`, `compute_graph_ops` | 60 | 43 | 98 | 24 |

## Not proved

- No device run: no compile time, register count or GPU ms. Instruction counts are SPIR-V, not SASS.
- The simulator does not run `19f092b5` to completion, so its equivalence rests on the unit tests and the other programs
  `cfg_ab` ran.
- The `HALF4` simulation path uses view prefix 0; unaligned views are covered by the unit tests in `tests_typed_format`
  only.
- The census and the three-program table were taken at `794b9c97`, before the later merges of `main`.

## Proving it on the GPU later

After a warm, through `scripts/gpu`: `victory shader-stats 19f092b5c239b260 --max-spirv-kib 2048` with both switches `=0`
and default (`binary_b`, `regs`), then GPU ms/bind of the same pipeline in a `VICTORY_GPU_TIMESTAMPS=1` load.

## Next cut

The `code != 0` branch per access stays. Accesses of one view with one format code could share one test (one branch
around the run), or the plain path could be chosen once per loop where the descriptor is invariant.
