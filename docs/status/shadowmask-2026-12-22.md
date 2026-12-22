# Shadow-mask kernels: executed-work look at `b2c93c42` / `0c9f3d9e` (2026-12-22, CPU only, no code change)

Data: the w232 run's modules (`spirv-6b1c94fab81e5fd3-w32-fc788-sf3f-il`) and `shader-info --disasm`. Static counts; **no
per-path executed count was made**: the run has no capture (no `.vcap` under `target/loop`), and the simulator leaves the
console model before the light loop (`shadowmask-translation-2026-12-20.md` section 3), so light types, trip counts and
taps per pixel are unknown.

## Console vs ours, whole kernel (static)

| | NoHair console | NoHair ours | HairOnly console | HairOnly ours |
|---|---|---|---|---|
| `image_sample_lz` | 61 | 122 explicit-LOD samples in two alias arms (one runs) | 55 | 110 |
| `image_sample_c_lz` | 34 | 68 gathers in two arms (one runs); each run = gather + size query + 4 compares + 2 weights + 3 lerps (~45-55 SPIR-V) | 18 | 36 |
| image size queries | 0 | 78 | 0 | 47 |
| `v_readlane` / `v_readfirstlane` / `ds_bpermute` | 17 / 14 / 16 | 85 shuffles, 4 broadcast-first | 24 / 21 / 0 | 63 shuffles |
| workgroup barriers | 0 (`s_barrier` none) | 0 | 0 | **96** (wave-64 exchange, almost all inside the light loop) |
| `v_cvt_*` | 163 | | 144 | |
| global loads inside the light loop | | 178 | | 178 |
| LocalSize | | 4x8 (one host warp) | | 8x8 (two warps, split wave64) |

## Candidates in this area, against the 0.3 ms bar

| candidate | what is left per executed site | verdict |
|---|---|---|
| hardware `OpImageSampleDref*` | removes ~45 SPIR-V per tap; PCF is 34 of 6,177 console instructions and ~8 % of our static module | not built. Needs a comparison sampler per S# (`VICTORY_SAMPLER_STATE`, host side unproven) and a depth-format image checked per view; the share of executed work is unknown. Not provably >= 0.3 ms |
| compare select chain | already flags + 3 ordered compares (`VICTORY_COMPARE_MASK`) | done |
| PCF tail in both alias arms | already shared (`VICTORY_PCF_SHARED_TAIL`) | done |
| `v_cvt_u32_f32` saturation (76 sites, ~6 SPIR-V) | ~1.5 % static | under the bar |
| `ImageQuerySizeLod` per tap | one TEX-unit query beside a gather | under the bar |
| two-armed samples | one extra branch per executed sample; needs the host to give one view type | host side, under the bar |
| legacy multiply (818 ops, 1,008 zero tests) | 4 SASS each, ~12 % of SASS | no cheaper exact SPIR-V form known; only `FMUL.DNZ` would do it, and whether NVIDIA's compiler makes it from any pattern is a device question |

**Expected ms/frame of anything provable here: under 0.3, so nothing was built.**

## What would move these two kernels (needs the device)

1. Both build at 168 registers and spill (8.3 / 16.6 KB shared): 12 warps per SM. Already-built switches, never measured
   live: `--ab-live 'plain,VICTORY_LICM_VARS=1,VICTORY_LICM_REGS=48'` (keyed, a warm per side). Read ms/bind of
   `b2c93c42` and `0c9f3d9e`. `VARS=1` gives 128 regs and +11 % instructions.
2. Occupancy or instructions? One run with `VICTORY_GPU_TIME_TOP=40` under the same A/B answers it; if `VARS=1` is faster
   the kernels are latency-bound, and register cuts (not instruction cuts) are the next work.
3. HairOnly: 96 barriers come from cross-half lane reads (`lane_exact`). Batching the exchanges of one lane index
   (`s_ff1_i32_b64` then several `v_readlane`) into one barrier pair is the next cut if the barriers cost. Their
   executed count and cost cannot be read offline. Owner: wave emulation.
4. `victory shader-stats --dump` of a two-line compute shader holding `select(a==0||c==0, 0, a*c)` and the
   `NMin(abs)` form: if either yields `FMUL.DNZ`, the legacy multiply drops to one instruction archive-wide.

## Legacy multiply on the device (2026-12-22, main agent): no `FMUL.DNZ`

64 chained products, one buffer load each, compiled by the RTX 4090's driver (`victory shader-stats --cold`, hand-made modules).
Instruction counts are binary size / 16. With and without `NoContraction` the sizes are the same.

| form | instructions | per product over a plain `FMul` |
|---|---|---|
| plain `a * c` | 216 | 0 |
| ours, `(abs(a) < 2^-126 or abs(c) < 2^-126) ? 0 : a * c` | 408 | +3 |
| `a == 0 or c == 0`; `NMin`/`FMin` of the magnitudes `== 0` or `< 2^-126` | 408 | +3 |
| zero each operand by the other's test, then multiply (or `fma` with 0) | 472 | +4 |

Our form is already the cheapest of the nine tried. Do not chase this again; fewer legacy products have to come from facts about the operands.
