# Register pressure of the big kernels, 2026-12-21 (CPU-proved only)

Branch `t3/007e2068`. No game load, no GPU run, no replay: everything here is static (translated SPIR-V, `spirv-val`,
archdiff on the CPU, unit tests). **Nothing is measured on the device yet**: the list at the end is for `victory shader-stats`.

## What the problem is

NVIDIA builds four of our biggest kernels at the driver's 168-register cap and spills them:

| hash | program | regs | local | shared | LocalSize |
|---|---|---|---|---|---|
| `b2c93c42aec7b260` | shadowmask Checkerboard_NoHair (#1 GPU, 3.0 ms) | 168 | 144 B | 8,336 B | 4x8x1 |
| `0c9f3d9ebbfdbfb6` | shadowmask HairOnly | 168 | 176 B | 16,656 B | 8x8x1 |
| `e93df6716fe499af` | `CS_GatherRaymarchedLocalLightsClassified16` | 168 | 112 B | 8,320 B | 8x4x1 |
| `88b0aa8822448623` | InstanceCulling `CS_Prop_BatchNoCull` | 168 | 64 B | 9,472 B | 64x1x1 |

168 is the cap, not LocalSize. Real demand is about `regs + shared_spill/32/4 + local/4` dwords. b2c: 168 + (8336 - ~516 real LDS)/128 (61)
+ 36 = ~265, and the static estimator below says 265, so the estimator is calibrated on this kernel (Hair: 168+130+44 = 342 against an
estimate of 254, less well matched). The driver spills about 100 dwords per thread into shared memory first, then local memory.

## The estimator: `scripts/spirv_pressure.py`

Improves `spirv_live.py`: it follows `Function` variables (the emulated SGPR/VGPR file) as values, counts struct values only by the
fields something really extracts (a hoisted `resolve_*` struct is 8 dwords wide but only 4-6 are read: base, size, reach, sometimes
stride/count/format), lets same-width `OpBitcast`/`OpCopyObject` alias their source, and extends a variable's range through a loop
that reads it before writing it. `scripts/shell python3 -I scripts/spirv_pressure.py <dis> [label] [--summary|--loop=N|--peak|--ranges|--structs|--list=<producer>|--sinkbound ...]`.
`--summary` prints: main-function lines, calls, global loads, main peak dwords, biggest loop (>= 500 lines) live-in and its peak.

## What is live across the hot loop (plain, wave 32)

b2c: loop live-in 176 dw = 13 hoisted resolve structs 61 dw (about 4.7 dw each actually read) + 56 variable scalars (31 are
loop-invariant emulated registers, the rest carried) + 19 extracts + 13 selects + misc; peak inside the body 265. The 13 structs come
from `emitter/licm.rs`: speculative hoisting of invariant table resolves from the inner light loop into the outer loop. Each is used
in a narrow window of a 26k-line body (e.g. lines 17-20, 1819-1822, 24409-24416) and only 1 of 35 in-loop resolve sites sits in a block
that dominates the latch: nearly all are conditional. So the hoist trades a resolve (5 loads + a reach binary search) that only runs when
a branch is taken for 4-5 live dwords across 26k lines on every iteration.

Gather16: the pressure is the program's own state (80 variable scalars, 37 extracts, 34 selects live into a 1967-line inner loop, peak 269
in the outer body). No LICM lever moves it. Prop: main peak 124, loop live-in 44: its 168 comes from something else (the 30k-line body,
guard temporaries), not a loop.

## The change: `VICTORY_LICM_MIN_SITES=N` (default 0 = off, keyed)

`licm.rs`: a candidate class (the same resolve of the same table, deduplicated) is hoisted only when its in-loop weight reaches N, where a
site in a block that dominates every latch weighs 4 and a conditional one weighs 1. `0`/`1` = old behaviour. Selection only: the
hoisted code and every non-hoisted site are the same as before, a skipped class stays inlined at its use. Registered in both key lists
(`emitter.rs` KEYED, `fast_cache.rs` PROBE_VARS) and in `key_audit_tests.rs`: **a change needs a warm**.

Tried and dropped: a density-ordered `pick` (benefits are near-uniform and all 14 classes fit under the 96-dword cap: no change); a
first MIN_SITES weighting a site x8 per nested inner loop (classes left alone in round 1 were hoisted out of the outer loop in round 2:
b2c 176 -> 181 live-in); sinking cheap pure values to their first use (bound only 1-5 dw); rematerialising single-store cheap variables
(1 candidate). LDS, uniform-register and reach-flag packing ideas were not implemented: the structs' used fields are already the
minimum the guard needs.

### Static before / after (main peak dw / biggest-loop live-in dw / global loads)

| kernel | plain | `=2` | `=3` | `=4` | `=8` |
|---|---|---|---|---|---|
| b2c93c42 | 265 / 176 / 334 | 238 / 149 / 334 | 234 / 145 / 342 | 213 / 124 / 406 | 204 / 115 / 430 |
| 0c9f3d9e (Hair) | 254 / 166 / 335 | 227 / 139 / 335 | 223 / 135 / 343 | 208 / 120 / 391 | 193 / 105 / 447 |
| e93df671 (Gather16) | 269 / 199 / 537 | 269 / 199 / 533 | 269 / 199 / 533 | 269 / 199 / 533 | 269 / 181 / 490 |
| 88b0aa88 (Prop) | 124 / 44 / 139 | 115 / 35 / 158 | 115 / 35 / 158 | 115 / 35 / 158 | 115 / 35 / 158 |

`=2` costs the shadowmask kernels nothing statically (same module size, same 334 loads: the resolve moves from the preheader to its
branch) and removes 27 dw of peak; `=4` removes 52 at +72 loads (+4.7 % instructions). **The peak stays above 168 in every column**, so
the driver will still spill; the spill should shrink by roughly the peak delta (b2c: ~27 / ~52 of ~97 spilled dwords). Gather16 is not
helped; Prop gets -9 dw peak and +19 loads.

### Archive census (486 hot compute programs, native < 9000 instructions)

| | `=2` | `=4` |
|---|---|---|
| programs whose SPIR-V changes | 49 (10 %) | 55 |
| `spirv-val --target-env vulkan1.3` failures | 0 | 0 |
| peak down / same / up | 23 / 10 / 16 | 26 / 11 / 18 |
| sum of peak change | -190 dw (max -62, max +13) | -315 dw (max -72, max +13) |
| static global loads | +1078 | +1379 |

Big drops (peak plain -> `=2` -> `=4`; loads): `a55eff84` IrradianceCache_SpatialFilter_Separable 175 -> 113 -> 103 (60 -> 107 -> 145);
`92392312` CS_Visibility 114 -> 55 -> 50 (106 -> 201 -> 217); `814e62c4` VecMatMulAligned 125 -> 101 -> 61; `4a5378f9` VecMatMul 125 -> 103 -> 64;
`70cd2610` CloudMultiScatteringCache 203 -> 191 -> 183. It is a pressure-for-loads trade, which is why the default is off:
CS_Visibility doubles its static loads.

## Proof

- `spirv-val`: every changed module of the census and of the four kernels is valid.
- archdiff A/B (`ARCHDIFF_CFG_AB='VICTORY_LICM_MIN_SITES=2|4' ARCHDIFF_FILTER=<name> ARCHDIFF_SEEDS=4`, seeds 7-10): all seeds `Match`
  and `valid true` for the 9 shadowmask programs, Gather16 and Prop_BatchNoCull. **Weak evidence for the shadowmask kernels: they diverge
  from the console model early (`stores: 0`), so the loop body is not exercised.** Gather16 (`stores: 32`) and Prop do exercise it.
- Unit tests `emitter/tests_licm_sites.rs` (4): a lone conditional site is hoisted at default/0/1 and stays at 2; two conditional sites
  hoist at 2 and stay at 3; a dominating site weighs 4. The structural argument is that only the choice of classes changes.
- Full `cargo nextest run -p victory-spirv-emit -p victory-spirv -p victory-shader -p victory-shaders`: 1122 passed, 94 skipped (126 s).

## For the main agent: what to measure (needs a warm per side)

`--ab-live 'plain,VICTORY_LICM_MIN_SITES=2,VICTORY_LICM_MIN_SITES=4'` (each keyed side its own warm), then `victory shader-stats <hashes>` for
regs / local / shared:

- `b2c93c42aec7b260 0c9f3d9ebbfdbfb6 e93df6716fe499af 88b0aa8822448623`
- the other shadowmask variants `7e89f4add3601622 48f5bc83236988ca 4cccd416edb80d20 0ded4f8853a9e352 41722aab93d7db2a 61e7a4f76d6e04b8 932b14b749039ca5`
- census winners `a55eff84*` (SpatialFilter_Separable), `92392312*` (CS_Visibility, watch the loads), `814e62c4*`, `4a5378f9*`, `70cd2610*` (the full 16-digit hashes are in the translator cache)

Read: SASS regs (expect 168 still), local B and shared B (expect them to drop), then GPU ms/frame of b2c in the A/B. If `=2` does not move
local/shared, the driver's allocation is not following our live ranges and the next lever is the 168 cap itself (fewer, larger kernels
split by loop) rather than selection.
