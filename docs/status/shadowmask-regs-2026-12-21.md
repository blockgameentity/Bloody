# Why the big kernels build at 168 registers, and `VICTORY_LICM_VARS` (2026-12-21, CPU-proved only)

Branch `t3/dc090d3e`, after `docs/status/register-pressure-2026-12-21.md`. No game load, no GPU, no `victory shader-stats`: everything here is static
(translated SPIR-V, `scripts/spirv_pressure.py`, `spirv-val`, archdiff on the CPU, unit tests). **Nothing is measured on the device yet**: the list at the end is
for `victory shader-stats`.

## 1. Why exactly 168: a driver occupancy target, not our LocalSize

LocalSize of the four kernels (`OpExecutionMode %main LocalSize`, `MaximallyReconvergesKHR` on all): `b2c93c42` 4x8x1 (32 threads), `0c9f3d9e` 8x8x1 (64),
`e93df671` 8x4x1 (32), `88b0aa88` 64x1x1 (64). 32 and 64 threads give the same 168, so **it is not 65,536 / workgroup size**
(that would be 255 for one warp). The register tiers NVIDIA picks across the offline SASS table
(`sass-p3.tsv`: 168, 128, 96, 80, 40) are exactly `floor(65536 / (32 * W) / 8) * 8` for W = 12, 16, 20, 24, 48 resident warps per SM:

| regs | 40 | 80 | 96 | 128 | 168 |
|---|---|---|---|---|---|
| warps/SM | 48 | 24 | 20 | 16 | 12 |

168 is the **top tier: the driver aims at 12 warps/SM (3 per scheduler) and never gives one thread more than 65,536 / (12 * 32) = 170 -> 168 registers**.
A kernel that needs more spills; it is not a property of our translation and no SPIR-V mode changes it (no `maxnreg`, no launch-bounds equivalent in Vulkan).

The shared-memory spill confirms it: the spill region is sized so 12 warps still fit in the SM's 100 KiB of shared memory.
`b2c` 8,336 B x 12 CTAs of 1 warp = 100,032 B, `Gather16` 8,320 x 12 = 99,840, `Hair` 16,656 x 6 CTAs of 2 warps = 99,936, all <= 102,400 B.
So the demand of a 168-register kernel is `168 + shared_spill/(threads*4) + local/4` dwords: b2c 168 + (8,336 - 516 real LDS)/128 = 61 + 32 local = **261** (the
static estimator says 265); Hair 168 + 130 + 44 = 342 (estimator 254, less well matched). Two consequences:

- Below **~229 dwords** (168 + the 61 the shared region holds) the *local-memory* spill of b2c would be gone (`local_b` 128 -> 0), below 168 all of it.
- `CS_Prop_BatchNoCull` has 168 + 74 shared + 16 local = ~258 demand while the estimator says 124 (peak) / 44 (loop live-in): the estimator is blind to what the
  driver's *scheduler* does there (112 `OpAtomicIAdd`, 4,742 loads: it hoists and batches loads). Treat the estimator as an ordering tool for the
  shadowmask / Gather kernels, not as a predictor for Prop.

## 2. Where the excess state is (b2c, plain, estimator)

Peak 265 dw at line 13,143 of 36.5k. Live into the 26k-line loop: **110 dw** = 54 register-file variables + 19 extracts + 13 selects + a 5-dw resolve + misc;
**61 dw hoisted resolve structs** (13 classes of `resolve_table_bounds_root` from `licm.rs`) are defined at the loop top and live across it; the remaining ~94 dw
inside are the program's own floats (PCF taps, gathers, 20 `OpExtInst` temporaries). Checked and *not* the cause:

- LocalSize / split-wave state: b2c is one warp (4x8 = half a console wave64), no split plan.
- `Private`/`Function` arrays: none. The 175 `OpVariable`s are scalars (the emulated register file: 24 loop-invariant SGPR-like, 53 carried, 16 constant-only),
  the 12 struct variables are the inlined resolve results, the 16 `ulong` are `ptr_check_reach`'s binary-search accumulators (22-line loops, dead after).
  The only array is the 129-dword LDS (516 B) the program really has.
- EXEC/mask state: the estimator shows no 64-bit mask variable among the loop's live-in values (the 87 `GroupNonUniformBallot` results are read where made).
- The hoisted struct is 8 fields (9 dw); the loop reads {base (2), size-aligned or stride/count, reach} = 4-5 dw, which the estimator already counts. Fields 3/4/5 are
  cheap functions of field 2 (`-3`, `& ~3`, `/ stride`): rematerialising them would save ~1 dw per class at +1-2 ALU per site, not tried.

The real lever is the one the previous note found: **the 14 hoisted classes are each used in a narrow window of a 26k-line body** (35 in-loop sites, one dominating).
What it did not explain is why the hoist ran at all: `LICM trace` shows the cap (96) compared against `live_in_words=45` for that loop. The cap counts SSA
values only; the 54 dwords of register-file `Function` variables that the driver also keeps in per-lane registers were invisible, so it granted 51 dwords of room
(14 candidates, 13 live structs, 61 dw) on top of a loop that already held 110.

## 3. The change: `VICTORY_LICM_VARS=1` (default off, keyed)

`emitter/licm_vars.rs` (+16 lines in `licm.rs`): a backward liveness over the function's blocks gives, per loop header, the dwords of non-address-taken `Function`
variables read before written on some path from it; they are added to the loop's `live_in` before the cap is applied (`lives[]`). With the switch on and
`VICTORY_LICM_REGS` unset the cap is 128 (`VARS_REGS`; 96 was tuned for SSA-only counts). `=0` (default) is the old count. Registered in both key lists
(`emitter.rs` KEYED, `fast_cache.rs` PROBE_VARS) and `key_audit_tests.rs`: **a change needs a warm**.

The rule is the same *selection* the pass always made, with an honest pressure estimate: the hoisted code and every non-hoisted site are unchanged. A hoist that only
replaces an in-loop variable read by an SSA value costs the cap nothing (a three-variable loop under cap 5 still hoists all three: `tests_licm_regs`).

### Static before / after (kernel-static, wave 32; peak / biggest-loop live-in dw; global loads; lines)

| kernel | plain | `VICTORY_LICM_VARS=1` (cap 128) | `VARS=1`, `VICTORY_LICM_REGS=160` | `MIN_SITES=2` (previous note) |
|---|---|---|---|---|
| `b2c93c42` NoHair | 265 / 176; 334; 33,140 | **204 / 114**; 454; 35,807 | 214 / 125; 414; 34,739 | 238 / 149; 334; 33,142 |
| `0c9f3d9e` HairOnly | 254 / 166; 335; 42,231 | **193 / 104**; 471; 45,225 | 193 / 104; 471; 45,222 | 227 / 139; 335; 42,234 |
| `e93df671` Gather16 | 269 / 199 (loop peak 230); 537; 34,507 | 269 / 181 (**215**); **490**; **31,914** | 269 / 185 (216); 512; 33,194 | 269 / 199 (230); 533; 34,311 |
| `88b0aa88` Prop | 124 / 44; 139; 30,754 | unchanged | unchanged | 115 / 35; 158; 31,168 |

(`kernel-static` counts 343 / 344 / 546 / 152 loads for the same modules: different counter, same delta.) Both shadowmask kernels fall 61 dwords, to a peak that
sits under the ~229 line where b2c's local spill would vanish, and still above 168. They get +120 / +136 static loads (the resolves run where they are used instead of
once per loop entry). Gather16's *peak* does not move (its 269 is program state outside any hoist: 66 variable scalars, 44 selects, 29 extracts, 24 `ExtInst` live at
once) but the module is 7 % smaller with 47 fewer loads, because the unbounded hoist had been duplicating chains.

### Census, 305 hot compute programs of 1,500-9,000 native instructions (`census-hashes2`, `hot-shaders.txt`)

| | `VARS=1` (128) | `VARS=1`, REGS=160 | `MIN_SITES=2` |
|---|---|---|---|
| programs whose SPIR-V changes | 111 | 87 | 147 |
| estimated peak down / same / up | **75** / 35 / 1 | 53 / 33 / 1 | 50 / 91 / 6 |
| sum of peak change | **-973 dw** | -768 | -620 |
| sum of static global loads | +31 | +571 | +2,495 |
| sum of module lines | **-103,801** | -48,421 | +9,977 |
| programs estimated >= 229 dw / >= 168 dw (base 73 / 143) | 60 / 142 | 60 / 143 | 69 / 141 |

Largest moves at 128 (peak, loads): `75e5d4a9` TransmissionVolumetrics_Tiled_LocalLights 335 -> 289, loads 546 -> 391, lines 44.3k -> 27.6k; `276aff95`
GeneratePrecisionVolume 229 -> 176, -73 loads; `5b5e531f`/`a7b12c7d` lightAtlas 243 -> 218, -1 load, lines 41.1k -> 33.3k; `70cd2610` Cloud 203 -> 183 (+56 loads);
`298a2e62` Sky 174 -> 159 (+32); `4a83c5f4` ProjDecalResolve 219 -> 184 (+56). The 440 small programs (< 9,000 bytes of native code): 7 change (sum -29, +174 loads).
The only "up" is +1 dw. The cap 96 would also unhoist `CS_Prop_BatchNoCull` (152 -> 1,822 loads at 96, 936 at 112), which is why the switch's cap is 128.

### Proof

- `spirv-val`: every changed module of both censuses reports `valid true` in the archdiff table.
- archdiff A/B (`ARCHDIFF_CFG_AB='VICTORY_LICM_VARS=1' ARCHDIFF_FILTER=CS_GenerateShadowMasks ARCHDIFF_SEEDS=4`, seeds 7-10, wave 32): all 9 shadowmask
  programs `Match` with `valid true` (weak, as before: `stores: 0`, they diverge from the console model early). `ARCHDIFF_HASH=` e93df671 (stores 32),
  88b0aa88, 5b5e531f, 75e5d4a9, 276aff95, 298a2e62 (stores 64), 70cd2610, 4a83c5f4: every seed `Match`.
- Unit tests: `licm_vars` (liveness of a read-before-write variable, a variable stored first, a loop-carried one) and `tests_licm_regs`
  (`the_cap_counts_the_register_file_variables_live_into_the_loop`); the full `-p victory-spirv-emit -p victory-spirv -p victory-shader -p victory-shaders` run.
- `scripts/spirv_pressure.py` now answers a program with no loop (main peak only) instead of raising.

## 4. Why default off

Static evidence is a net win (peak down in 75 of 305 programs, 104k fewer lines, loads +31 in total), but it moves **loads into the loop of the #1 kernel**
(b2c +36 %, Hair +41 %, Sky +32, Cloud +56) and the estimator mispredicts Prop by 130 dwords. Whether 61 fewer live dwords beat 120 more L1-hit loads is a
device question. The driver would not report it for us: `regs` stays 168 whatever we do, the numbers to read are `local_b` and `shared_b`.

## 5. For the main agent: what to measure (needs a warm per keyed side)

`--ab-live 'plain,VICTORY_LICM_VARS=1,VICTORY_LICM_VARS=1;VICTORY_LICM_REGS=160'`, then `victory shader-stats` (regs / local / shared / sass_insts) on:

- `b2c93c42aec7b260 0c9f3d9ebbfdbfb6 e93df6716fe499af 88b0aa8822448623`
- other shadowmask variants `7e89f4add3601622 48f5bc83236988ca 4cccd416edb80d20 0ded4f8853a9e352 41722aab93d7db2a 61e7a4f76d6e04b8 932b14b749039ca5`
- the bigger movers `75e5d4a9ba704312 276aff95acea8f4e 5b5e531f1b3cf0ab a7b12c7db3d2b361 70cd2610f6002abf 298a2e624ec119c2 4a83c5f40b2f7365 ed3e821c3ad8861f`

Read: `regs` (168 expected), **`local_b` and `shared_b`** (prediction: b2c local 128 -> ~0, shared 8,336 -> ~5,000; Hair likewise; Gather16 unchanged apart from the
smaller module, `sass_insts` ~ -7 %), then GPU ms/frame of b2c and Hair in the A/B. If local/shared fall but ms/frame rises, the added loads cost more than the
spill, and the next lever is the resolve itself (rematerialise fields 3/4/5 of the struct; hoist only `reach`, the one expensive part, and let sites reload the
five descriptor words).
If `local_b`/`shared_b` do not move, the driver does not follow our live ranges and the lever is the program's own state (Gather16: 66 register-file variables + 44
selects live at once).

## Offline driver statistics, plain vs `VICTORY_LICM_VARS=1` (2026-12-21, `victory shader-stats --cold`)

| kernel | SPIR-V insts | regs | SASS insts (est) | local spill B | shared spill B |
|---|---|---|---|---|---|
| b2c93c42 Checkerboard_NoHair | 30,954 -> 33,301 | 168 -> 128 | 21,072 -> 23,408 | 128 -> 208 | 8,336 -> 6,288 |
| 0c9f3d9e HairOnly | 38,981 -> 41,619 | 168 -> 128 | 23,472 -> 25,736 | 176 -> 176 | 16,656 -> 12,560 |
| e93df671 Gather16 | 32,348 -> 29,998 | 168 -> 168 | 23,288 -> 21,736 | 112 -> 80 | 8,320 -> 8,320 |
| 88b0aa88 Prop_BatchNoCull | unchanged | 168 | 23,744 | 64 | 9,984 |

The shadowmask kernels drop to the next occupancy tier (128 regs, 16 warps) but run 11 % more instructions with no
less spill; Gather16 is a clean win. Not made the default; an `auto` rule (apply only where in-loop loads do not grow)
is being written.
