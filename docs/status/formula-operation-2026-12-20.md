# Why `CS_FormulaOperation` (`2b1c348041e3c771`) is 24,680 SPIR-V instructions for 493 native, and the fix (CPU only, 2026-12-20)

**Short answer.** Two multiplied causes, and the first one is a classification bug:

1. `emitter::barrier_flow::classify` returned `Divergent` for a loop whose trip count every lane reads from the *same* address.
   The program went to the per-lane state machine (`requires_machine_sync`): two workgroup barriers plus atomics per machine
   step, and (in the old production module) **two complete copies of the body** (view-direct fast path and guarded path).
2. Guard/typed-format helpers are expanded **inline at every access inside loops** (`VICTORY_GUARD_INLINE_LOOPS`, on by default):
   about 68-76 % of the module's words. 26 typed stores x ~470 lines and 18 typed loads x ~300 lines.

Fix for (1): `VICTORY_BARRIER_UNIFORM_VALU` (keyed, **default on**, `=0` = old). Census: 2 of 2,689 compute programs change class.
Fix for (2) is not made (see "Not done").

## Where the words go (debug `cost_dump`, SPIR-V words, same hash)

| configuration | words |
|---|---|
| old (machine), default | 121,628 |
| old, `GUARD_INLINE_LOOPS=0` | ~36-38.6k |
| old, `GUARD_INLINE=0 PTR_CHECK=0` | 32,542 |
| new (structured), default | 152,635 |
| new, `GUARD_INLINE_LOOPS=0` | 36,388 |
| new, `GUARD_INLINE_LOOPS=0 PTR_CHECK=0` | 23,728 |
| new, `PTR_CHECK=0` | 84,111 |
| new, `LOAD_BOUNDS=0` / `VIEW_DIRECT=0` | 127,584 / 142,987 |
| new + `COMPUTE_OPT=1` | 100,825 |
| new + `COMPUTE_OPT=1 GUARD_INLINE=0` | 31,704 |

So: the native program is 493 instructions; the same program with calls kept outlined is ~36k words; **the inline expansion of guard
helpers is the 4x on top**. Expanded helper sizes (lines, after inlining): `typed_st` 153, `typed_enc` 135, `ptr_check_reach` 112,
`typed_dec` 92, `typed_ld_0` 82, `resolve_table_bounds_root` 77, `resolve_table_view_root` 71, `typed_ld` 40. Pre-expansion call sites:
`resolve_table_view_root` 26 (23 identical `(0, 96)`), `typed_st` 26, `typed_ld` 15 + 3, `resolve_table_bounds_root` 9, `typed_dec` 5,
`typed_enc` 4, `ptr_check_reach` 3. The state machine itself is small in size (2.2k words) and large in *executed* cost.

## Why it was `Divergent`

The program loads its loop counts with `v_mov_b32 v0, s1; buffer_load_format_d16_xyzw v[1:2], v0, s[8:11] idxen`: a uniform index and
a descriptor from `s_load`. The barrier loop at 0x290 is tested with `v_cmp_eq_u32 vcc, s56, v2`. `classify` tainted every VGPR write,
so any barrier loop whose test has a VGPR operand was lane dependent. Console: 1 `s_barrier`, no `ds_*`, no `v_movrel*`, 1024
threads (16 wave64s).

## The fix: `VICTORY_BARRIER_UNIFORM_VALU` (`emitter/barrier_uniform.rs`)

A VALU result, or a typed buffer *load*, is not lane dependent when:

- every source operand is untainted (`Inst::src_reads`, new: `reads[..src_reads]` are the instruction's own operands; the rest of
  `reads` is the implicit EXEC and the old values of written VGPRs);
- EXEC is the full wave (workgroup size a multiple of the console wave, so no partial last wave), traced through `s_mov` copies and
  phis as a greatest fixpoint; with a partial EXEC the old-VGPR tail counts too;
- not DPP, `v_mbcnt*`, `v_writelane*`, `v_permlane*`;
- for a load: not LDS, not TFE, its descriptor is an `s_load`/`s_buffer_load` result (known key: source values, offset, dword), and
  **nothing in the program stores or atomically writes through that same descriptor** (any store with an unknown descriptor or any
  FLAT store disables it).

The input-taint rule for SGPRs is also relaxed when the entry EXEC is full. Everything else stays tainted. The
assumption: two `s_load`s with the same source values and offset read the same words in every lane of the workgroup (the same
assumption the existing SMEM-uniform rules make); descriptors from different table slots that alias at run time and are written
by another workgroup mid-dispatch are not modelled.

Tests (`tests_barrier_flow.rs`): uniform-index load structured by default and `Divergent` with `=0`; thread-indexed load stays on the
machine; a load whose descriptor the loop stores through stays on the machine. Two older tests had a wrong premise under exact
analysis and were corrected (a counter starting at constant 0 under a full EXEC *is* uniform; `s_bcnt1 exec` is uniform for a
64-thread group, so that test now uses 96 threads).

## Result

`2b1c348041e3c771` (79 IR blocks), `ARCHDIFF_MACHINE_WHY=1`: `machine true -> false`. Static (wave 32, `kernel-static`-style):

| | lines | calls | global loads | barriers | LDS vars | loops | hottest loop |
|---|---|---|---|---|---|---|---|
| before (`=0`, machine) | 26,566 | 43 | 371 | 4 | 1 (8 B sync) | 35 | two machine loops: 7,733 lines/175 loads and 17,473/177 |
| after (default) | 33,135 | 19 | 488 | 2 | 0 | 68 | 14,414 lines, 219 loads, 0 calls |

The structured module is **25 % larger** (nodes the machine shared are duplicated, 31 resolve sites) and valid under `spirv-val`, but
it runs the body once per trip with 1 barrier instead of the machine's 2 barriers + atomics per step. It also drops the second full
copy. Do not read the line count as the cost.

**Whole-workgroup archdiff** (`ARCHDIFF_PROD=1 ARCHDIFF_CFG_AB='VICTORY_BARRIER_UNIFORM_VALU=0' ARCHDIFF_HASH=2b1c348041e3c771
ARCHDIFF_SEEDS=4 ARCHDIFF_PRINT_STEPS=1`, 1024 invocations; "off" = the structured module a run now loads, "on" = the machine):
simulator steps **732,160 (max 715 per invocation) vs 1,522,578 (max 1,623): 2.1x fewer**. Seeds 7, 8, 10 (the 4 seeds run were 7-10): the only difference is the UB note count: **the machine side** reports `barrier 2/3: 64 invocations wait, 960 ended without
it` (the machine's own re-entrant barrier waits on 64 invocations while the others finished), the structured side reports none.
Seed 9: the structured module "does not stop" under the simulator's 20M-step cap on that random data (counts read from random
memory are huge there; the machine was not run to the cap either) - same class as the existing random-count skips, not a mismatch.
Seeds 1-6 were not captured in the saved tail. No captured-data run (`capture_wg` is mesh-only).

## Census (`ARCHDIFF_BARRIER_CENSUS=1 cargo nextest run -p victory-spirv-emit barrier_census`)

2,689 compute programs, **2 change class (Divergent -> UniformLoop)**:

- `2b1c348041e3c771` `compute_graph_ops:CS_FormulaOperation`
- `b3667406f27a4b8e` `Scopes:CS_ComputeWaveform`

`b3667406f27a4b8e`: SPIR-V words 47,464 -> 57,564 (insts 2,091 -> 2,654), `machine false` with the fix, `spirv-val` clean.
**Not proven.** Its scalar loop (`s_cmp_eq_u32 s44, s7`, `s7 = max(readfirstlane(ceil(s42 * 0.001)), 1)`, `s42` from `s_buffer_load`) is
wave-uniform by reading the code, and the structured side runs 3,785,495 steps in every one of 1024 invocations with no UB note. But
`cfg_ab` seed 7 (`ARCHDIFF_STEPS=20000000`) **mismatches memory** against the machine, and the machine side reports
`barrier 2/3: 64 invocations wait, 960 ended without it` (machine steps 443M summed, max 7.17M, vs structured 3.88G, max 3.79M).
I could not tell whether the machine side was cut short by the simulator (the 960 ended invocations) or is wrong: runs with a
higher step cap (200M) took > 45 min and ended without a verdict (killed/timeout), and `exact_ab`'s native comparison could not be
run in time (it needs `ARCHDIFF_WG_MAX=1024`, and its A/B printed identical step counts for both sides, so that run is not evidence).
All 24 seeds with a small step cap "do not stop" (random loop counts are ~28k trips). **Treat `b3667406f27a4b8e` as unvalidated**:
compare its picture/output on the device before keeping the default, or set `VICTORY_BARRIER_UNIFORM_VALU=0` (which also returns
`2b1c348041e3c771` to the machine).

## Shared and local memory (the user's question on the driver stats)

- **Shared 45,072 B is not an emulation array.** The SPIR-V declares no LDS array at all in the structured module and only an 8 B
  (2 x u32) `compute_sync` array in the old machine module. The console program has no `ds_*` instruction and `rsrc2`'s LDS size is 0;
  `VICTORY_LDS_EXACT` (on) is irrelevant. 45,072 = 44 B x 1024 threads + 16: that is the driver spilling registers to shared memory
  (LocalSize 1024 caps registers at 65,536 / 1024 = 64, matching "64 regs"). **Inferred, not proven**; it should shrink with the
  program's register pressure, and the structured module has fewer live values across the (now single) loop.
- **Local 384 B is not a dynamically indexed register file.** No `OpTypeArray` in Function storage, no dynamic index, no `v_movrel*`
  in the console code. Candidates: driver spill, or struct-typed Function variables (old module: 19 `_struct_414` of ulong + 7 uint
  and 1 `_struct_1049`; new: 25 `_struct_1075` + 5 `_struct_472`) the driver did not promote. Unproven; needs the device.

## Not done (and why)

- **`VICTORY_COMPUTE_OPT=1`** shrinks the module 152.6k -> 100.8k words and the old one 121.6k -> 96.4k, but it is default off after an
  inconclusive A/B (`docs/status/w45-2026-12-18.md`) and affects the whole archive: not changed here.
- **Inline expansion of the guards is the real 4x**: per-access `typed_enc`/`typed_dec` are generic over every format (135 lines x 26
  sites); specialising them by the format the descriptor stamps (`VICTORY_TYPED_BRANCH`, opt-in) or keeping the helpers outlined for
  *cold* loop bodies would be the next lever. The census says this is a class (`typed_*` in loops), not 2 programs.
- **`VICTORY_GVN_LATE=1`** (new, keyed, **off**): a second `gvn::run` after `mem2reg` merges the identical hoisted
  `resolve_table_view_root(0, 96)` calls (22-23 per module). It saved only ~100 of 152,635 words, so it is not worth a cold SPIR-V
  cache for every program; left opt-in.

## Rollout

Translator source and both key lists changed (`VICTORY_BARRIER_UNIFORM_VALU`, `VICTORY_GVN_LATE` in `fast_cache.rs`, `emitter.rs`,
`key_audit_tests.rs`): **a warm is needed** (only the 2 programs above change their SPIR-V; the translator hash changes for all).
`=0` restores the machine.

**Measure on the device** (`victory shader-stats`): `2b1c348041e3c771` and `b3667406f27a4b8e`. Look at SASS instructions, regs,
local and shared bytes, then GPU ms/frame of `CS_FormulaOperation` (1.2 ms/frame at 13.2 fps).
