# CS_ScreenProbes_ActivateRays translation tax: 65 % of the module was code no path reaches (2026-12-21)

Status: **CPU-proved only.** Static, no game load, no device, no `victory shader-stats`. Whether the driver compile gets
faster and whether GPU time moves is **not measured**; the list at the end is for the main agent.

Kernel `19f092b5c239b260` `indirect_diffuse_lighting:CS_ScreenProbes_ActivateRays` (1.4-2.1 ms/frame, one dispatch).
Console 74,594 RDNA2 instructions. Wave 32 host (`VICTORY_HOST_MAX_WAVE=32 VICTORY_HOST_WAVE=32`), tools:
`cs_dump` (`CS_DUMP_CONTAINER=1`, the whole-container entry a run uses), `VICTORY_EMIT_CENSUS=1`, `scripts/spirv_mix.py`,
`spirv_dups.py`, `kernel_static.py stats`, `spirv-val --target-env vulkan1.3`.

## Where the 215k instructions came from

Before (main `69500612`): 4,225,248 B, 281,960 SPIR-V instructions (215,217 by the `tax` rule that counts function-body
instructions without labels/merges, matching the brief's 215,251), 17,400 conditional branches, 46,382 blocks, one
`main` of 278,347 instructions plus 9 helper functions.

### 1. Constant branches and the code behind them: 182,210 of 278,952 instructions (65 %)

8,745 of the 17,400 `OpBranchConditional`s (6,025 `%true`, 2,720 `%false`: **50 %**) test the literal constant. They are
the console CFG after the structurizer's block duplication and flag variables (`OpStore %54927 %int_1` ... `OpLoad`,
`OpIEqual %int_1`) went through the builder's forwarding and `reg_opt` (the same 17,400 branches and the same dead mass
exist with `VICTORY_SPIRV_REG_OPT=0`: 316,981 insts, 210,588 dead): the condition folds, the arms never go. A reachability
walk over the module with the constants folded (`reach.py`): `main` 278,325 -> **96,115** reachable instructions, 46,326
-> 12,746 blocks. The dead arms hold whole copies of the typed loads: **1,888 `typed_ld` call sites, 443 of them live**
(77 % dead), and the inlined guard helpers (`inline_expand` copies helper bodies into every loop site, dead ones too:
287 `OpLoopMerge`, 141 after).

Nothing prunes them: `dead_branches::fold` only bypasses *empty* selections, `compute_opt_ssa`'s "constant selection
pruning" is opt-in (`VICTORY_COMPUTE_OPT=1`) and left all 17,398 branches in place when tried, and the driver gets 4 MB of SPIR-V to parse and number (the module is in the warm's
slowest list at ~180 s).

### 2. The emit census (`VICTORY_EMIT_CENSUS=1`, before any post-pass, dead arms included)

Console 66,445 counted instructions -> 348,726 emitted (5.2x), of which 65 % ends in dead arms, so per-opcode rows cannot
be split live/dead; the ablations below do that for the live module.

| console op | console | emitted | per site | note |
|---|---|---|---|---|
| `s_load_dwordx4` | 2,453 | 115,291 | 47 | the one descriptor at `table0+0x640` re-read per access, guarded |
| `buffer_load_format_x` | 1,889 | 98,234 | 52 | 3-D grid neighbourhood reads, `idxen`, typed (format code) |
| `s_or_b32` | 11,258 | 41,078 | 3.6 | bounds-flag ORs of the unrolled loops |
| `s_add_i32` | 4,701 | 27,814 | 5.9 | index arithmetic + SCC overflow |
| `s_and_b32` / `s_mul_i32` / `s_andn2_b32` | 4,121 / 3,960 / 2,083 | 10,218 / 8,878 / 8,349 | 2-4 | |
| `s_cmp_lt_i32` / `_eq_u32` / `_gt_i32` | 2,048 / 2,023 / 1,753 | 6,144 / 6,136 / 5,259 | 3 | SCC + flag |
| `v_mov_b32` / `s_brev_b32` / `v_readfirstlane_b32` | 6,242 / 2,115 / 1,987 | 4,089 / 2,115 / 1,936 | ~1 | |
| `v_mul_legacy_f32`, `image_load`, `buffer_store_format_xyzw` | 126 / 27 / 9 | 1,071 / 777 / 1,187 | | |

The kernel is integer address math over a 3-D grid: after the fold the effective mix is `int_alu` 14.5k, `var_ld_st` 14.4k,
`compare` 10.2k, `select` 5.6k, `ctrl` 4.1k, `bool_alu` 2.5k, `float_alu` 1.7k, `mem_global` 1.6k, `tex` 66.

### 3. The listed duplication families (switch ablation on the old module, 19f092b5, `cs_dump`, whole-module instructions, base 281,960)

| switch | result on the old module | verdict |
|---|---|---|
| `VICTORY_TYPED_UNSWITCH=0` | -1,082 insts, 287 -> 284 loops | does not fire on the hot loop (127k lines, far above `_MAX` 16000); one tiny loop unswitched |
| `VICTORY_GUARD_INLINE=0` | -43.7k (-15.5 %), calls 1,923 -> 2,194 | the 4.2 MB module is over the auto-inline cap (256 KiB) so the guard helpers are *not* inlined as a class, but `inline_expand` / loop-call expansion copy them into every loop site: 270 of the 287 loops are inlined helper searches |
| `VICTORY_LOAD_BOUNDS=0` | -43.2k (-15.3 %) | same inlined bounds checks |
| `VICTORY_PTR_CHECK=0` | -26.4k (-9.4 %), phi 2,064 -> 40 | guard |
| `VICTORY_TYPED_FORMAT=0` | -84.0k (-29.8 %), calls 1,923 -> 32 | the typed sites |
| `VICTORY_ROTATED_LOOPS=0`, `VICTORY_LANE_EXACT_LOOPS=0/1`, `VICTORY_RESOLVE_LICM=0` | 0 | not involved (no state machine: `machine false`; `GVN_ROOT=0` +68) |
| two-armed image ops | `tex` 66 instructions | not involved |

After the fold (below) the same ablations on the 71,185-instruction module: `TYPED_FORMAT=0` -26.8k (**38 %**: 443 live typed
sites x ~60), `GUARD_INLINE=0` -17.4k (24 %), `LOAD_BOUNDS=0` -16.9k (24 %), `PTR_CHECK=0` -12.0k (17 %),
`TYPED_UNSWITCH=0` -0.9k. These overlap and do not add.

## The change: `VICTORY_FOLD_CONST_BRANCHES` (default on, `=0` = old module, keyed)

`emitter/const_branches.rs`, run after `reg_opt` in `post_licm::finish` (so no inlining / unswitch / budget decision sees a
different module: an experiment folding before `typed_unswitch` and the inliners gave the same module, 71,545 vs 71,185),
then `dead_calls::run` and `reg_opt` again until nothing folds (at most 4 rounds):

* `OpBranchConditional <true|false literal> A B` becomes `OpBranch <live>`; its `OpSelectionMerge` goes with it
  (an `OpLoopMerge` stays, the header may end in `OpBranch`);
* blocks no folded edge reaches are deleted; one a *kept* merge or continue names stays as `OpLabel; OpUnreachable`;
* a loop none of whose reachable blocks branches back to its header loses its `OpLoopMerge` (plain code);
* phis lose the pairs of predecessors that no longer branch to their block; `OpName`/`OpDecorate*` of deleted ids go;
* a value defined in a deleted block cannot be used by a surviving one (the use would need the definition to dominate
  it, but every path to the user survives the fold), so nothing is rewritten;
* `OpSwitch` is followed for reachability using the selector's integer width; a function with an unknown width, or an
  opcode the id table does not know in a deleted block, is left whole.

Registered in `emitter.rs` KEYED, `fast_cache.rs` PROBE_VARS and `key_audit_tests` (needs a warm; read per call, so the
archdiff A/B flips it in-process).

## Numbers

### 19f092b5, static, `spirv-val --target-env vulkan1.3` valid on both sides

| | `=0` | `=1` |
|---|---|---|
| bytes | 4,225,248 | **1,437,324** (-66.0 %) |
| instructions, whole module | 281,960 | 88,355 (-68.7 %) |
| body instructions (tax rule) | 215,217 | **71,185** (-66.9 %; the console has 74,594) |
| `main` instructions / effective (`spirv_mix`) | 278,347 / 160,356 | 84,742 / 55,300 (-65.5 %) |
| conditional branches (constant ones) | 17,400 (8,745) | 4,136 (0) |
| blocks / `OpPhi` / `OpLoopMerge` | 46,382 / 2,064 / 287 | 10,073 / 619 / 141 |
| `OpLoad` / `OpStore` | 14,301 / 37,985 | 6,291 / 9,837 |
| calls (`typed_ld`) | 1,923 (1,888) | 478 (443) |
| hot innermost loop (lines / effective) | 127,671 / 74,190 | **38,543 / 25,262** (-66 %) |
| hot loop: calls / global loads | 907 / 2,019 | **232 / 800** |
| outer loop: lines / calls / global loads | 268,155 / 1,889 / 4,114 | 77,385 / 444 / 1,501 |

These are *static* per-body numbers. The executed path is unchanged (the dead arms never run), so loads/instructions per
executed trip do not change; what shrinks is the code the driver parses, numbers, allocates registers over and keeps in its
I-cache footprint. `VICTORY_COMPUTE_OPT=1` on top: a further -9.8 % (64,244 body insts), not part of this change. 

### Archive (`prologue_census`, wave 32, 25,889 modules, `scripts/heavy` exclusive, `=0` vs default, same binary)

* 195 refused both sides (the known GS "I/O not supported"), **no new refusal** (every module passes the translator's own
  validation).
* **7,297 modules change** (Cs 848, Ps 6,444, Ms 2, Vs 3); **0 grow**, 18,592 byte-identical.
* Over the changed modules: words 720.9 M -> 696.7 M (-3.3 %), instructions 142.7 M -> 136.8 M (-4.1 %); median -3.4 %,
  mean -4.3 %, best -90.7 %. Whole archive: words -1.95 %, instructions -2.40 %.
* By size of the old module (instructions, changed ones): `<1k` 1,265 modules -1.2 %, `1-10k` 3,188 -5.0 %, `10-50k` 2,084
  -4.3 %, `>=50k` 760 -3.8 %. Modules of 2 MiB or more: 181 -> 126; of 1 MiB or more: 753 -> 741.
* Largest cuts: `19f092b5` ActivateRays 215,494 -> 73,081 (census counts), **`80bde45d873a79e8` ActivateProbes
  91,114 -> 37,198 (-59 %)**, **`219a73b6ce4f6867` ActivateProbesTarget 89,187 -> 35,290 (-60 %)** (same chain),
  `6adeb2d2d5c75216` (decal-trail raycast) -46 %, `341380b7904c3c9e` -48 %, the four `bvh_skinning` Ped velocity kernels
  (`90ca9ea3ce73db9d`, `4ef91da76ee07f1b`, `4a386dc3e85cd427`, `fbbc5d5f246a65de`) -17..-21 %, `ps_light_proxy_conservative`
  `7989d90bd6d04b9c` -11 %, `e8304d77c6dc1a7d` (`CS_RaytracingResolve`) and three of its size (`5b08fb99`, `5cfa847a`, `0a4c908f`) about -7 %.
* Largest relative cuts: particle `ptfx_PS_Transmission*` pixel programs (`92111fb86086a784`, `c09a19e6c407ff0a`,
  `9da7cf4e15d0a662`, `850c5b30138dec49`, `8b35d794208a71d5`...) 8,055 -> 752 (-90.7 %) and siblings: almost all of the
  program was behind constant branches.

## Proof

* `spirv-val` passes on 19f092b5 both sides, on all 25,889 census modules through the translator's validator, and in the
  unit tests.
* `cargo nextest run -p victory-spirv-emit -p victory-spirv -p victory-shader -p victory-shaders`: **1,154 passed**
  (1,147 + 7 new in `tests_const_branches.rs`: true/false arm with a trimmed phi and a deleted name; run-time condition
  untouched; a loop without a back edge becomes plain code; `while (true)` keeps its merge and the unreachable exit stays an
  `OpUnreachable` stub; a dead arm with its own merge; no constant, no rewrite; all validated).
  `key_audit_tests` pass with the new switch in both lists.
* One existing test changed meaning: `tests_mesh_alloc::early_export_and_divergent_barrier_wait_for_the_alloc_point` used
  `s_cmp_eq_u32 0, 0` as its "divergent" branch, i.e. a constant whose skipped export is dead code; it now compares two
  SGPRs (`CMP_RUNTIME`) so the test keeps its intent.
* archdiff A/B (`ARCHDIFF_CFG_BASE='VICTORY_FOLD_CONST_BRANCHES=0' ARCHDIFF_CFG_AB='VICTORY_FOLD_CONST_BRANCHES=1'
  ARCHDIFF_LIMIT=300 ARCHDIFF_SEEDS=2`, first 300 compute programs, 1,732,844 registers compared): **300 of 300 valid, 0
  mismatches**, 567 seed runs `Match`, 33 `Skip` (the unfolded side's module "does not stop" in the simulator within its
  step budget). 68 of the 300 programs change (insts 4,362,727 -> 4,224,604 over the sample); **all 136 seed runs of those 68
  match**. **19f092b5 itself is not covered**: its unfolded module does not stop in the simulator on any of 3 seeds, so its
  equivalence rests on construction (exact fold of a literal condition), the validator and the 68 changed programs above.

## Not done (ranked by static estimate on the live module)

1. The 443 live typed sites (~27k insts, 38 %): each is `code = format_word(view); if (code != 0) { typed_ld } else
   { plain }` with its own bounds check on both arms; all 443 read one descriptor, so one hoisted code value decides every
   site. `typed_unswitch` would take it as one decision but is capped at 16,000 loop instructions (the hot loop is now 38.5k
   lines); raising the cap doubles a 38k-line loop. A merged single-bounds-check form (load once, decode only when the code
   is non-zero) is the cut that does not duplicate; it needs `typed_ld`'s two-dword/d16 forms folded in.
2. Guard share on the live module: `LOAD_BOUNDS` 24 %, `PTR_CHECK` 17 %, helper inlining 24 % (not additive).
3. `VICTORY_COMPUTE_OPT=1` -9.8 % more on this kernel (CSE, bool-int round trips); opt-in today, not validated archive-wide.
4. Upstream of this change: why the structurizer emits 65 % of this kernel as flag-guarded copies that fold to constants
   (node splitting of the console's `s_getpc/s_setpc` jump chains). A fix there saves translator time and memory; the output
   would be the module this change produces.

## Re-measure on a device (translator hash changed: warm per side)

`victory shader-stats` through `scripts/gpu` after `warmd`; `19f092b5` needs `--max-spirv-kib 2048` (the folded module is
1.4 MB; the old one, 4.2 MB, was skipped at the default 1024) and `scripts/heavy`. Compare `=0` and `=1` for `regs`,
`local_b`, `shared_b`, `sass_insts` (expect the same: dead code is what the driver already dropped), the **compile time**
(`warm slow #N` ms; was ~180 s for 19f092b5) and the **peak RSS of the warm** (20 GB class), then GPU ms/bind.

`19f092b5c239b260 80bde45d873a79e8 219a73b6ce4f6867` (screen-probe chain), `6adeb2d2d5c75216 341380b7904c3c9e`,
`90ca9ea3ce73db9d 4ef91da76ee07f1b 4a386dc3e85cd427 fbbc5d5f246a65de` (bvh_skinning), `e8304d77c6dc1a7d`
(`CS_RaytracingResolve`), pixel `7989d90bd6d04b9c 92111fb86086a784 c09a19e6c407ff0a 9da7cf4e15d0a662`.

## Reproduce

```sh
CS_DUMP_CONTAINER=1 VICTORY_EMIT_CENSUS=1 VICTORY_HOST_MAX_WAVE=32 VICTORY_HOST_WAVE=32 HEAVY_JOB_MAX=12G \
  scripts/heavy nice -n 19 scripts/shell target/release/examples/cs_dump <shaders.rpf> <out> 19f092b5   # =0 for the old module
VICTORY_FOLD_CONST_BRANCHES=0|1 VICTORY_HOST_MAX_WAVE=32 VICTORY_HOST_WAVE=32 RAYON_NUM_THREADS=8 HEAVY_EXCLUSIVE=1 HEAVY_JOB_MAX=12G \
  scripts/heavy nice -n 19 scripts/shell target/release/examples/prologue_census <shaders.rpf>              # archive census
```
