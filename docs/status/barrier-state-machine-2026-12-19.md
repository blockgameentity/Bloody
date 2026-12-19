# Why `f2a28c4c` / `ffdf73bd` ran as a per-lane state machine, and the fix (CPU only, 2026-12-19)

**Cause.** Not irreducible flow, not a multi-entry loop, not `s_cbranch_execz`: `emitter::barrier_flow::classify` returned
`Divergent`. Both programs (8x8x1, two `s_barrier`) start with the console's test of a uniform float,
`v_cmp_lt_f32 s0, s33, 0; s_and_b32 vcc_lo, exec_lo, s0; s_cbranch_vccnz end` (`s33` = a root-constant dword from
`s_buffer_load`). A VALU write taints its result, so the early-exit branch counted as lane dependent and both barriers were
control dependent on it -> `requires_machine_sync` -> machine (log line `structured emission refused ... why=Stage::Mesh requires
mesh_sync`, a generic text; it is `Divergent`, not a structurizer refusal). The structured form was always valid.

**Fix.** `VICTORY_BARRIER_SCALAR_CMP` (keyed, existed since 2026-12-19 as opt-in) is now **default on**, `=0` restores the old
classification. A compare/carry with no vector operand, no DPP/SDWA and workgroup-uniform scalar operands gives every lane the same
bit; EXEC only masks it. Needs a warm (translator source changed).

**Archive census** (`ARCHDIFF_BARRIER_CENSUS=1 cargo nextest run -p victory-spirv-emit barrier_census`): 2689 compute programs, 2 change
class (Divergent -> Uniform): `ffdf73bddb63bc03` CS_ScreenProbes_Inject, `f2a28c4c3a4cbe6f` CS_ScreenProbes_RadianceSpatialFilter.

**Static, wave 32** (`scripts/kernel-static`, before = `=0`, after = default):

| | lines | hottest loop lines | `OpSwitch` cases | global loads / trip | SPIR-V words (`ARCHDIFF_MACHINE_WHY`) |
|---|---|---|---|---|---|
| f2a28c4c before | 14,972 | 13,432 | 81 | 231 | 68,019 |
| f2a28c4c after | 10,996 | 1,783 | 0 | 13 | 49,228 |
| ffdf73bd before | 17,473 | 15,641 | 72 | 327 | 80,303 |
| ffdf73bd after | 15,514 | 4,884 | 0 | 81 | 71,049 |

**Proof.** `ARCHDIFF_PROD=1 ARCHDIFF_UNIT=64 ARCHDIFF_CFG_AB='VICTORY_BARRIER_SCALAR_CMP=1' ARCHDIFF_HASH=f2a28c4c,ffdf73bd ARCHDIFF_SEEDS=6
ARCHDIFF_PRINT_STEPS=1 cargo nextest run -p victory-spirv-emit cfg_ab --no-capture` (machine module vs the structured module a run now
loads, whole workgroup): RadianceSpatialFilter 6 of 6 seeds identical (registers 0 differ, 76 stores / 0 stores), simulator steps
2.18M -> 0.91M, 0.96M -> 0.31M, 0.33M -> 20k. Inject: 3 of 7 seeds identical, the rest differ only in the known "shuffle of an inactive
lane" UB note (different lane numbers, pre-existing, same on both sides), steps 3.17M -> 1.85M; both modules `spirv-val` clean. Unit test
`barrier_behind_a_scalar_compare_exit_is_structured_by_default`. No captured-data run (capture_wg is mesh-only).
New probe: `ARCHDIFF_MACHINE_WHY=1 ARCHDIFF_HASH=<h> ARCHDIFF_ENVS='VAR=v'` prints machine/structured, barrier class, blocks, words.
