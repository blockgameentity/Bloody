# Screen-probe GI chain: where the cost is (December 19, CPU only)

## TraceRays `7de70a3e`, w90 -> w92: dropped work, not a speedup
Evidence (`target/loop/w90-tiles-rw-ts`, `w92-tiles-rw-cpuopt`, same `overrides` banner):
- Same SPIR-V (`spirv_bytes=518104` in both logs); only the driver compile time differed (66 vs 17 ms).
- Plain (w88) 15.5 ms/frame, tiles read-only (w89) 15.8, tiles RW (w90) 9.3 (10-18 ms/bind per window).
  w92: 7.9 ms in one 5 s window (0.5 ms/dispatch, x15) and absent from every other window's list,
  whose cut-off is 11-17 ms for 13-34 binds, so < 1 ms/bind there.
- Its neighbours ran unchanged: EvaluateRayRequests 94-153 ms/window, RadianceSpatialFilter 40-80,
  ActivateRays 22-53, Inject 22-37, GenerateRayBins 12-20 in both runs. A 20-30x drop of one kernel with the
  same module and the same upstream work is an empty or short indirect grid (producer wrote through a tile
  the consumer does not read: ceiling-2026-12-17.md section 6), not a faster kernel.
- Counters cannot split it: `indirect.dispatch.{calls,nonzero,unread}` are run-wide (17.4 % non-zero in both).
  Needed next: log the TraceRays indirect args per bind (frame-dump of one tiles frame shows `words=[3332,1,1]` plain).

## Why Inject `ffdf73bd` and RadianceSpatialFilter `f2a28c4c` are slow in the emitter
Both are 8x8x1 (two console wave32) with `s_barrier` and an early exit
`v_cmp_lt_f32 s0, s33, 0; s_and_b32 vcc_lo, exec_lo, s0; s_cbranch_vccnz end`. `barrier_flow` calls that
branch divergent (an `Atom::Lane`), so the whole program runs as the per-lane state machine
(`structured emission refused ... why=Stage::Mesh requires mesh_sync`, a generic text; log shows blocks=72/81).
`VICTORY_BARRIER_SCALAR_CMP=1` (off, keyed) classifies the branch uniform and emits structured code.

Measured with the whole-workgroup simulator on the production modules (`ARCHDIFF_PROD=1 ARCHDIFF_UNIT=64
ARCHDIFF_CFG_AB=... cfg_ab`; before this the A/B ran `translate_with_registers`, which never emits the
state machine, so the 2026-12-12 "identical verdicts" compared structured with structured):

| module | words/insts off -> on | sim steps (sum of 64 inv.) seeds 7/8/9 off -> on |
|---|---|---|
| RadianceSpatialFilter, SCALAR_CMP=1 | 281,832 B -> 207,484; 13,431 -> 9,383 | 2.24M -> 0.94M, 0.99M -> 0.32M, 353k -> 21k |
| Inject, SCALAR_CMP=1 | 339,908 B -> 306,912; 16,111 -> 13,931 | 3.26M -> 1.93M, 2.76M -> 1.69M, 2.67M -> 1.63M |
| RadianceSpatialFilter, + COMPUTE_OPT=1 | 281,832 -> 177,004 B; 13,431 -> 7,857 | 2.24M -> 0.78M, 0.99M -> 0.27M, 353k -> 19k |
| Inject, + COMPUTE_OPT=1 | 339,908 -> 256,888 B; 16,111 -> 11,444 | 3.26M -> 1.67M, 2.76M -> 1.47M, 2.67M -> 1.42M |
| EvaluateRayRequests, COMPUTE_OPT=1 | 95,428 -> 85,380 B; 4,123 -> 3,610 | 22.8k -> 20.7k, 17.0k -> 15.5k, 96k -> 85k |

Memory/image results match (the Inject "mismatches" are the same pre-existing `shuffle of a lane that is
not active` UB note with different lane numbers on both sides). Structured sides carry no barrier note.
With subgroups scheduled apart (`ARCHDIFF_UNIT=32`) the machine form loses half the image writes
(32 vs 64 texels, "barrier N: 32 invocations wait, 32 ended without it"): the machine only matches the
structured form when the two host subgroups run in lockstep. That is a hazard of today's default, not proven
on hardware.
