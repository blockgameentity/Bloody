# Screen-probe kernels: what the translation costs (2026-12-20)

Branch `t3/1d934bca`. CPU-only work; nothing here was run on the device.
Kernels: `151fe94a551b2bbe` RayBinning, `19f092b5c239b260` ActivateRays,
`e93df6716fe499af` Gather16 (SASS stats from `victory shader-stats`, w220).

## Summary

| kernel | native | SPIR-V | SASS / regs | what costs |
|---|---|---|---|---|
| RayBinning | 763 | 4,050 | ~4,800 / 80 / 0 shared | not ALU: two global atomics, one on a **host-memory** counter (placement) |
| ActivateRays | 74,594 | 414k | not measured (> 1 MiB SPIR-V) | module size: ~75 % of it is inlined cold typed-fetch decodes |
| Gather16 | 6,352 | 32k | ~23,360 / 168 / 112 B spill | legacy-mul expansion + hoisted resolved views live across the loop |

Only one safe, keyed reduction was found and implemented: `VICTORY_TYPED_COLD_PIN` (ActivateRays -48 % words).
RayBinning and Gather16 have no further translation lever that a CPU proof can justify.

## RayBinning: the atomics are global in the console too

Console code: 763 instrs, 32-thread groups, wave32, no LDS, no barrier, no cross-lane op. Dispatch 57,600 groups x 32 = 1.84 M rays.
Per ray: 1 `buffer_load_dwordx3`, 3 `buffer_load_format_x`, 6 `image_load`, 4 `image_sample_lz`, 2 `image_gather4_lz`,
~25 `s_buffer_load`, 3 `buffer_store_format_xyzw`, **2 `buffer_atomic_add`**. Two backward loops (depth raymarch), one
`image_sample_lz` + ~25 VALU per trip.

- `0xe04 buffer_atomic_add v12, v5, s[0:3]`: per-probe dword counter (index = ray>>7, value = quantised length 0..255), 14,400 x 4 B = 57,600 B (table1+0x1c0, VRAM pool). 128 rays share each address.
- `0x104c buffer_atomic_add v1(=1), v0, s[0:3]`, descriptor from `[s64:s65]+0x140`: the **480 B / 120-dword counter in host memory**, sharing a page with indirect args. Every thread (1.84 M) hits it once at the kernel's end.

Both are `OpAtomicIAdd` Device/Relaxed, 1:1 with the console (no fences added). There is no LDS version to port. The 3 ms is
serialisation of 1.84 M same-set atomics over PCIe on host memory, not translation: VRAM-shadowing that 480 B page gave 0.15-0.2
ms/bind vs 2.5-2.8 plain (w177/w180/w181, `docs/status/w136-w137-h3-2026-12-19.md`); subgroup-aggregating the atomics gave only ~0.26 ms (w157/158).
Translation overhead is ~0.2 ms (SPIR-V x5.3 of an ideal 0.034 ms). **Lever = placement** (keep that counter in VRAM; `VICTORY_VRAM_SHADOW` already covers GPU-written ranges, this one is title/CPU-visible), not the emitter.

## ActivateRays

Console: 74,594 instrs, scalar-heavy (11,258 `s_or_b32`, 2,453 `s_load_dwordx4`, 1,889 `buffer_load_format_x`, 1,377 `s_getpc/s_setpc`
pairs = constant far jumps, not switches), 1 atomic, 13 `ds_*`. Unrolled loop nest, 3600 groups x 32.
SPIR-V baseline: 2,098,388 words (8.4 MB), 493k disassembly lines, 292 loops (~270 are 22-line guard binary searches),
53 subgroup ops, 19 LDS atomics, no barriers. About 1,892 inlined copies of `typed_dec` (the cold code!=0 half of `typed_ld`),
made by `inline_loops`/`inline_expand`, are ~75 % of the module. `typed_unswitch` cannot take it (loops ~473k lines, 1,889 typed branches).

### Change: `VICTORY_TYPED_COLD_PIN` (default on, `=0` = old; keyed)

`emitter/typed_pin.rs`: in a **compute** module whose raw expanded size exceeds `VICTORY_TYPED_COLD_PIN_MIN_KINSTR` (default 60 = 60k instrs),
`typed_ld`/`typed_st` stay `DontInline` (joined to `inline_auto::pinned_ids`, and `inline_budget::expanded` counts a pinned callee as its call).
The code==0 plain 32-bit path stays inline at each access; only the code!=0 path becomes a call. Pixel/vertex/mesh untouched.
Registered in `emitter.rs` KEYED and `fast_cache.rs` PROBE_VARS (a re-warm is required).

Before/after (debug dump `ARCHDIFF_COST`):

| module | before | after |
|---|---|---|
| ActivateRays words | 2,098,388 | 1,083,810 (-48.4 %) |
| ActivateRays disasm lines | 493,083 | 287,841 (-42 %) |
| RayBinning, Gather16 | unchanged (below threshold) | unchanged |

Calls after: 1,928 `OpFunctionCall` (~1,889 `typed_ld` sites). `spirv-val`: VALID.

**Archive census** (`ARCHDIFF_PIN_CENSUS`, the 1,106 translatable hot compute programs, wave 32): **307 change**, words 206.2 M -> 201.7 M
(-2.2 % total). Median per-changed-program -2.2 %, max -48.4 % (ActivateRays); next: `CSComputeSkinningPed*Velocity` -12..-14 %
(4 programs), `CS_Primary_Shade*`/`CS_ShadeAlpha` -3 %, `CS_RaytracingResolve*` -2 %. No program grows.

**Risk (no device data):** a kernel whose hot loop really uses typed formats (code!=0) now pays a call per access. The skinning
kernels (`CSComputeSkinningPed*`, 4 programs) are the likeliest to read typed vertex data in a loop: A/B them first.
`VICTORY_TYPED_COLD_PIN=0` restores the old module.

### Proof
- `emitter/tests_typed_format/pin.rs`: threshold logic; pinned helpers stay `DONT_INLINE` through `inline_helpers`, module validates, simulated memory equal for every format code and element, pinned vs not.
- `spirv-val` on the pinned ActivateRays module.
- Full `cargo nextest run -p victory-spirv-emit -p victory-spirv -p victory-shader -p victory-shaders`: 1109 passed (incl. the keyed-switch audit).
- No archdiff whole-workgroup run: the change only keeps a function call where the body used to be copied; the sim test is the equality evidence.

## Gather16

Console 6,352 instrs, 8x4x1 group, indirect dispatch, 1,268 `v_mul_legacy_f32`, no LDS. SPIR-V 37,760 lines, 12 calls, 546 global loads;
inner loop ~32.6k lines / 486 loads / 0 calls; 211 `OpFDiv`, 2,929 `OpSelect`. 1,274 legacy muls: 233 lifted to plain, 1,041 expanded
(4 SASS each; NVIDIA reports FTZ32 = false so the `|x|<MIN_POSITIVE` test cannot be cheaper).
Function variables: 232 (104 int, 76 uint, 36 ulong, 16 resolved-view structs of 8 fields). These hoisted prologue values stay live
across the loop and are the likely cause of 168 registers / 112 B spill (console 112 VGPR). `VICTORY_LICM_REGS` 96/48/24 changes nothing
(37,760 -> 37,564 lines): the resolves are already in the prologue, outside any loop. Re-materialising the view fields inside the loop
would trade registers for loads of root-block words, which cannot be judged on the CPU; not implemented. The 8,320 B shared is not from
SPIR-V Workgroup variables (there are none): driver lowering of the subgroup ops.

## Measure after a re-warm (device part)
1. `19f092b5c239b260` ActivateRays: `victory shader-stats` with `--max-spirv-kib` above its (now ~4.3 MB) module; GPU ms/dispatch (baseline 1.4 ms) with `VICTORY_TYPED_COLD_PIN=1` vs `=0`.
2. Skinning controls: `fbbc5d5f246a65de`, `4a386dc3e85cd427`, `4ef91da76ee07f1b`, `90ca9ea3ce73db9d` (risk programs).
3. Unchanged controls: `151fe94a551b2bbe`, `e93df6716fe499af`. For RayBinning test placement of the 480 B counter page instead.
