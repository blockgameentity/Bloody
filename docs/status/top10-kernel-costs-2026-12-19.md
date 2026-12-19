# Top-10 kernels of w141 plain: what each one costs, the generic levers, and the one implemented (CPU only, 2026-12-19)

Run: `target/loop/w141-ab/2-plain` (10.0 fps steady, GPU 77.9 ms/frame, 81 % busy). SPIR-V read from
`~/.cache/victory/cache/spirv-5215f69449db8189-w32-fc788-sf3f-il` (the exact modules the run loaded, rkyv entries cut with
`scripts/kernel_static.py cut`, `spirv-dis`), console code from `VICTORY_SHADER_ONLY=<hash> victory shader-info --disasm`, group sizes
and dispatch grids from `target/loop/w47-diag/frame-dump.txt`, ideal time = native instructions x threads / 41 T lane-op/s (RTX 4090 FP32,
100 % utilisation: a floor, real kernels reach 30-50 %).

## Per-kernel table

`own/exp` = entry-point instructions / with every helper expanded (`inline_budget::expanded`). `outl` = `DontInline` call sites the driver
sees as real calls (resolve = `resolve_table_{bounds,view}_root`, reach = `ptr_check_*reach`, typed = `typed_ld/dec`). `leg` = exact
legacy-multiply expansions (`OpSelect %float .. %float_0 ..`) / `v_mul_legacy_f32` in the console program.

| # | kernel | ms/frame (ms/bind) | threads x console instrs -> ideal ms | SPIR-V (tax) | own/exp | outl | leg | group / console wave / LDS / barriers | structure and hot loop | what dominates |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `151fe94a` EvaluateRayRequests_RayBinning | 2.20 (2.20) | 57,600 x 32 = 1.84 M x 763 -> 0.034 | 4,059 (5.3x) | 3.6k / 8.7k | 0 (all `Inline`; 13 resolve, 5 view, 3 typed ld, 3 st) | 40 / 27 | 32x1x1 / w32 native / 0 / 0; folded k=2 by wg_fold | structured; two 126/149-line loops, 0 loads, 0 calls | **not ALU** (x5.3 expansion = 0.18 ms): 65x over the ideal. 4 atomics + typed stores into GPU-written views: placement / latency |
| 2 | `fa264909` ComputeDerivedLightClusters | 2.17 (2.86 x0.8) | 23,400 x 64 = 1.5 M x 40 -> 0.0015 | 1,040 (26x) | 0.5k / 3.0k | 0 | 0 / 0 | 64x1x1 / w64 native (two host warps, nothing exchanged) / 0 / 0 | structured, no hot loop | **placement**: gate g14_real, the real module, all views VRAM 0.046 ms vs live placement 3.91 ms. Per-thread dependent chain root -> table -> view words -> typed ld/st |
| 3 | `b2c93c42` GenerateShadowMasks_Checkerboard_NoHair | 1.98 (1.99) | 57,600 x 32 = 1.84 M x 6,177 -> 0.28 (x5.4 = 1.5) | 33,525 (5.4x) | 34.0k / 35.3k | 5 sites outside loops (7 resolve, 2 reach, typed) | **881 / 811** | 4x8x1 / w32 native / 516 B (129 words) / 0 (176 subgroup ops: ballot 87, shuffle 63) | structured, 41 loops; main loop 31.5k lines, **407 global loads, 0 calls** per trip (console: 52 s_buffer_load + 88 s_load_x4 + 38 x8) | **ALU-bound**: measured 2.0 ms is 7x the native floor. 811 of 6,177 console ops are `v_mul_legacy_f32`, all lowered to the exact 7-op expansion (881 selects = 6.2k of 34k lines); 87 regs caps residency at ~23 of 48 warps |
| 4 | `c56a2e3d`+`2b015763` PS_CompositeNMBNoise (4K) | 1.87 (1.92) | 8.29 M px x 1,325 -> 0.27 (x5.2 = 1.4) | 6,824 (5.2x) | 6.3k / 9.2k | 12 resolve + 10 `typed_dec` + 4 `typed_ld` + 4 reach, all `DontInline` | 192 / 172 | pixel / - / 0 / 0 | one loop (guard search), straight-line | **ALU-bound**: measured 1.9 ms = 1.3x the x5.2 estimate. Helper bodies are 47 % of the per-pixel instructions; 12 of the 12 resolves compute an integer `UDiv` (element count) that 1 of them reads |
| 5 | `5fff6d1e`+`7989d90b` light proxy | 1.75 (2.1 x0.8) | draw | 85,619 (9.6x) | 87.7k / 101.9k | 59 resolve bounds + 30 resolve view + 11 typed_ld + reach, all `DontInline` | 1,860 / ? | pixel / - / 0 / 0 | 75 loops (light loops 3-5.6k lines), 996 global loads | per-pixel light loop: helper share 16 %, legacy 1,860 selects (~13k lines of 88k) |
| 6 | `f2a28c4c` RadianceSpatialFilter | 1.74 (1.73) | 14,400 x 64 = 0.92 M x 1,442 -> 0.03 (x8.9 = 0.27) | 12,860 (8.9x) | 13.0k / 19.1k | 0 (`Inline`, 39 root reach, 19 resolve) | 232 / 220 | 8x8x1 = two console w32 / 524 B / 2 barriers | **per-lane state machine**: `OpSwitch` of 81 cases in a 13.4k-line loop (barrier_flow calls the early-exit branch divergent), 231 global loads | **not ALU**. Machine form = ~2x the dynamic steps and +35 % size (`screenprobes-2026-12-19.md`: 2.24 M -> 0.94 M sim steps with `VICTORY_BARRIER_SCALAR_CMP=1`) |
| 7 | `8a807bf7` GenerateMaterialMasks | 1.72 (1.72) | 57,600 x 64 = 3.69 M x 3,119 -> 0.28 (x3.4 = 0.95) | 10,744 (3.4x) | 10.9k / 13.8k | 18 resolve + 2 reach + typed, outside loops (prologue) | 415 / 400 | 64x1x1 / **console w64 on host w32** = 2 subgroups with LDS exchange (512 B, 4 barriers; console ballot x3, shuffleXor x4) | structured, one 22-line guard loop | **ALU-bound**: 1.8x the x3.4 estimate; prologue helpers 27 % of instructions, legacy 415 selects, the split-wave exchange |
| 8 | `606e9bee`+`000d0757` VS_TiledLighting + TL_PS_NoDir_PBR_MATERIAL_STANDARD | 1.55 (1.55) | tiles | 13,835 (4.2x) | 13.3k / 18.1k | 27 resolve + 10 root reach, all `DontInline` | 610 / ? | pixel | two 6.9k-line light loops (58 + 56 loads) | helper share 27 % of the per-pixel instructions (prologue before the loop) |
| 9 | `1272562a` CS_ZeroOperation | 1.15 (0.121 x9.6) | 3.9 k thr x 17 -> 0 | 593 (35x) | 0.1k / 1.1k | 0 | 0 / 0 | 64x1x1 / w64 | one loop | **latency**: 121 us for 61 groups. Root block -> table -> descriptor words -> typed store, one chain per thread, store into a host/mixed view |
| 10 | `30c0886e` Gather_Classified_2 | 1.13 (1.46 x0.8) | indirect 860 x 32 thr, 13.2k-line raymarch loop | 15,854 (4.9x) | 16.2k / 18.5k | 14 resolve outside the loop | 534 / ? | 8x4x1 / w32 / 0 / 0; console VGPR 141 | structured; 13.2k-line loop with **244 global loads, 0 calls** per trip | per-lane raymarch loop: loads and registers, not calls. Not folded (indirect) |

`e93df671` GatherRaymarchedLocalLightsClassified16 (1.10 ms): 33.5k-line loop, 496 loads, 0 calls, 1,278 legacy selects; 6 resolve outside loops.

## What the table says

* **Two populations.** #1, #2, #6, #9 cost 10-1000x their ALU floor: ALU is not their limit (latency of a per-thread
  root -> table -> view chain, atomics, host/mixed views, the state machine). #3, #4, #7, #8 sit within 1.4-7x of the floor with 3.4-5.4x
  expansion: they are instruction-bound, and *what* is expanded decides.
* **Hot loops are clean.** Every loop of the top ten has 0 `OpFunctionCall`s (resolves hoisted, `VIEW_DIRECT`, loop-only inlining above
  the cap). The `DontInline` calls are in prologues (compute: once per thread) or, for pixel shaders, *are the per-pixel work*.
* **Pixel and vertex modules never inlined anything**: `auto` covered compute (and mesh); `gfx` was opt-in and never A/B'd.
  1,097 pixel + 230 vertex modules in the cache hold **28,126 outlined helper call sites**. Helper bodies are 47 % (#4), 27 % (#8, #7
  prologue) and 16 % (#5) of the instructions per thread.
* **Wave-64 emulation (#7)**: `[64,1,1]` console wave64 programs are two host subgroups; the ballot / shuffle-xor / barrier exchange is
  LDS traffic (512 B, 4 barriers) but the kernel is 3.4x native overall; not the first lever.
* **Typed formats**: #1/#2 have 3 loads + 3 stores each (all `Inline`), #4 has 10 `typed_dec` calls, one per channel (the
  `VICTORY_TYPED_BRANCH` opt-in converts per kind, -47..-54 % simulator steps per access; never A/B'd live).
* **LDS is exact** everywhere (`VICTORY_LDS_EXACT`): 512-528 B declared, none at 64 KiB.

## Ranked generic levers (static estimates; nothing here is measured on a GPU)

| rank | lever | reaches | static effect | status |
|---|---|---|---|---|
| 1 | **inline the helpers of pixel/vertex modules** (implemented, below) | 1,327 modules, 28.1 k outlined call sites; #4 #5 #8 | per-pixel instruction cut = the dead fields (UDiv, format, reach) the driver can now drop + no call boundary (guard off = SASS -22 %, spills -43 % in sass-quality-findings; replay compute inline -38 % frame) | **done, default on, `VICTORY_GUARD_INLINE_GFX_BUDGET`** |
| 2 | exact legacy multiply is 7 ops (`|a|<min`, `|c|<min`, or, mul, select): ~+3 SASS per mul on 13 % of the console ops of #3 #4 #7 #6 | 18-21 % of the entry-point instructions of #3, #4, #7 | cannot be made cheaper *and* exact (needs both zero tests); the lattice proves none of them (loads, samples, constants are "nothing known") | opt-in exists: `VICTORY_LEGACY_ASSUME_FINITE=1` (`AddZero`, keeps zero signs; **not NaN-safe**: hair solver normalises `x*rcp(len)` with len 0, see `hair-sim-gpu-cost.md`), `LIFT_LEGACY_WIDE` exact, -1 % lines. Never A/B'd |
| 3 | per-lane state machines (`f2a28c4c`, `ffdf73bd` Inject: 2.66 ms of the top 40) | 2 of the 28 top-40 computes | sim steps -58 % on RadianceSpatialFilter, -35 % Inject | `VICTORY_BARRIER_SCALAR_CMP=1` opt-in, CPU-proved, never A/B'd |
| 4 | placement of GPU-written views (#1 #2 #9) | the "not ALU" population | g14: 3.91 -> 0.046 ms for `fa264909` | the tiles/shadow work; w138 says cutting host *reads* alone did not move ms: writes and mixed seams remain |
| 5 | compute above the 256 KiB byte cap: `VICTORY_GUARD_INLINE_BUDGET=100` | #3 #7 #10 #e93df671 prologues (all <= 40 k expanded) | small (prologue only, hair-sim doc: 0-0.5 ms) | opt-in |
| 6 | `VICTORY_TYPED_BRANCH=1` | #4 and every typed access | -47..-54 % steps per access | opt-in |

## Implemented: pixel/vertex helper inlining by expanded size (`VICTORY_GUARD_INLINE_GFX_BUDGET`)

`inline_auto::apply` (default `VICTORY_GUARD_INLINE=auto`): a pixel or vertex module whose entry point expands to at most `<kinstr> x 1000`
instructions with every helper inlined gets `Inline` helpers (control words only, the module computes the same bits); default 150, `=0` =
the old behaviour (pixel/vertex `DontInline`). Above the budget the loop-only inlining applies as it does for compute. `VICTORY_GUARD_INLINE=gfx`
keeps its byte cap. Keyed in both lists (`victory-shaders` `emitter.rs` KEYED, `fast_cache.rs` PROBE_VARS), so the SPIR-V cache and the warm
see it.

Static, 3,060 cached modules (`guard_census`, `MODEL` lines): pixel 1,097 modules, 1,063 with real calls (26,236 call sites), all
within the budget (expanded p50 9.2 k, p90 31.6 k, max 101.9 k); vertex 230, 180 with calls (1,890 sites), max 29.3 k. Code the driver compiles
grows x1.24 for pixel (15.13 M vs 12.20 M instructions, worst module x3.04), x1.75 for vertex (small modules). Hot examples (own -> expanded
instructions, outlined call sites before -> after): PS_CompositeNMBNoise 6.3 k -> 9.2 k (30 -> 0), TL_PS_NoDir_STANDARD 13.3 k -> 18.1 k
(39 -> 0), light-proxy PS 87.7 k -> 101.9 k (106 -> 0), VS_PassthroughComposite 4 -> 0, VS_TiledLighting 5 -> 0.

Proof (CPU): all 1,327 cached pixel/vertex modules with their `DontInline` control words flipped exactly as `inline_helpers` does (4,443
helper functions) pass `spirv-val --target-env vulkan1.3` (0 bad); unit tests (`tests_mesh_probe.rs`: budget off leaves pixel/vertex alone,
default inlines them, `gfx` unchanged, budget parsing); `cargo nextest run -p victory-spirv -p victory-spirv-emit -p victory-isa-ref -p victory-shaders`:
1033 passed. The module's arithmetic is untouched, so there is nothing for archdiff to compare: the risk is the driver (compile time,
register allocation), which only a live A/B reads. Expect the cold warm of graphics libraries to take ~20 % longer.

## Runner commands (a keyed change: warm first)

```sh
# 1. warm both sides, CPU, off the GPU lock (new default = inline; side 2 = the old behaviour)
HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19 ./target/release/victory-soak \
  --ab-live 'plain,VICTORY_GUARD_INLINE_GFX_BUDGET=0' --ab-warm-only --max-rss 20480 --out target/loop/w142-gfx -- ./target/release/victory run <title.exe> --execute
# 2. the loads (same flags as w141, GPU timestamps on by default in --ab-live)
scripts/gpu ./target/release/victory-soak --ab-live 'plain,VICTORY_GUARD_INLINE_GFX_BUDGET=0' --ab-skip-warm --window --max-rss 20480 \
  --out target/loop/w142-gfx -- ./target/release/victory run <title.exe> --execute
```
Read per side `perf gpu` rows `c56a2e3d+2b015763` (1.87 ms), `5fff6d1e+7989d90b` (1.75), `606e9bee+000d0757` / `+ed39f2d0` (1.55 / 0.66), the
whole-frame GPU ms/frame, `shader stats` registers if `VICTORY_SHADER_STATS=1 VICTORY_GPL=0` is added, and the compile times of the A/B
(first-bind translations and bind->compile latency are in the side's report). Expected: 0.3-0.6 ms off the three named rows each, 2-5 ms/frame over
all pixel shaders; a regression would show as longer compile latency (worse `pending`) or more registers.

Second A/B once the first has run (all existing opt-ins, none ever measured; each is keyed except where noted, so one more warm):
`'plain,VICTORY_BARRIER_SCALAR_CMP=1,VICTORY_GUARD_INLINE_BUDGET=100,VICTORY_TYPED_BRANCH=1,VICTORY_LEGACY_ASSUME_FINITE=1'`. The last one
changes bits (zero meeting infinity or NaN): look at the NaN/Inf columns of `passes.md` and the hair before believing its ms.
