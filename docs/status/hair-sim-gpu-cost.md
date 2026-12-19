# Hair simulation (`smh_sim_*`) GPU cost: static read, 2026-12-19 (CPU only, front G)

Sources: `target/loop/w122-ab/0-hole_probe-0/report.txt` and `w123-ab/0-plain` (`perf gpu`, `tax`), the console
programs (`victory shader-info --disasm`), the modules a run compiles (`guard_census` with `GUARD_CENSUS_DUMP`, wave 32,
`spirv-dis`), `scripts/kernel-static`, `cs_dump`. Nothing here was run on the GPU.

## The kernels (w122, top 40)

| hash | name | ms/frame | ms/bind | group | console instr | SPIR-V instr | DontInline calls (static / in loops) |
|---|---|---|---|---|---|---|---|
| `4105abc0ddf4ac32` | `smh_sim_3:CS_SolvePerVertConstraint` | 3.6 | 3.3 | 64x1x1 | 3332 | 12286 (3.7x) | 25 / **0** |
| `aae719f5892b1ff9` | `smh_sim_0:CS_CachePrevPosition` | 1.0 | 0.7 | 64x1x1 | 11 | 677 lines | 0 / 0 |
| `0e213b680396df48` | `smh_sim_0:CS_SolvePerSplineConstraint` | 0.8 | 4.1 | 8x1x1 | 1984 B | 2251 lines | 0 / 0 |
| `4411bf2b1c8762c9` | `smh_sim_3:CS_WavePerSplineConstraint_32` | 0.8 | 0.9 | 32x1x1 | 2816 B | 2774 lines | 0 / 0 |
| `3476ab1802095759` | `smh_sim_1:CS_SolvePerSplineConstraint` | 0.5 | 2.1 | 8x1x1 | 2880 B | 2949 lines | 0 / 0 |

Together 6.7 ms of ~87-103 ms GPU/frame. The 3.6 ms of `4105abc0` is 4 of 5.

## What the static read says

- **Not wave-size emulation.** `4105abc0` as compiled has no barrier, no workgroup memory and no subgroup op (the
  occupancy table's "ballotx3, shufflex2 / 3 barriers" is the console program; our module declares the
  capabilities and uses none). Its dispatch is one wave64 group = two host warps with nothing exchanged.
- **Not the guard calls in the hot loop.** `kernel-static`: the one big loop of `4105abc0` is 9703 SPIR-V lines with
  9 global loads and **0 calls** per trip (the resolves are hoisted, `VIEW_DIRECT` makes the loads inline). The same
  holds for the other four kernels. The 25 `DontInline` calls (`resolve_table_bounds_root`, `resolve_table_view_root`,
  `ptr_check_*reach`) sit in the 4.2k-line prologue and run once per thread. So the lead's guess (calls over the
  256 KiB cap) is **true but small for this family**: `4105abc0` is 265,708 B, 3.5 KB over the cap
  (`VICTORY_GUARD_INLINE_MAX_KIB`, 262,144), its expansion is only 15.5k instructions. The other four are 12-54 KB
  and already inline.
- **Legacy multiply expansion is the visible ALU cost.** The loop is a `switch` over constraint types (294
  selections) of f32 math. 335 `v_mul_legacy_f32` in the module are the exact expansion
  `(|a|<2^-126 || |c|<2^-126) ? 0 : a*c` (FAbs, 2 compares, or, fmul, select = 7 SPIR-V instructions, ~+3 SASS each);
  those are 669 of the 14.5k lines and 1498 selects. The lattice cannot go further: the
  operands are loaded f32 positions and products of them, and a product of two finite values is not provably finite.
  `VICTORY_LEGACY_ASSUME_FINITE=1` would take the module to 13,199 lines (-9 %), `=2` to 12,291 (-15 %), but it is **not
  safe for this solver**: it normalises vectors as `x * rcp(len)` and `len` is 0 for a degenerate constraint, where the
  console's `0 * inf` is 0 and IEEE gives NaN (hair positions would go NaN). Do not A/B it as a default.
  `VICTORY_LIFT_LEGACY_WIDE=1` (exact, opt-in) removes 80 of 669 lines in `4105abc0` and 10-12 in each spline kernel.
- **Occupancy** of the 8x1x1 / 32x1x1 members is already handled by `wg_fold` (default direct fold; `FOLD_SUBGROUP`
  opt-in for `4411bf2b`), see `occupancy-top40.md`.
- **What dominates is almost certainly memory, not ALU.** The loop body is ~10k SPIR-V lines but only 9 global loads per trip, and 3.3 ms is far more than the ALU of a
  4090 would take for any plausible vertex count (not measured: dispatch sizes are not in the report); the kernel has 60 vector memory ops and a 36-byte-stride UAV (`UsedResource` `Uav lower_bound 6 stride 36`), SRVs of
  stride 336 and two raw SRVs (bounds 73 and 20). Whether those views are host (PCIe) or VRAM is **not in any dump on
  disk**: no `[VIEWS]` block holds an `smh_sim_*` program (`kernel_views.py` says so for w45, w47, w108, w119, w121, b80).
  Same shape as `fa264909` (40 instructions, 3.9 ms host vs 0.046 ms VRAM).

## GPU runner: one load, then the A/B

1. Placement of the five kernels (one `--frame-dump` load, plain), then `scripts/kernel_views.py <frame-dump> <hash>` for each:

```sh
VICTORY_GPU_TIMESTAMPS=1 VICTORY_DUMP_VIEWS=4105abc0ddf4ac32,0e213b680396df48,3476ab1802095759,4411bf2b1c8762c9,aae719f5892b1ff9,top:40 \
  scripts/gpu ./target/release/victory-soak <w123 flags> --frame-dump --out target/loop/hair-views -- ./target/release/victory run <title.exe> --execute
./target/release/victory-soak --placement target/loop/hair-views
```

2. Live A/B (every side but the first is a keyed translator switch: warm first with `HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19
   ... --ab-live ... --ab-warm-only`, then the loads under `scripts/gpu` with `--ab-skip-warm`):

```
'plain,VICTORY_GUARD_INLINE_BUDGET=16,VICTORY_GUARD_INLINE_MAX_KIB=272,VICTORY_LIFT_LEGACY_WIDE=1,VICTORY_GUARD_INLINE_BUDGET=16;VICTORY_LIFT_LEGACY_WIDE=1'
```

   Read `perf gpu` rows `4105abc0`, `0e213b68`, `3476ab18`, `4411bf2b`, `aae719f5` per side. `BUDGET=16` inlines 12 compute
   modules over the byte cap (only `4105abc0` is in the w123 top 40); `MAX_KIB=272` flips 6 (`4105abc0`, `521df83f`,
   `627e7923`, `2bca053e`, `6f69c92d`, `f130843845f96dbe`): same effect on the hair kernel, one more A/B for `Gather_Classified_0`.
   Expected: 0 to 0.5 ms/frame from the inline (prologue only), 0.1-0.4 from WIDE; **anything larger needs the placement answer**.
3. Hair NaN check for any legacy-mul side: `passes.md` NaN/Inf columns of the hair/G-buffer targets and a close-up of hair.

## Tools changed

`crates/victory-shaders/examples/guard_census.rs`: a `MODEL <hash> <execution model> <bytes> <expanded> <driver code> <real calls>`
line (compute = 5; the `auto` cap is 262144 bytes) and `GUARD_CENSUS_DUMP=<dir>` writes each module as cached. 907 cached modules of
50-400 KB compressed were censused for the flip lists above.

## Not done, with the reason

- No emitter change: nothing found is both exact and measurable on the CPU; the exact legacy-mul lattice is at its limit
  for loaded f32 operands, and inlining touches only the prologue.
- Lead for someone with a GPU: `v_rcp_f32` is `OpFDiv 1.0 x` (87 in the loop of `4105abc0`; thousands across the archive). NVIDIA
  lowers a plain `OpFDiv` to the IEEE-rounded sequence; the console's `v_rcp_f32` is a 1 ULP approximation. A
  `FPFastMathMode AllowRecip` decoration (`SPV_KHR_float_controls2`; the device layer already reads `shaderFloatControls2`) would let
  the driver use `MUFU.RCP`. Not implemented: needs a device-feature bit in the SPIR-V cache key and a SASS or timing measurement
  that this machine cannot give offline.
