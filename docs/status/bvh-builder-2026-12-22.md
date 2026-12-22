# BVH builder correctness, 2026-12-22

CPU only: `XboxBvhBuilder.dll`'s 52 compute programs against the console ISA reference
(`emitter/archdiff/tests_bvh_builder.rs`). **The builder stays off** (`VICTORY_BVH_BUILDER`):
seven programs still differ and 46 comparisons cannot be modelled.

All 52 translate (`victory translate XboxBvhBuilder.dll`: 52 of 52, structured). All 52 take
their parameters from a spilled user-data table; the reference harness now lays that table
(`archdiff/spill_table.rs`), without which it compares noise.

## Two translator bugs, both fixed

1. **Stride of a descriptor the shader builds** (`built_stride.rs`, `VICTORY_BUILT_STRIDE`, on,
   `=0` old, keyed). The stride OR-ed into dword 1 was ignored; an `idxen` access stepped by its
   own size. `12b2118f` stored `dwordx3` at `index * 12` instead of `index * 64`: a write inside
   the right buffer at the wrong place, or past it where the element is smaller than the access.
2. **`v_cndmask_b32` on a constant mask** (`literal_mask.rs`, `VICTORY_LITERAL_MASK`, on, `=0`
   old, keyed). `s_mov_b32 s7, 0xaaaaaaaa` then a select took every lane, so each step of the
   `ds_swizzle_b32` prefix scans added lanes it should mask off. Scans give the radix sort and
   the node allocators their output offsets.

Both are general rules, so they also change title programs from `shaders.rpf` that match them.
How many was not counted. Both need a warm.

| comparison (156 cases) | mismatch | match | not modelled |
|---|---|---|---|
| harness table fix only | 27 | 83 | 46 |
| + built stride | 21 | 89 | 46 |
| + literal mask (host 32 and host 64 alike) | 10 | 100 | 46 |

## Is this the `INT_MAX` corruption?

Not proved. Both bugs send builder stores to wrong offsets, which is enough to write outside a
destination, but no run of the chain reproduces the title's `0x7fffffff7fffffff` words. The CPU
harness compares one program on synthetic data; it cannot run the DLL's dispatch sequence.

## Still different (all seven, same list at host 32 and 64)

| program | what differs | reading |
|---|---|---|
| `6ddfce0e` | store value; first at `v_and_b32 v2, s6, v5` after `s_not_b32 s6, s2` | a wave64 program reads half a lane mask as data through a `_b32` operation; `mask_words.rs` does not follow that. Real bug, not fixed |
| `f8096ded` | stores missing and extra; first at the scan tail under `exec = 0xffff0000` (`v_permlanex16_b32 fi:1`) | scan tail not translated exactly. Real bug, not fixed |
| `61039a3c` | stores missing and extra; first at `v_mul_lo_u32 v5, s32, v15` | `s32` wrong, cause not traced |
| `8c84ed7a`, `9ff3f2c3` | variables read before any store (whole program) | not traced |
| `fb2f403a`, `297b81aa` | scalar registers in one-lane mode only; whole workgroup matches | descriptor bookkeeping, harmless |

## Not done

- No runtime write-range guard for builder stores.
- Cost not measured or estimated from this tree. The fork's notes (`docs/fork-ray-tracing.md`,
  a 7900 XTX, dorm scene) put the builder at about 40 ms a frame, `CopyForBVHUpdate` 13.3 ms of
  it in 63 dispatches. Against 16.7 ms for 60 fps, on another card: an order of size only.

## A later GPU check

After a warm with the same environment, one load with `VICTORY_BVH_BUILDER=1` and ray tracing on
past 120 s (the old failures came at 45-64 s). With three real differences left, expect it can
still corrupt. Next: the half-mask read (`6ddfce0e`), then the scan tail (`f8096ded`).

Run: `cargo nextest run --release -p victory-spirv-emit builder_programs_match_the_reference
--no-capture` with `ARCHDIFF_WG_MAX=1024 ARCHDIFF_MAX_BYTES=300000`, `ARCHDIFF_HOST=32|64`;
`builder_first_divergence` with `ARCHDIFF_BVH_FIRST=1 ARCHDIFF_HASH=<hex> ARCHDIFF_LANE=wg`.

## Census over `shaders.rpf`: what the two switches change

`cargo run --release -p victory-shaders --example switch_census -- <shaders.rpf> <out.tsv>` (all cores; about
20 minutes, not the minute aimed for: the literal-mask predicate is loose and picks 20,581 programs).
It translates each candidate with the defaults and with the switch at `=0` (host wave 32) and compares the
SPIR-V.

| switch | candidates | translated modules that change |
|---|---|---|
| `VICTORY_BUILT_STRIDE` | 294 (an `idxen` MUBUF access through a descriptor built in the shader) | **0** |
| `VICTORY_LITERAL_MASK` | 20,581 (a `v_cndmask` on an SGPR, and some SGPR moved a constant) | **0** |

So neither switch changes any program of the archive: hair, skin, `TL_PS_*`, TAA, exposure, screen probes
and skinning are untouched. Both fixes act on `XboxBvhBuilder.dll` programs only (which are not in the
archive). No site with a built stride of 0 and `idxen` exists in the archive. 37 candidates fail to translate
with and without the switches (`VS_VoxelizeGeneric` and the like: stages not supported); they are compared
as equal failures, so the census says nothing about them.

Cross-check without translating (`switch_census <shaders.rpf> <out> --static`): 0 of the 20,581 candidates have
a `v_cndmask_b32` whose selector value is written by a move of a constant.
