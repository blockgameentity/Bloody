# 0008 — Ray tracing: translate the node test, do not map to Vulkan RT

- Status: accepted (stage 1 done)
- Date: 2026-12-03
- Relates to: `docs/fork-ray-tracing.md` (what the D3D12 fork learned),
  `docs/shaders.md`, decision 0004.

## What the title does (measured)

`victory shader-info --disasm shaders.rpf` (3.0M lines, whole pack):

- **716** `image_bvh_intersect_ray` (638) / `image_bvh64_intersect_ray` (78)
  instructions, in **64 compute programs, all `Cs`**: `rtdirectionalshadows`
  25, `indirect_diffuse_lighting` 13, `sr_tracing` 8, `indirect_light_probes`
  8, `shadowmask` 7, `deferred_tiled` 2, `GpuParticleCollision` 1.
  No graphics-stage or ray-tracing-pipeline program uses them; no ray-query
  or RT-pipeline construct exists in the pack.
- Traversal (stack in LDS, instance transforms, hit shading) is the title's
  own compute code over raw 40-bit addresses. Only the per-node test (one ray
  against one 64-byte box or triangle node) is hardware, and that is the
  instruction above.
- The BVH is built by `XboxBvhBuilder.dll` (guest code, 52 compute programs)
  in the console's native node format; the static world ships pre-built.
  The title calls the builder (`BuildRaytracingAccelerationStructureBatched2X`,
  `GetRaytracingAccelerationStructurePrebuildInfo`), never a D3D12 DXR API.

## Why not `VK_KHR_acceleration_structure`

The device has it (`VK_KHR_acceleration_structure` r13, `VK_KHR_ray_query`,
`VK_KHR_ray_tracing_pipeline`; `rayQuery = true`, NVIDIA), but:

1. The 64 programs would have to be rewritten as ray queries: their loops and
   the node format are not visible at the instruction level, so this means
   recognising and replacing the title's traversal, not translating it.
2. Inputs are not intercepted at a useful level: the title hands the builder
   geometry descs, but the builder (guest code) turns them into console nodes
   that the shaders and the pre-built static world (which never passes through
   the builder) read directly. A Vulkan AS built from the descs would cover
   only the dynamic part; the static world exists only as console nodes.
3. Decoding the console BVH into a Vulkan AS needs a decoder of the node
   format for every structure, redone as they stream and refit.

So the chosen design is the fork's: keep the builder and traversal as
translated compute, and emulate the one instruction (`victory-shader::bvh` is
the reference, with tests). Vulkan RT hardware could later *implement the
instruction* only if a console node could be mapped to a Vulkan AS, which it
cannot cheaply.

## State of the SPIR-V path (precompile, `--limit 1`)

The translator refuses these programs earlier than the node test: of 60
distinct program sizes carrying the instruction, 27 also appear among the
refusals; the first refused ops are `buffer_load_format_x` (typed buffer
load, the majority), `s_and_saveexec_b32/b64`, `v_bfrev_b32`,
`v_add_lshl_u32`, `s_mulk_i32`, `v_perm_b32`. So stage 2 is not the node test.

## Plan

1. **Done: the instruction is recognised.** `VICTORY_BVH_MISS=1` lowers
   `image_bvh*_intersect_ray` to the no-hit result (box node: all ones,
   triangle: `+inf,1,0,0`), checked against `victory_shader::bvh`. Off by
   default (the instruction is still refused). Measure: the bvh instruction
   is no longer a refusal reason once the programs get that far.
2. Make the 64 programs translate otherwise: `buffer_load_format_x`,
   `s_and_saveexec_*`, the rest above. Measure: number of the 64 that
   translate (list by `shader-info` size against `precompile`).
3. Emit the real node test in SPIR-V (four slab tests + sort for box nodes,
   watertight triangle test), 64-byte node loads through the physical-address
   path; test on the GPU against `bvh.rs` over the fork's 311 cases.
4. Let the builder programs run on Linux (`victory-gpu/src/dxr.rs` hook is
   Windows-only: the builder is guest code on Linux, so its dispatches already
   arrive; what is missing is the compacted-size answer, `VICTORY_BVH_SIZE_*`).
5. Title memory by raw address from compute (arena directory), as in the
   fork; then compare lit interiors against `VICTORY_AMBIENT`.

## Status, 2026-12-04 (later): steps 1 and 3 are done, CPU side only

**Step 3 landed first, from the other end.** `71d2e97` emits the real node
test in SPIR-V (`crates/victory-spirv-emit/src/emitter/bvh_node.rs`): the
four slab tests and the five-compare sorting network for a box node, the
watertight ray/triangle test for a triangle node, kinds 6/7 as all ones, and
the node's 26 dwords read once through the guarded physical address the
buffer loads already use. Behind `VICTORY_BVH_NODE_TEST=1`; with it off the
instruction is refused exactly as this record described.

It is **validated, never run on the card**: `spirv-val` accepts the module
translated from a program shaped like the title's own (a table root
parameter, the T# loaded into `s[8:15]`). Two things stand between it and
being on by default:

1. **The operand map is assumed.** Which address dword is the node pointer,
   the extent, the origin, the direction and its reciprocal is taken from the
   operand order the open-source Vulkan compiler uses for this instruction --
   11 dwords, exactly the count `gfx10::fields::names::image_addr_dwords`
   gives it, which is why the order is a defensible guess and not a fact. An
   R3 pass dump of one of the 64 traversal programs settles it; nothing else
   can, because the console documents neither the order nor the unit of the
   reciprocal.
2. **The programs are refused before the node test.** The paragraph above
   still holds: `buffer_load_format_x`, `s_and_saveexec_b32/b64`,
   `v_bfrev_b32`, `v_add_lshl_u32`, `s_mulk_i32`, `v_perm_b32` come first.
   Step 2 is therefore still the gate on anything actually lighting.

**The hardware is now asked for, and hidden on request.** `8038209` queries
`VK_KHR_acceleration_structure`, `VK_KHR_ray_query` and
`VK_KHR_ray_tracing_pipeline` in `crates/victory-vulkan/src/device/ray_tracing.rs`
and enables each only when the extension is listed *and* its feature bit is
true -- the rule PLAN §2.1 sets for every fast path. `VICTORY_CAPS_MASK`
names `ray_tracing` and `ray_query`, so the fallback path is measurable on
the card that has the feature. Nothing traverses a Vulkan acceleration
structure: the console node format is not one, and the decision at the top of
this file -- translate the node test, do not map to Vulkan RT -- is unchanged.

`VICTORY_BVH_RAY_QUERY` exists as the switch a ray-query lowering would sit
behind: it is in `victory-shader`'s emit switches, in the shader cache key
(so the two forms never collide) and on the panel beside RAY TRACING. It
changes no translation yet, deliberately: a ray query needs the console node
mapped onto a Vulkan acceleration structure, which is the thing this record
rejects as impractical for the *static* world. It stays useful for one case
worth its own measurement -- a structure the builder made from geometry
descriptors in a run, where the descriptors *were* seen.

## Plan (revised)

The order below replaces the one above; steps 1 and 3 are done.

1. **Done: the instruction is recognised** (`VICTORY_BVH_MISS=1`, the miss).
2. Make the 64 programs translate otherwise: the six ops above, in the
   order that unblocks the most programs. Measure: how many of the 64
   translate, by name (`cargo xtask shaders --rt`, if the xtask change lands).
3. **Done, CPU side:** the real node test, validated. Left: run it against
   the reference over the fork's 311 ray/node cases on the card, and settle
   the operand map with a pass dump.
4. Let the builder programs run on Linux (`victory-gpu/src/dxr.rs` hook is
   Windows-only; the builder is guest code on Linux, so its dispatches
   already arrive -- what is missing is the compacted-size answer,
   `VICTORY_BVH_SIZE_*`).
5. Title memory by raw address from compute (arena directory), as in the
   fork; then compare lit interiors against `VICTORY_AMBIENT`.
