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
