# 0008 — Ray tracing: translate the node test, do not map to Vulkan RT

- Status: accepted (stage 1 done); **superseded in part by `docs/rt-plan.md`** (2026-12-12):
  reason 2 below is refuted. The static world reaches the builder through
  `RehydrateRaytracingAccelerationStructureBatched2X`, whose descriptions hold its geometry,
  and vodka builds host structures from them.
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

## Measured, 2026-12-04: the whole 64, and why none translates

The full pack translated once (`victory translate --list shaders.rpf`: 26,503
containers, 26,084 programs, **373 refusals**) and crossed with
`victory shader-info --disasm` to find the 64 `Cs` programs carrying
`image_bvh*_intersect_ray` (716 instructions) and the decoded instruction at
each refusal. Table: `target/loop/bvh-refusals.md` (gitignored).

**0 of 64 translate. All 64 stop on one reason, and it is not an
instruction:**

| first refusal | of the 64 | in what |
|---|---:|---|
| `resources: an address not from a root parameter` | **64** | 40 on `s_load_dword`, 24 on `global_load_dword` |

Every refused offset lands on an instruction boundary, and both instructions
dereference a pointer the resource tracker cannot trace to a root parameter —
the scalar path through SGPRs, the per-lane one through VGPRs. That is the
title's BVH traversal reading its node tree **by raw 40-bit address**: this is
step 5 of the plan below, reached long before the node test ever runs.

This corrects two things in the section above, and both mattered:

- **The six ops are no longer refusals anywhere in the pack.**
  `buffer_load_format_x`, `s_and_saveexec_b32/b64`, `v_bfrev_b32`,
  `v_add_lshl_u32`, `s_mulk_i32` and `v_perm_b32` do not appear as a first
  refusal for any program. Making those translate happened already; the
  programs were never blocked on them at the point this was measured.
- **The node test is not the gate, and neither is the emitter.** 360 of the
  373 pack-wide refusals are the resource tracker and 13 the emitter. Only
  two `emit:` reasons are worth anything here (`s_setpc_b64`, 5 offsets;
  LDS outside compute, 5), and neither occurs in a BVH program.

Pack-wide histogram of the 373, for the record: SGPR address 195 (all
`GS_VoxelizeGeneric`/`GS_TrailmapDeformData`), no-root-parameter address 73
(the 64 plus 9), descriptor from the first lane of computed VGPRs 38, address
from a phi 28, waterfall compares 15, descriptor joined by control flow 8,
descriptor neither loaded nor built 3, then the 13 emitter ones.

**So the next step is not a translator change at all: it is teaching the
resource tracker to accept a title address held in a register.** The fork
already solved this (`docs/fork-ray-tracing.md`: a directory with one entry
per 64 KiB of title address space), and `crates/victory-shader/src/resource.rs`
is where the refusal lives (`Tracer::address`, `why_no_base`). Clearing it
will shorten the table, not empty it: sibling programs that already clear it
stop later on `s_setpc_b64` and on a descriptor that is neither loaded nor
built.

Caveat on the measurement: it is each program's *first* refusal, which is the
right question for "what blocks this program" and the wrong one for "how
many ops are missing". The second becomes answerable once the first is gone.

## Correction, 2026-12-04: 24 translate, 40 do not

The two commits above had the count backwards. The survey's own summary
line is `40 of 64 RT program(s) refused`, and counting its per-program rows
gives **24 translated, 40 refused**. Recorded here because a wrong number
in a decision record is worse than no number: the git messages for
`caba7f4` and `bee92d4` read the polarity the wrong way and cannot be
edited, so this is where the right way round lives.

What is true, measured with `VICTORY_REGISTER_ADDRESS=1`
`VICTORY_BVH_NODE_TEST=1` and a fresh cache directory:

| | refused | translated |
|---|---:|---:|
| neither switch | 64 | 0 |
| `VICTORY_REGISTER_ADDRESS=1` only | 64 | 0 (first refusal moves to the node test) |
| both | **40** | **24** |

The 24 that translate: `CS_CollisionRaytraced`, `CS_DeferredGather_Mixed`
and its `_Wave32` and `_Shared` siblings, `CS_PPR_Raytrace`, five
`CS_ScreenProbes_TraceRays_*_ShaderBinning` programs, six
`CS_IrradianceCache_*` and `CS_GatherAlphaVBuffer*` ones, two
`CS_Primary_GatherVBuffer*`, `CS_TraceShadowRays_Full`, `_Fullres`,
`CS_RaytraceShadows_Mixed`, and three `RayBinning_ShaderBinning` programs.

The 40 that do not, and they are two causes rather than forty:

- **`a descriptor that changes in a loop`** (35 of them) -- every
  `rtdirectionalshadows` tiled and temporal shadow trace, plus
  `CS_ComputeClosestDepth`, `CS_LaserLightShadowRaytracing`,
  `CS_DeferredGather_Shared_Wave32`, `CS_RaytraceShadows_Shared` and three
  `RayBinning_ShaderBinning` programs. The descriptor's registers are
  redefined inside a loop, which the tracer refuses because it has no
  per-iteration value for them.
- **`a descriptor partly read from the first lane`** (5) --
  `CS_RTDistantShadowTrace32_Tiled`, its `LeakPlug` sibling, and
  `CS_TraceShadowRays_Checkerboard`, `_Eighth`, `_FullAdaptive`, `_Half`,
  `_Quarter`. A waterfall loop reads some descriptor dwords uniformly and
  others per lane.

Neither is the node test, and neither is the address tracker. Both are the
same class of problem the traversal's own code has: a descriptor the program
rebuilds as it goes. Taking the loop one is worth 35 programs at once.


## Status after this stretch (2026-12-04)

**The console's ray tracing translates by default.** `9df4a6d` turns on the
register-address path and the SPIR-V node test unless either is set to `0`,
after measuring both on the whole pack:

| | before | after |
|---|---:|---:|
| ray-tracing programs translating | 0 | **56 of 64** |
| of those, refused by `spirv-val` | -- | **0** |
| refusals in the whole pack (26,503 containers) | 373 | **269** |
| refusal reasons in the pack | 10 | 9 |

No reason appears that was not already there; `an address not from a root
parameter` (73) is gone. `VICTORY_REGISTER_ADDRESS=0 VICTORY_BVH_NODE_TEST=0`
restores the old behaviour exactly -- 10 reasons, 64 of 64 refused, every
count identical -- which is the fallback PLAN §19 requires and what a
comparison run still needs.

**What is still unproven, in order of what it costs a reader to assume it:**

1. **Nothing has run on the card.** The GPU guard refuses a GPU run this boot
   (11 faults, limit 2), so the node test's operand map -- which address dword
   is the pointer, the extent, the origin, the direction and its reciprocal --
   is still the order the open-source Vulkan compiler uses, not a measurement.
   An R3 pass dump of one traversal program, or one legal-screen run with
   `VICTORY_RT_VALIDATE=1`, settles it.
2. **The last 8 RT programs** (the `_Tiled` shadow traces) refuse on
   `s_setpc_b64 s[0:1]`: a handover to the next merged stage. That is a
   design decision -- either the emitter grows a continuation or those
   programs stay refused -- and it is not a one-line change.
3. **`VICTORY_BVH_RAY_QUERY` has no lowering.** It is a switch in the cache
   key and on the panel, ready for a ray-query path, and it changes nothing.
   The decision record says why (the console node format is not an
   acceleration structure) and names the one case worth measuring.

Checkpoint: `perf-loop.checkpoint` has the exact next step. The perf-loop
ledger hit its size quota at this point, so the last two measurements are
recorded here rather than in it.

## 2026-12-12: the miss is the default while we build no BVH

`victory_shader::bvh_miss`: with the `XboxBvhBuilder.dll` programs off (no `VICTORY_BVH_BUILDER=1` /
`VICTORY_BINARY_SHADERS=1`, the default) the bytes a traversal walks are not a structure we made, so
every node test is translated as the miss. `VICTORY_BVH_MISS=1` forces the miss, `=0` the real test
(`bvh_node.rs`); both cache keys name the answer, not the switches. Found on the way
(`archdiff::tests_rt_loops`): the real test's box half never entered a child (`FOrdNotEqual(x, x)` as
"is a number"; fixed), so GPU runs before this already answered every box node as a miss, and the
instance-node (kind 6) chains the program follows by pointer bits are not ended by any node-test answer.

## 2026-12-12: an unbuilt structure is an empty one (`VICTORY_AS_ZERO`)

The miss does not end instance (kind 6) chains: `0f82c70098f4c4df` reads its root node pointer from the
top level's header (dword 12, `+0x30`) and follows instance dwords 12-15 by pointer bits. With nothing
building structures, the destination of every build, rehydrate and copy kept the pool's stale bytes, and a
stale chain is bounded only by `cb[0x1ac]` or the emitter's loop bound. `victory-gpu/src/dxr_zero.rs` now
zeroes each destination's 64-byte header on the host right after the DLL's method returns, whenever the
builder programs are off (the wrappers are not reached when host RT answers the calls); `=0` keeps the old
bytes. `archdiff::tests_rt_header`: a stale instance chain laid over the garbage runs both sides to their
step limits (reference 27,320 trips in 5M steps, translation 16,034 loop entries in 20M); with the header
zeroed, 0-1 trips and 1-2 entries. Counters `dxr.zeroed`, `dxr.zeroed_bytes`, `dxr.zero_unwritable`,
`dxr.zero_skipped`.
