# RT traversal and consumer shaders, 2026-12-22 (CPU only, nothing run on a GPU)

Branch `t3/ray-tracing-traversal`. `docs/rt-plan.md` holds the ray-query design; this file holds what the archive and
the kept runs say today.

## What stands between us and `VICTORY_RAYTRACING=on` in a live load

`on` is already the settings default; `scripts/load` pins `off`. With `on` today the title branch patch is not applied,
the skipped consumers run, the builder's programs stay dropped, `VICTORY_AS_ZERO` (default on) zeros structure headers,
and every node test is a miss (`victory_shader::bvh_miss`). So a load with `on` should be loadable, but **the picture has
no ray-traced effect**: nothing is occluded and nothing is hit. Unknown until a load:

- which walker variants the title creates with RT on (no kept run has it on);
- the compile cost of `CS_RaytracingResolve_*` (about 200 programs, never compiled while skipped);
- what the no-hit light looks like, and the GPU ms of the traversal and resolve passes.

For RT that draws something, in order:

1. ~~Wire the ray-query walk into the emitter~~ Done for 160 of the 256 shadow walks, off by default (section 6).
2. **Site tables for the other 44 walkers** (GI, VBuffer, shadow mask, distant shadows, particles). This is the large part.
3. **Host structures proven live** (`VICTORY_HOST_RT=1`): lifetime and ordering are fixed on paper and in
   tests (section 7); left are title allocation release tracking, footprint, one full game load.
4. Lift the skip and the default once a live A/B shows lit shadows and GI.

Never use `VICTORY_BVH_BUILDER=1` for this: it corrupts title heaps (AGENTS.md).

## 1. Inventory

`cargo run -p victory-shaders --example rt_walks -- <shaders.rpf>`: **64 programs hold a node test, 716 node tests.**

| effect | programs | node tests | site table | created in w232 (RT off) |
|---|---|---|---|---|
| rtdirectionalshadows | 25 | most of the 716 (8-72 per `CS_RTShadowTrace32*`) | 20 | 4 distant (`566e9b8f`, `65ca5bc4`, `29aac272`, `13274efd`) |
| shadowmask | 7 | 2-8 | 0 | Checkerboard `f2c83cc9` |
| indirect_diffuse_lighting | 13 | 1-10 | 0 | `7de70a3e` TraceRays RayBinning |
| indirect_light_probes | 8 | 1-8 | 0 | `7a724c7f`, `3e239f11`, `09db0e75`, `f5ee6f5f` |
| sr_tracing | 8 | 3-14 | 0 | `b999ee05`, `0f82c700` |
| deferred_tiled | 2 | 2 | 0 | `de0eb520` LaserLight |
| GpuParticleCollision | 1 | 1 | 0 | `7428c920` |

- Console size: 539 to 46,666 instructions. The `CS_RTShadowTrace32*` are the big ones (8k-47k); GI walkers 1k-11k.
- All 64 translate (miss form): `cargo xtask shaders --rt --wave 32 <dir with shaders.rpf>`, **0 of 64 refused**. Run without
  a device (float controls 0) and without `spirv-val` (`VICTORY_RT_VALIDATE` unset), so driver compile and module
  validity are not proved. The 14 created in w232 are 60 KiB to 1.1 MiB of SPIR-V.
- Preset: w232 created no `CS_RTShadowTrace32*`. Whether that is the preset or the RT-off branch is not known.
- `CS_RaytracingResolve_*` (about 200) consume hit results and hold no node test.

**What `off` removes** (`pc_graphics.rs`): the title branch at RVA `0x546d67d` is patched, and compute programs named
`CS_RaytracingResolve*` or `CS_RTShadowTrace*` are skipped. `CS_RTDistantShadowTrace*`, the shadow mask, GI, probe
and reflection walkers still run, and miss.

## 2. Correctness of the emitted node test

`emitter/bvh_random_tests.rs` runs the emitted module in the simulator against `victory_shader::bvh::intersect`
(the reference): 1,500 seeded cases with 16-byte loads and 400 with dword loads, node kinds 0-7, both opcodes
(`0x0e6`, `0x0e7`), sorted and unsorted, NaN, inf, ±0, ±FLT_MAX, zero direction. Guard off.

- **Found and fixed:** a NaN inverse direction clamped to `+FLT_MAX`; the reference and GPURT give `-FLT_MAX`.
  No switch: it changes only that input, on the real node test path, which is off by default.
- Not covered by the reference, so not proved: hardware rounding and the order of tied box hits. A null or
  guard-refused box node reads zeros and may "enter" a box through the origin, in both.
- The title's descriptor (from `f2c83cc9`, `7de70a3e`, `09db0e75`): box sort on, box grow 0, triangle barycentric
  return mode.

## 3. Cost per node test

`VICTORY_BVH_LOAD4` (keyed, default on, `=0` old): a node is read as aligned `uvec4` loads.

| per node test | console | ours, dword loads | ours, 16-byte loads |
|---|---|---|---|
| memory loads, box16 or triangle | inside 1 instruction | 16 | 4 |
| memory loads, box32 | inside 1 instruction | 28 | 7 |
| whole test module: loads / access chains / pointer converts / instructions | - | 103 / 85 / 9 / 1298 | 58 / 25 / 21 / 1243 |
| guard checks | 0 | 1 | 1 |
| instructions | 1 | about 160 SPIR-V ALU for box16 (estimate) | same |

**Expected ms/frame today: 0.** The path does not execute while the node test is a miss and the builder is off.
The cut matters only for emulation, so the next instruction-level cut was not made.

## 4. Hardware ray query: yes

Emulation needs the console's own BVH, so the title's builder programs, which corrupt memory today; and the D3D12
fork measured 13.3 ms of builder plus 24 ms of traces (`docs/fork-ray-tracing.md`, another machine) against a
16.7 ms frame. The design is `rt-plan.md` sections 2-4. The points asked here:

- **BLAS/TLAS:** the four builder imports are answered by the host device; geometry is read in place; console vertex
  format 16 and index format 53 are decoded by our passes; D3D12 and Vulkan instance records are the same 64 bytes,
  so only the BLAS address and two flag bits are patched.
- **Instance masks and flags:** carried in the instance record unchanged; each walk's own mask and ray flags go into
  `rayQueryInitialize` (`CS_TraceShadowRays` of the shadow mask: flags `0x14`, mask `0xD5`; the `CS_RTShadowTrace32*` walks use flags `0x4` or `0x204 | cull` and masks `0xE5` and `0xA0`). A missing BLAS gets mask 0.
- **Custom any-hit:** a `Proceed` loop per walk, candidate body cut from the original program, confirm or not,
  capped at the walk's own `0xFFFF` passes.
- **Held twice:** nothing for inputs and structures once the title's arena is our buffer (phase B); in phase A the
  arena is untouched memory unless an import pins it. Decoded inputs are transient.
- **Refit:** an update goes to a fresh destination and only when `update_compatible`; TLASes rebuild each time.
  Refit cost in ms is **not measured**.
- **Fallback:** without ray query (Pascal) RT stays off with the title's no-hit light and `VICTORY_AMBIENT`;
  emulation stays a research switch. The Deck has ray query.

Not implemented here beyond what already existed: it is not small.

## 5. Loads from off to on

Each step needs the one before it to be clean (no Xid, no watchdog, no `D3D12 XDXR Error`).

1. `scripts/load --warm rt-miss VICTORY_RAYTRACING=on -- --dump-at 60,90`. Read: the walker hashes in
   `hot-shaders.txt`, refusals and unbound families in `report.txt` `blocker`, `gpu-time-all` for the walkers and
   `CS_RaytracingResolve*`, lit % and the dumps against an `off` run.
2. `scripts/load --warm rt-host VICTORY_RAYTRACING=on VICTORY_HOST_RT=1`. Read: the `rt-plan.md` "first live run"
   list (`host ray tracing: ...`, `dxr.*` counters, footprint; `dxr.over_budget`, `alloc_failed`, `unpublished`,
   `views_no_cell`, `views_async_compute` should be 0). Walkers still miss: this proves builds only.
3. `scripts/load --warm rt-query VICTORY_RAYTRACING=on VICTORY_HOST_RT=1 VICTORY_BVH_RAY_QUERY=1 -- --dump-at 60,90`,
   against step 2. Read: the `rt_cut:` lines in the log (which programs were cut; none means the title created none of
   the 20 shadow or 14 listed programs of sections 6 and 10), Xid, the walkers in `gpu-time-all`, and the shadow targets in the dumps.

## 6. The shadow walks as ray queries (`VICTORY_BVH_RAY_QUERY`, off, keyed in both lists)

`rt_sites::cut` rewrites a walk that matches its table into a query loop, keeping the title's candidate body;
`emitter/rt_ops.rs` and `rt_steps.rs` lower it. A walk that does not match keeps the console form, which misses on a
host structure; a device without ray query gets the console form everywhere. Method for new tables: `rt-plan.md` 6.

- **Wired: all 20 programs, 160 of 256 walks.** The 96 left are all in `*Tiled*` programs (half of each one's walks):
  a VGPR the walk writes is read later (`rt_cut` names it). Probably lanes that are disjoint by EXEC, which the
  liveness pass (`cut/live.rs`) does not prove. A program with walks left traces only part of its rays.
- **Structure:** the walk's own view in root parameter 1. Under `VICTORY_HOST_RT=1` `dxr_view` puts a cell's address at
  slot +16 and `STRUCTURE_MARK` at +12 (section 7). The query is initialized only if the mark is there and the cell
  holds a structure; otherwise the walk misses. Ray flags and mask come from the table.
- **Proved on the CPU:**
  - 20 of 20 modules pass `spirv-val` at vulkan1.3 and 1.4, 160 `OpRayQueryInitializeKHR`.
  - Switch off: the 64 walkers and 266 other programs are byte-identical to the build before this work (the same 2
    translate errors on both), with the device's ray-query bit stated. (Measured before section 7; not rerun.)
  - `archdiff/tests_rt_cut.rs`: walk 0 of `928ff181` against the console walk on 2,000 random two-level structures
    through a software query, 0 differences; leaving out any of its five outputs is noticed.
  - `archdiff/tests_rt_sim.rs` (section 8): the lowered SPIR-V of all 160 cut walks, run.

## 7. Structure lifetime, build order and budget (`dxr_record`)

A structure view never holds a structure's address. Its slot (+16) holds the address of one of 8,192 permanent
8-byte cells (`cells.rs`), one per title address, never given to another and never freed.

- **Write:** the queue writes the cell in stream order, after the build (`AccelCommand::Publish`: build writes ->
  transfer, update, transfer write -> compute reads). A refused or failed structure, a destroy, or async compute
  writes or reads 0. The walk reads the cell through a marked slot only, and traces only a non-zero value.
- **Free:** a replaced or destroyed generation goes to the replacing submission's flight and is dropped when the
  card has passed it (`submit/life.rs`). A top level holds its bottom levels.
- **Fail closed:** what a cell names moves only when its write command was recorded (`submit/life.rs`). A pass left
  open, an unrecorded stream, a lost publish in a joined build or a failed submit keep the named generation alive.
- **Slots:** none is ever restamped, so copies in root tables and title rings stay right.
- **Budget:** `VICTORY_HOST_RT_BUDGET_MIB` (default 1536) over structures, scratch and inputs. Past it the structure
  is not made, its cell reads 0 (`dxr.over_budget`).
- **Counters:** `dxr.{views_stamped,views_no_cell,views_async_compute,over_budget,alloc_failed,unpublished}`.
- **Tests:** `dxr|accel|rt_|structure|cells|life|storage|ray` filter, 297 of 297 then; dropping the old generation
  early and narrowing the after-build barrier to the build stage each fail the test aimed at them.
- **Not proved:** anything on a device; builds on the compute lane under async compute are dropped; vertex data made
  on another queue relies on the title's own semaphores; pending builds are resolved on the graphics lane only.

## 8. The lowered walks, run (`rt_sim_walks_match_the_console`, `#[ignore]`, needs `shaders.rpf`)

`emitter/sim/rayq.rs` gives the SPIR-V simulator ray queries (Vulkan's rules: t min exclusive, flags, invalid use
panics). The test cuts one walk at a time, translates it, runs the module, and compares with the console
interpreter on the same memory. `RT_SIM_SEEDS=8`:

- **160 walks, 3,360 runs, 1,156 hits, 1,338 node loads on a hit, 0 differences.** Cases: plain, culled, opaque,
  t at t min, t min past the hit, no mark, null structure, a lane that skips the walk, t min past t max, NaN ray,
  infinite ray. Removing the t min nudge below gives exactly 160 differences.
- **t min:** the console takes a hit at exactly t min, a ray query does not. Where t min > 0 the query gets the
  next float below it (`rt_ops::below`). **At t min 0 a hit at exactly t = 0 is a miss** in the translation.
- **Candidate cap:** 2 walks, translated side only (the console's own cap counts nodes, not candidates).
- **Limits of the comparison:** t and barycentrics within tolerance, and hit kind and loads exact, only where the
  ray crosses at most one triangle (2,475 runs): accept-first-hit may pick another otherwise.
- **Not proved:** a driver's traversal order and precision; code before E; loads far after X.
- Run: `RT_SIM_SEEDS=8 .swarm/slot cargo nextest run -p victory-spirv-emit rt_sim --run-ignored all --no-capture`.
- At the default 12 seeds: see section 11, harness fault 6.

## 9. The cut's input for other tables (`victory_shader::rt_sites::cut::input`)

`Input` is a flat walk: offsets, body, `Commit`, `Bound` t min and t max, flags and mask as values, view byte offset
and base SGPR, optional `Count`, outputs, candidate registers and field loads. `of_inputs` cuts it.

Only the counted shadow shape converts through `Input`. The `rt_tables` walks have their own matcher (section 10).

## 10. The proven tables' walks as ray queries (`rt_sites::cut::listed`, same switch)

`of_listed` cuts a walk from its table's listed registers and loads. It asks `rt_tables` (so `check`) first; wave64 and
unproven programs are refused by name. New values lowered: constant t min, t max from a register, no pass count,
`== v` / `!= v` commit compares, `Zero` / `T`, instance ID and index, candidates, field loads after X, and a view
through any root parameter. A field load after X is taken from the query only if no other keeping walk, outside the
pair, can run between X and the load (control-flow reachability, not code order).

**Cut by the translator:** the 14 programs of `listed::VERIFIED` (keyed by code length and hash), whole or not at all:

| program | walks | program | walks |
|---|---|---|---|
| `de0eb520` laser light shadows | 1 | `c11626a6` irradiance gather | 3 |
| `b47b61cb` deferred gather, shared | 1 | `3e239f11` irradiance gather, far | 8 |
| `85ee1ebe` deferred gather, mixed | 1 | `b758a019` irradiance shadow | 1 |
| `255698e5` screen probe trace | 3 | `09db0e75` irradiance shadow, far | 2 |
| `7de70a3e` screen probe trace, far | 5 | `00b3ee0f` alpha gather | 2 |
| `f3a1c3c9` primary gather | 3 | `7a724c7f` alpha gather, far | 4 |
| `f5ee6f5f` primary gather, far | 8 | `b999ee05` shadows, mixed | 3 |

Not cut: `f5af2ebd` (PPR, wired but no seed reaches any walk, so never compared), `5443919d` and every table not
proven, and everything `rt_tables` has added since these 14 and `f5af2ebd` (not looked at).

**Comparison** (`rt_listed_walks_match_the_console_{used,others}`, `#[ignore]`): the console runs the program to E, the scene's ray
is put into the listed ray registers (and their copies and reciprocals), and the console and the translated module
both go on; every listed output and every field load is compared. t min and t max are drawn apart from origin and
direction, and every console node test must read the injected ray. `rt_listed_programs_translate_whole` translates
each of the 14 under the switch and runs `spirv-val`.

Found by breaking the lowering on purpose: swapped barycentrics (18 walks differ), no t-min nudge (`b999ee05` at
t = t min). So the outputs are told apart and **t min: the console takes a hit at exactly t min**, the lowering
passes the next float below a positive t min.

**Held equal on both sides:** the console's iteration cap; earlier walks are branched over or forced to hit. The
guards before some walks, instances and the ray against several triangles are in section 11.

## 11. The seven programs the game uses, on scenes of instances (`tests_rt_world`, `tests_rt_listed_run`)

**Scenes:** 2 to 4 instances with rotation, non-uniform scale, mirroring (negative determinant), translation,
their own instance id, contribution, mask (some are masked out) and flags (cull disable, flip facing, force
opaque or non-opaque, never both), placed so that they overlap; several triangles along the ray, opaque and not,
some wound the other way. The candidate body rejects some candidates.

**Where the expected values come from:** the console runs the program's own walk over a console-format BVH
(instance nodes with world-to-object matrices, the title's own transform code, `image_bvh` answered by
`bvh::triangle` / `bvh::intersect` of the reference interpreter). The translated module asks `sim::rayq`, which
has its own Möller-Trumbore, its own matrix inversion and its own facing, opacity, mask and cull rules.
**Shared by both sides, so a mistake there stays hidden:** the triangles' vertices, the instance placement and
attributes, the world ray, t min and t max, and the shader memory. The host's `patch_instance` (section 12; how the
title's instance records become Vulkan's) is not exercised.

**What may depend on candidate order**, and so is not compared (each run is made with the triangles in the
scene's order and reversed):
- closest-hit walks: the nearest triangle that is opaque or confirmed does not depend on the order, so every
  output and field load is compared; only where two crossings lie at one t may either be committed (D3D12 leaves
  ties open), and those runs compare hit or miss.
- `ACCEPT_FIRST_HIT` walks (`b999ee05`, `09db0e75`): any confirmed hit may end the search, so with two or more
  crossings only hit or miss is compared. That is their one listed output.
- nothing else a rejected candidate's body writes is seen: the cut refuses a walk with any other walk-written
  register read after X (`rt_sites::cut::live`).

**Guards before walks** (`rt_world_guards_both_ways`): what each tests is given both ways and the translated
module must arrive exactly where the console does. `b999ee05`'s pixel class (walks 0, 1, 2) and the sphere of
`3e239f11` (walks 5, 7) and `f5ee6f5f` (walks 1, 5, 7) are both covered with both outcomes; the other walks of
the two sphere programs are reached with the guard either way.

**Result** (runs / hits / field loads compared; every difference count is 0):

| program | walks | one instance, 16 seeds a walk | instanced, 100 seeds a walk |
|---|---|---|---|
| `7de70a3e` | 5 | 80 / 26 / 20 | 500 / 217 / 380 |
| `b999ee05` | 3 | 38 / 11 / 0 | 233 / 76 / 0 |
| `3e239f11` | 8 | 120 / 20 / 19 | 780 / 168 / 328 |
| `f5ee6f5f` | 8 | 124 / 21 / 24 | 783 / 186 / 410 |
| `7a724c7f` | 4 | 52 / 6 / 2 | 326 / 72 / 94 |
| `09db0e75` | 2 | 32 / 19 / 0 | 200 / 93 / 0 |
| `de0eb520` | 1 | 16 / 2 / 0 | 100 / 44 / 0 |

The other listed programs on one instance: 0 differences; `f5af2ebd` is still reached by no seed.

**The thin walks:** `f5ee6f5f` walk 7 has 20 hits in 100 runs. `7a724c7f` walk 0 is reached by only 26 of 2,000
draws and forces every triangle to its alpha-test body; with the body's two material words given small values it
has 5 hits and 13 loads (before: no hit).

**Harness faults found while doing this** (section 10's earlier counts were affected):
1. the cut's temporary was the harness's output address, so every run that entered a candidate body was lost;
2. the module was cut off at X, so walks laid out after X never ran;
3. the stores ran at the first arrival at X even for a lane that had not passed E;
4. a branched-over walk left the EXEC register that the code after X restores unset;
5. `7de70a3e`'s iteration limit is a constant buffer word, random here: at 0 the console's walk tested no node,
   and the code after X took its "out of iterations" path;
6. `rt_sim` (section 8): a material descriptor loaded before the cut-out slice held the lane value, which the
   console read as a bounded view (0) and the translation as a stamped one (random memory). At the default 12
   seeds this showed as 4 differences, on the committed tree too; with a null descriptor on both sides:
   160 walks, 4,320 runs, 1,572 hits, 1,666 loads, 0 differences.

All are fixed. A lane that does not arrive is now an error, not a skip.

**Harness-only divergence:** at one seed `09db0e75`'s random sphere radius squared to a denormal, which the
console model flushes and the SPIR-V simulator keeps (before any walk, at 0x308). The program gets a normal
radius on both sides. The alpha-test bodies also compute with denormals from random memory; whether translated
compute flushes them on the device is not proven here and is not an RT traversal question.

**No difference between the console and the cut or lowering was found**; no program was taken out of `VERIFIED`
and nothing outside the tests changed. Check of the check: with the flip-facing instance flag ignored in
`sim::rayq`, `rt_world_quick` reports 8 differences.

**Not proven:** anything on a device (the driver's traversal order, precision, watertightness, its own instance
transforms); t and barycentrics beyond 1e-4 relative; which of two hits at one t; AABB or procedural geometry
(none); more than 4 instances; wave32 only; code before E beyond arriving at it; a load after X that is reached
only through a later walk, with that walk tracing (its ray is not the harness's); the constants the harness sets
(sphere radius, loop limit, two material words) at other values.

Run: `.swarm/slot cargo nextest run --release -p victory-spirv-emit rt_world_quick --run-ignored all` (50-80 s);
`rt_world_guards` (100 s); the sweeps `rt_world_sweep` (one test a program, 1-10 min each). `RT_LISTED`,
`RT_WALK`, `RT_SEED`, `RT_SIM_SEEDS`, `RT_DBG`, `RT_WHY`, `RT_SKIP` narrow or explain.

## 12. The title's instance records made Vulkan's (`accel_passes/instances.comp`, `accel_passes::patch_instance`)

The production path is the compute pass; `patch_instance` (moved from `dxr_vk` to
`victory-vulkan::accel_passes`, beside the pass) is its CPU rule and is used by tests.
`dxr_vk::patch_instance` is that same function re-exported. All of this runs only with `VICTORY_HOST_RT` on.

**The defect, fixed.** Both passed any transform to the TLAS build. A singular one (zero scale is the usual way
a game hides an instance) breaks VUID-VkTransformMatrixKHR-matrix-03799, "The first three columns of matrix
must define an invertible 3x3 matrix", and NaN or infinity is no usable build input. Now a transform whose 12
values are not all finite, or whose 3x3 determinant is not a normal f32, becomes an inactive instance: identity
transform, mask 0, structure reference 0; index, id, contribution and flags stay.
`a_transform_vulkan_does_not_take_is_an_inactive_instance` fails on the old SPIR-V and passes now. This is by
reading the rule, not from an observed fault; whether the title passes such a transform is not measured.

**Pass = rule** (`tests_rt_instance`, the real SPIR-V in the simulator, memory holding only the records, the
destination and the table; any other access panics): tables of 0, 1, 2, 7 and 64 entries; address 0, 1, all
ones, every entry (first and last included), absent neighbours, addresses differing from a present one only in
the high dword; record counts 0, 1, 63, 64, 65, 128, 129; ten degenerate transforms. Same 64 bytes everywhere.
The simulator needed push constants and a member access on a physical pointer (`sim::{mem,prep,step}`).

**Console meaning** (`the_builders_node_means_the_vulkan_record`, `#[ignore]`, `XboxBvhBuilder.dll`). Program
`b6bd4986` writes the 128-byte node the walks read, from a 96-byte record of the builder's own:

| node | from | Vulkan record |
|---|---|---|
| +0..47 | object-to-world 3x4, verbatim | same bytes |
| +48 | id and mask word; mask cleared when the structure address is 0 | same word; inactive by reference 0 |
| +52 | contribution and flags word, verbatim | contribution whole, flags' low four bits |
| +56, +60 | the bottom level's root, identity bit 31, address >> 8 | host structure address |
| +64..111 | the inverse (translation, then 3x3); all zero if the determinant is 0 or NaN | the driver inverts |

* **Not derived from title code:** the step from the title's 64-byte record to the builder's 96-byte one
  (none of the 52 programs was found doing it). That desc +48/+52/+56 are the id/mask, contribution/flags and
  address words rests on the public D3D12 layout.
* **Flags above the four:** the builder keeps them in the node; Vulkan's record has them cleared. The seven
  walks the game uses, on instanced scenes with 0x40/0x80/0xc0/0xf0 set, match the ray query without them
  (`rt_world_flag_bits`, 12 scenes a walk, no difference). Other walks: not checked.
* **Degenerate on the console:** zero inverse (determinant 0, NaN or overflowed), NaN translation (NaN or
  infinite translation), or infinite basis with NaN translation (denormal determinant). `rt_world_lost_instances`
  writes those three forms over two thirds of the instances: the walks enter them, read a zero or NaN ray and
  report no hit there, as the ray query with the instance inactive (24 scenes a walk, no difference). NaN and
  zero-direction behaviour is the reference model's, not the hardware's. A transform with a non-finite value
  only in the translation is deactivated too.

**A missed instance** (address not in the table) keeps its place: mask 0, reference 0, so later indices do not
move. Vulkan spec, "Inactive Primitives and Instances": "An _inactive_ instance is one whose acceleration
structure reference is `0`"; it is "invisible to all rays"; "Inactive objects are counted in the auto-generated
index sequences which are provided to shaders via InstanceId and PrimitiveId". The valid usage for the build
allows `accelerationStructureReference` 0 beside live addresses. Updates may not change active to inactive or
back; top levels are always built, never updated (`submit.rs`). Mask 0 alone never hits either ("only be hit
if `Cull Mask & instance.mask != 0`"). The console's builder clears the mask only for address 0.

**Also seen, not changed:** a build of 0 instances is refused (`resolve` of 0 bytes), so the cell publishes 0
and rays miss, which is also what an empty structure gives.

On a device later: `scripts/load --warm rt-host VICTORY_RAYTRACING=on VICTORY_HOST_RT=1`, `dxr.*` failure
counters 0 and no Xid.

## 13. Is the scene in the structures complete (`dxr_record::tally`, `victory-soak` `dxr` line)

The instance pass counts each record as resolved, missed, degenerate or empty; `dxr.instances_*` in
`counters-*.json`, one `dxr` line in `report.txt` (`dxr` in `report.json`; described in AGENTS.md).

**Cost.** Atomics only for records that are not resolved: a complete scene makes none, one plain store (the
record count, proof the dispatch ran) and one compute-to-host barrier per top level. A missed record adds one
counter atomic and at most 8 compare-and-swaps. The 112-byte block is in host-visible memory (the upload
pool), so a scene that is mostly missing makes its atomics over PCIe; not measured. The host reads it when the
flight retires, on the path that reads compacted sizes: no wait, no extra submission.

**Life of a block** (`tally_tests`): owned by the flight; zeroed when taken, so a range's last tenant leaves
nothing; dropped unread with an abandoned submission; a flight that never finishes keeps its range and is never
read; a pass that was not recorded is not read; a recorded pass that did not write its count goes to
`dxr.instance_tally_bad` and adds nothing.

**Miss reasons** are the last thing known of the address when the block is read, not when the top level was
built: a bottom level built after that top level reads "built, but not before that top level". Up to 8 distinct
addresses a top level (distinct by bits 8..40), 32 logged a run.

**Proven on the CPU:** counts and kept addresses equal the CPU rule's over every case of section 12, plus 1, 8,
9 and 40 distinct missed addresses; the tally life cycle with host memory; the report line.
**Not proven:** anything on a device (the atomics and the host barrier; `grt` checks them but was not run);
`submit.rs`'s wiring of reasons and tallies needs a device and has no test.
