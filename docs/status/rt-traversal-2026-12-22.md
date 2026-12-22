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

1. **Wire the ray-query walk into the emitter** (`rt-plan.md` step 7, the rest): cut each walk's E..X blocks, call
   `rt_walk::trace`, set the outputs, key `VICTORY_BVH_RAY_QUERY`. `rt_walk`, `rt_site` and the shadow site table
   (20 programs, 256 sites) exist and are validated in isolation. Nothing calls them from a full program.
2. **Site tables for the other 44 walkers** (GI, VBuffer, shadow mask, distant shadows, particles). This is the large part.
3. **Host structures proven live** (`VICTORY_HOST_RT=1`; builder/`dxr.rs` owner): TLAS visibility within one submission,
   release tracking, footprint, one full game load.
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
  `rayQueryInitialize` (shadows: flags `0x14`, mask `0xD5`). A missing BLAS gets mask 0.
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
   list (`host ray tracing: ...`, `dxr.*` counters, footprint). Walkers still miss: this proves builds only.
3. After step 7 of the plan: the same with `VICTORY_BVH_RAY_QUERY` on, shadow family only, `--dump-at` against step 2.
