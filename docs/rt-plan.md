# Ray-traced effects on Vulkan: plan

Status 2026-12-12. Steps 1-4 of the list at the end are done, plus the CPU halves of 6, 7 and 8 (each step says
what). Everything is behind `VICTORY_HOST_RT=1` (default off) and nothing changes translation yet (no cache-key
change). Nothing here has run on a GPU.


**What we have today.** The title's ray-tracing consumer programs are skipped
(`pipeline/pc_graphics.rs` `is_rt_shader_skipped`, behind `VICTORY_RAYTRACING`). The title's builder
(`XboxBvhBuilder.dll` compute programs) is off by default, because it corrupted title memory (AGENTS.md row
"world-load crashes ... INT_MAX AABB words"). No Vulkan acceleration structure exists. We already have: the device
asks for `VK_KHR_acceleration_structure` / `VK_KHR_ray_query` / `VK_KHR_ray_tracing_pipeline`, and
`VICTORY_CAPS_MASK=ray_tracing,ray_query` hides them (`victory-vulkan/src/device/ray_tracing.rs`). The two node-test
instructions translate as a miss or as an emulated test (`victory-spirv-emit/src/emitter/bvh*.rs`, behind
`VICTORY_BVH_MISS` / `VICTORY_BVH_NODE_TEST`). There is a cache-keyed switch with no effect yet
(`victory_shader::emit::bvh_ray_query`). And the builder's prebuild and batched-build calls are wrapped for the
compacted-size answer (`victory-gpu/src/dxr.rs`, bound in `apps/victory/src/run_dlls.rs`).

**This plan supersedes decision 0008 in part.** Reason 2 of 0008 does not hold: "the static world exists only as
console nodes, never passing through the builder". vodka shows that the title *rehydrates* every streamed static
structure through `RehydrateRaytracingAccelerationStructureBatched2X`, and that call carries the full D3D12
geometry descriptions. vodka builds the whole static world from those descriptions and never reads the
dehydrated bytes. Reason 1 (the walks are inlined in the programs) stands: section 2.3 deals with it.

## 1. How vodka does it, end to end

Paths are under `/tmp/claude-1000/s/228355878447/scratchpad/ext/vodka` (GPL-3.0; a D3D12 host for the same title).
Their program hashes map to ours in `docs/vodka-map.md` (commit `b8cd6bd3`).

### 1.1 The calls it takes over

- `apps/larp/src/run.rs` `bvh_builder`: it rebinds four imports of `XboxBvhBuilder.dll`: `GetRaytracingAccelerationStructurePrebuildInfo`,
  `BuildRaytracingAccelerationStructureBatched2X`, `RehydrateRaytracingAccelerationStructureBatched2X` and
  `CopyRaytracingAccelerationStructure`. It rebinds all four or none. Of the DLL only its constructor, its destructor and
  `Set64BitMortonCodes` still run. **The builder's 52 compute programs never run** (`larp-gpu` `pipeline` `of_builder`),
  which removes the memory-corruption class we hit.
- `apps/larp/src/hooks.rs` `bvh_memory`: it detours two *title* functions, `xmem_alloc_wc_256_or_break` and
  `xmem_free_bvh`, through a per-build RVA table checked against the code bytes. Every block of structure memory
  the title asks for is then a host buffer, and the title gets that buffer's GPU address. The title's own arena
  allocator runs unchanged over a GPU address range. So **the title's structure memory is the host structures'
  memory: no byte is held twice.**
- `crates/larp-gpu/src/bvh.rs`: the entry points (`prebuild`, `build`, `rehydrate`, `copy`), and `packed_indices`
  (the byte size of a console packed index buffer).

### 1.2 Decoding a build (`crates/larp-gpu/src/rt.rs`, 6.3k lines)

- **Byte layouts.** A batched element is 80 B: a 48-byte D3D12 build desc, then the post-build count at
  +0x30 and its pointer at +0x38. The inputs are 24 B (`header`). A geometry desc is 56 B (`describe`). An instance
  desc is 64 B. A rehydrate element is 48 B. Our `dxr.rs` already parses the first four.
- **Prebuild** (`prebuild`). The title's sizes come from the *host* device's prebuild of the same inputs as the
  build will translate them, using stand-in addresses (D3D12 only checks for null). The title therefore sizes its
  arena, its caps and its scratch in host bytes. Inputs the host does not build get size 0, which the title reads
  as "no structure".
- **Console formats.** Vertex format 16 is a quantised position (8 B, a 32-byte header before the VB), decoded
  by a host pass `POSITIONS` into `R32G32B32_FLOAT`. Index format 53 is packed blocks, decoded by `DECODE` into
  `R16_UINT`. Bit 15 of the stride word swaps corners 0 and 2. The other formats are read in place.
- **Transforms.** The title writes a geometry's 3x4 transform only when it makes the record. vodka copies those
  48 B into upload memory at the call (`place_transforms`).
- **Top levels.** The `INSTANCES` pass copies the 64-byte records, replaces the bottom level's title address
  (+56) with the host structure's address (binary search in a sorted (title, host) table), and cuts the flags
  byte to the four D3D12 flags: the title can set 0xC0 there. An instance whose bottom level was not built gets
  mask 0 and address 0 and keeps its index.
- **Rehydrate** is a full build from the descriptions, with scratch of the host's own.
- **Copy.** A compact-mode copy compacts the host structure. The compacted size is the host's own post-build
  info, written into a host buffer and copied to the title's slot on the same list. Any other copy is a clone.
- **Update policy.** An update is made in place only when the structure there was built updatable and matches
  `update_compatible`/`geom_signature`: same level, flags, geometry count, formats, counts and transform
  presence. Anything else becomes a full build (counted). `ALLOW_COMPACTION` is stripped from in-place updates
  (NVIDIA hung on their post-build queries), and the structure keeps the compactability of the full build it
  came from.
- **Fast trace.** By default only top levels are promoted from `PREFER_FAST_BUILD` to `PREFER_FAST_TRACE`.
  Promoting bottom levels made them about 1.47x larger on NVIDIA and overflowed the slots the title had sized
  (vodka issue #66).

### 1.3 Memory (rt.rs module comment, `Slab`, `Block`, `Range`)

- **Built structures.** These live in the title's blocks, which are host buffers (see the allocator detour above).
  They are reserved resources whose 64 KiB tiles are committed only where used (`crate::sparse`).
- **Prebuilt (rehydrated) structures.** These live in shared 4 MiB slabs, keyed by the streamed resource's title
  address, and end when that streamed memory is released.
- **Measured:** host structures 144.1 MB in one run and 229.4 MB in another. City VRAM with hardware RT on was
  5,867 MB on an RTX 3070 8 GB, at the Series S preset (CHANGELOG 0.4.x).
- **A positions pool, 512 MiB by default** (36 B a triangle). It holds copies of every bottom level's triangles,
  so a replacement can read the hit triangle's vertices: D3D12 inline RT has no position fetch.
  **We do not need this:** see 2.4.

### 1.4 The consumer programs

vodka changes these programs in two ways:

1. **Walk substitution in the translator:** `crates/larp-shader/src/emit/sites.rs` (3.1k lines), with
   `sites/table.rs` (7 programs) and `emit/rayquery.rs`.
   - Per program hash, a table gives, as console byte offsets: the walk's entry block E and exit X, the node
     tests, the ray registers, the structure view's load, the query flags, the mask and t min, the meaning of
     each register read after X, the field loads made through the committed node pointers, and any *candidate
     body*. A candidate body is the title code that decides a non-opaque candidate, such as an alpha test.
   - `plan()` checks all of that against the code before it replaces anything. A program that fails a check
     keeps its walk.
   - The walk becomes a `RayQuery` on its own, or a per-lane `Proceed()` loop around the unchanged body.
2. **Hand or machine-made HLSL replacements:** `shaders/replace/*.compute.hlsl`, 61 files with `RayQuery`.
   - Each sits beside a `.views` file that declares its structure views (`t248..t251`) and, optionally,
     `positions` (the pool `u254`, instance arrays `u248+k`).
   - Shared include: `shaders/replace/trace_shadow_rays.hlsli` (the five `CS_TraceShadowRays*` programs).
   - The rules are in `shaders/replace/README.md`. *A replacement keeps the translation's interface.*
     Candidate loops stop at the walk's own iteration cap (`Abort()`). Flags and masks are read from the walk;
     for the shadows they are flags 0x14 and mask 0xD5.
   - Many of the files are the translation itself (dxil-spirv, then SPIRV-Cross) with the walk substituted
     ("From a translation").
   - Per `docs/vodka-map.md` they cover all of `rtdirectionalshadows:CS_RTShadowTrace32*` and `RTDistantShadowTrace*`,
     the six `CS_ScreenProbes_TraceRays*`, `CS_DeferredGather_*`, `CS_FinalGather_*`, `CS_PPR_Raytrace`,
     `IrradianceCache_{GatherVBuffer,ShadowTrace}*`, `Primary_GatherVBuffer*`, `GatherAlphaVBuffer*`,
     `CS_LaserLightShadowRaytracing` and `CS_CollisionRaytraced`.
3. **Binding.** `rt::structure(list, title_address, hash, view)` binds the host top level built at the view's
   address, or an empty top level of vodka's own (a miss). Structure views picked from the heap by index are
   shown in their slots (`show`, the `SHIFT_STRUCTURE` mark in the slot-shift table).
4. **Without RT** (no hooks, or below tier 1.1) the DLL answers the prebuild, the builds make nothing and every
   ray misses. vodka 0.5.2 removed its launcher's "Ray Tracing: Off" toggle (CHANGELOG): hardware RT is the supported mode.

## 2. Vulkan design for us

### 2.1 Entry points and recording

- **Hooks.** Extend `dxr::hook` (`run_dlls.rs` already binds `XboxBvhBuilder.dll` imports) from 2 symbols to 4.
  It should bind all four or none, behind `VICTORY_HOST_RT` (off until step 7 below has run on the card), and
  only when the device has `acceleration_structure` and `ray_query`. With the hooks bound, the builder's compute
  programs are never dispatched (the existing `binary_shaders_enabled` gate stays off), so the corrupting path
  is gone for good.
- **Prebuild.** Plan the inputs (`dxr_vk::plan`), then call `vkGetAccelerationStructureBuildSizesKHR` with the
  plan's geometries and `primitive_counts()`. Answer (result, scratch max 256, update scratch). A refused plan
  answers 0. This replaces the current `VICTORY_BVH_SIZE_ANSWER` max-size bookkeeping for hooked runs.
- **Build, rehydrate and copy** become stream commands on the title's list: `Command::BuildAccelerationStructures
  { plans, dests, scratch }`, `Command::CopyAccelerationStructure { mode }`, and a compacted-size query.
  - They are recorded in order with the list's other work, with an AS-write to shader-read barrier
    (`ACCELERATION_STRUCTURE_BUILD_KHR` to `COMPUTE_SHADER`, `ACCELERATION_STRUCTURE_WRITE` to
    `ACCELERATION_STRUCTURE_READ`).
  - A pass is closed around them, as `ClearTarget` / dispatch-in-pass already do.
  - The compacted size goes through a `VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR` query, then
    `vkCmdCopyQueryPoolResults` into the import that backs the title's slot. The title reads it as on the console.
  - Copy mode 1 is `VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR`; any other mode is `CLONE`.
- **Update policy** is vodka's: `dxr_vk::update_compatible` (ported, tested).

### 2.2 Inputs on the GPU

- **Vertex and index buffers** are title memory. They are read in place through our imports
  (`resource::device_address_of`, the phys chunks). This needs `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR`
  on import buffers and the Vulkan alignments (vertex address on its component, index address on its size).
  `dxr_vk` refuses a stride Vulkan does not take. An address that is not aligned is refused at record time and
  counted.
- **Console formats.** Two passes of ours, GLSL compiled to SPIR-V in `victory-shaders`, write transient buffers
  that are freed when the build's submission retires. Their CPU references and tests are already in `dxr_vk`
  (`decode_packed`, `packed_index_bytes`, `decode_quantised`). An update reads its inputs again, so it decodes
  again.
- **Vertex formats** outside Vulkan's mandatory list (`dxr_vk::vertex_format_required`: the UNORM16, 10:10:10:2
  and 8-bit ones) are first checked for `ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR`. If the device lacks it,
  the format is decoded to `R32G32B32_SFLOAT` by the same position pass.
- **Transforms** are copied at the call (48 B, 16-aligned) into the list's upload ring, as vodka does.
- **Instances.** A `VkAccelerationStructureInstanceKHR` *is* a `D3D12_RAYTRACING_INSTANCE_DESC`: same 64 bytes,
  same 24:8 packing, same flag bits (`FRONT_COUNTERCLOCKWISE == TRIANGLE_FLIP_FACING`). A test proves this
  against ash's own struct. A top level therefore needs only vodka's `INSTANCES` pass: a GPU copy that
  resolves +56 through a sorted (title, host) table and strips 0xC0. The CPU rule is `dxr_vk::patch_instance`.
  The pass runs on the GPU because the title may write instance records from a shader in the same frame.

### 2.3 Where structures live

- **Phase A: a shadow map keyed by title address.** `Structure { title_dest, level, flags, plan signature, buffer
  range, VkAccelerationStructureKHR, device address, compacted }`, in a `BTreeMap` behind a `parking_lot::RwLock`.
  - Storage is our own VRAM buffers (`ACCELERATION_STRUCTURE_STORAGE_KHR | SHADER_DEVICE_ADDRESS`), suballocated
    on 256 B in 4 MiB slabs, as vodka's `Slab` does.
  - Since the prebuild answers host sizes, the title asks its arena for exactly the host bytes, but it never
    *writes* them: the builder's programs do not run. Untouched memfd pages cost nothing, so this is cheap
    *unless* a phys-import chunk covers the arena (G6: an import pins the whole range). `footprint` must show it.
- **Phase B, only if phase A shows a pinned arena: vodka's allocator detour.** We run guest code, so a boot patch
  (`--patch`/`VICTORY_BOOT_PATCHES` infrastructure) can redirect `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` to
  an HLE that hands out ranges of a reserved device-address window. On Linux the address must stay below 2^40
  (the XDXR rule, `xmem/mapping/range.rs`). The title then addresses our buffers directly.
- **Lifetime.** A free (phase B), or a release of streamed memory (rehydrated structures), ends the record. The
  buffer range is reused only after every submission that named it has retired (the timeline values we already
  keep per list).

### 2.4 Binding to the programs: no descriptors at all

- The structure view the title makes is an SRV of dimension 11 (RTAS) whose description holds a GPU address
  (D3D12 dwords 4-5, vodka `descriptor::structure_address`). Our descriptor recording and stamping recognise it,
  and the block slot the program reads gets the **device address of the host top level built there**, or of an
  empty TLAS made at device creation.
- In SPIR-V, `OpConvertUToAccelerationStructureKHR` (SPV_KHR_ray_query) turns that 64-bit address into an
  `OpTypeAccelerationStructureKHR`. Our pointer-based design keeps working: no new descriptor set, no heap change,
  nothing different on the descriptor-buffer or Pascal paths.
- **The hit triangle's positions.** We use `VK_KHR_ray_tracing_position_fetch`
  (`OpRayQueryGetIntersectionTriangleVertexPositionsKHR`, bottom levels built with `ALLOW_DATA_ACCESS`:
  `dxr_vk::Options::position_fetch`). NVIDIA RTX and RADV both expose it. **The 512 MiB positions pool of vodka is
  not needed.** Only a device that lacks the extension gets a pool. Deciding when one is needed is a later step:
  it means counting the programs whose post-walk code reads triangle vertices.

### 2.5 Replacing the console walks: the two options

| | (A) walk substitution in the translator | (B) per-program SPIR-V replacements (GLSL `GL_EXT_ray_query` → glslang, or HLSL → `dxc -spirv`) |
|---|---|---|
| Interface | free: the translation's own bindings, pointer guard, cache key | each file must re-bind to *our* interface (block slots, guarded title memory, our heap); vodka's 61 HLSL files bind vodka's D3D12 root layout (`t252` tables, heap slot 606,783, `space1` roots) and do not compile against ours as they stand |
| Coverage | every program whose walk passes the checks, variants included (64 programs, 716 node tests: 0008) | one file per hash; about 64 files plus maintenance |
| Effort to the first lit effect | higher: candidate bodies, field loads through node pointers after the walk, the 32-bit wave-coherent top-level form (`LaserLight`) | lower for the shadow family: the walk is most of the program |
| What vodka gives us | **the data:** our containers are byte-identical to theirs (every hash is found, `vodka-map.md`), so `sites/table.rs` offsets, register meanings and field lists apply to our decode of the same GFX10 code unchanged. The header comment of each of the 61 HLSL files names its sites, caps, flags and masks by console address | the text, to be re-bound |
| Risk | a wrong site check gives a silently wrong picture: CPU-provable with archdiff on the non-walk code plus spirv-val | the shading code after the walk is hand-ported: it drifts from the title |
| Licence | port with attribution in the header and the commit | same, per file |

**Recommendation: (A) first, with the table ported, then make it automatic.**

1. Port `sites.rs`' model (`Meaning`, `Field`, the site record) and its `plan()` checks onto our IR
   (`victory_shader::ir`). Port the 7 table entries. Lower a substituted site in `victory-spirv-emit` to
   `OpRayQueryInitializeKHR`, a `Proceed` loop when there is a body, and `OpRayQueryGetIntersection*` for the
   meanings and fields. This sits behind `bvh_ray_query()`, which is already cache-keyed.
2. A **walk census** (`cargo xtask shaders --rt-walks`, CPU only). For every program with a node test it finds
   E, X, the node tests, the LDS stack exchange and the registers live across X, in the form `plan()` takes.
   It is checked against the 7 ported entries, then used to fill tables for the other programs from the vodka
   HLSL headers' site lists.
3. (B) only for programs the translator refuses outright, if any are left (0008 lists the ops that gated them in
   2026-12; several have landed since). A replacement uses the existing `VICTORY_SPIRV_OVERRIDE` path, made
   permanent per hash.

**Order of programs by visible value:**

1. `rtdirectionalshadows:CS_RTShadowTrace32*` (sun shadows: 20 variants in 4 code shapes, plus the 4 `CS_RTDistantShadowTrace*`).
2. `CS_ScreenProbes_TraceRays*` and `CS_DeferredGather_*` (indirect diffuse: interiors stop being black).
3. `IrradianceCache_*` and `Primary_GatherVBuffer*`.
4. `CS_PPR_Raytrace` (reflections), `LaserLight`, `CS_CollisionRaytraced` (particles).

## 3. Fallback tiers

| tier | device | what runs |
|---|---|---|
| T0 | AS + ray query (+ position fetch): RTX 20xx and later, RADV on RDNA2 and later (Steam Deck), Intel Arc | host structures, substituted walks |
| T1 | no ray query, or masked (`VICTORY_CAPS_MASK=ray_query`, the `pascal` preset) | **RT effects off:** the consumer programs stay skipped, the title's no-hit light plus `VICTORY_AMBIENT` |
| T1-research | same | the console walk kept: builder on, node test emulated (`VICTORY_BVH_BUILDER=1`, `VICTORY_BVH_NODE_TEST=1`) |

- **GTX 1060 (Pascal)**, target ~120 fps: T1. The console walk costs about 37 ms a frame on a fast card (the D3D12
  fork measured 13.3 ms of builder and 24 ms of traces, docs/fork-ray-tracing.md). It also corrupts memory today.
  It is not a fallback that is "fast, not merely correct" (AGENTS.md), so it stays a research switch. Even where
  NVIDIA exposes ray tracing on Pascal through compute emulation, the cost puts it in T1 unless a measurement
  says otherwise.
- **Steam Deck**: T0. RDNA2 has the same ray accelerators the console uses. RADV implements
  `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` + position fetch, and its traversal is itself a loop
  around `image_bvh64_intersect_ray`, so a host query costs about what the console's walk costs. Host wave 64 is
  native, so the walks' 64-lane forms need no split-wave handling. Budget lever: the title's own quality tiers
  (`OneOver8RPP`, `Eighth` and the other low-rate variants) are chosen by the title's settings. A Deck profile
  picks the low-rate ones, so we need no knob of our own.
- **Per-family switch.** `VICTORY_RT_FAMILIES=shadows,gi,reflections,particles` (default all on T0) turns a family
  off by name, through the existing skip gate, for measurements and for weak T0 devices.

## 4. Memory budget (host RAM + VRAM counted together)

| item | size | duplicated? |
|---|---|---|
| bottom and top levels | ≈ the console's own BVH bytes (vodka measured 144-229 MB); compacted where the title asks | **no** in phase B (the title's arena *is* our buffer). Phase A: only if the arena is pinned by a phys import (see 2.3) |
| scratch | the title's scratch range (prebuild-sized) or our own ring of max(scratch) | no: the title's builder scratch goes unused once the hooks are bound |
| vertex/index inputs | 0: read in place from title imports | no |
| decoded format 16/53 inputs | transient, 12 B a vertex / 6 B a triangle, freed at retire; bounded by a per-submission cap | transient only |
| transforms, instance copies | 48 B a geometry, 64 B an instance, per build, ring memory | transient only |
| empty TLAS | < 4 KiB | - |
| positions pool | **0 with position fetch** (vodka: 512 MiB) | avoided |
| builder programs' arenas, LDS and taint memory | **freed**: the programs no longer run | - |

- Fast-trace promotion stays on top levels only. Bottom-level promotion was measured at +47 % on NVIDIA.
- On the Deck (UMA) every row is shared with the title's 16 GB. Phase B (no arena twice) matters most there.
- The budget is checked by the soak's `footprint` VRAM ledger: a new `footprint.vram.rt` line.

## 5. Steps

CPU-provable first; device steps go to the GPU owner as requests.

1. **Done: build descriptions to Vulkan build plans.** `crates/victory-gpu/src/dxr_vk.rs` +
   `dxr_vk_tests.rs`, 17 tests (`scripts/shell cargo nextest run -p victory-gpu dxr`). It covers:
   - DXGI vertex formats to `VkFormat` (with the mandatory-list check), and index formats 0/57/42/53 to
     `VkIndexType`;
   - D3D12 build flags to Vulkan flags plus the update *mode*, with the fast-trace policy and position fetch;
   - triangles (in place, quantised, packed with corner swap), AABBs (stride rule), mixed-geometry refusal,
     top levels;
   - `update_compatible`;
   - the instance record patch, with the D3D12 ≡ Vulkan instance layout proved against ash;
   - CPU references of the packed-index and quantised-position decoders, and the packed buffer's byte size;
   - one title-shaped 80-byte element through `dxr.rs`'s parser to a plan.
2. **Done (`6baf2c8f`): the four-call hook.** `crates/victory-gpu/src/dxr_host.rs` (7 tests):
   - the prebuild, batched build, batched rehydrate (48 B elements: dest, inputs, dehydrated source) and copy
     (0 clone, 1 compact, other modes cloned and counted) imports are bound all or none behind
     `VICTORY_HOST_RT=1`, decided at the first call: host mode needs all four imports and a device with
     acceleration structures and ray query, otherwise each wrapper calls what the import was bound to before
     (the DLL, or `dxr.rs`'s compacted-size wrapper), and a log line says which;
   - prebuilds are answered with `vkGetAccelerationStructureBuildSizesKHR` (scratch at least 256 B);
   - refusals and calls are the `dxr.*` counters in `counters-*.json`.
3. **Done (`3e1afc30`): the decode and instance passes**, GLSL in `crates/victory-vulkan/src/accel_passes/*.comp`,
   embedded as words (`accel_passes.rs`; `packed_index`, `quantised`, `instances`; 32-byte push constants of
   device addresses). CPU tests: spirv-val, the words equal a fresh glslang compile of the source, push-constant
   layouts. GRT checks known decoded values on the GPU.
4. **Done (`2a9dfce5`, `180bf690`).** The device asks for `VK_KHR_ray_tracing_position_fetch` (hidden with ray
   query by `VICTORY_CAPS_MASK`). `crates/victory-gpu/src/dxr_view.rs`: a shader view of dimension 11 names its
   top level in description words 4-5; under `VICTORY_HOST_RT=1` its stamped slot (+16) holds the host top
   level's device address (`dxr_record::Store::top_level`, `Structure::device`) or 0, and the slots are noted
   per title address for `dxr_view::restamp`. The walk takes address 0 as a miss (`rt_walk::trace`), so the
   empty TLAS of 2.4 is not needed.
5. **Device gate GRT, 2026-12-17.** G7 already names a sparse-memory gate. GRT checks a quantised
   vertex buffer, packed indices, a translated triangle and two patched instances, including an unresolved
   address. It compares a GLSL query and the actual SPIR-V walk against an analytic 8 by 8 ray grid. The
   emitted walk also runs with non-opaque candidates, accepting only hits with x below 0.5. Misses must
   preserve the entry distance and clear instance metadata. This uses known fixture values, with no
   game load. It skips on devices without ray query. Run after checking available memory with
   `HEAVY_EXCLUSIVE=1 CARGO_BUILD_JOBS=8 scripts/gpu nice -n 19 env VICTORY_GATES=GRT cargo test -p victory-vulkan --lib grt_ -- --nocapture`.
   Check for the explicit `GATE GRT PASS` line.
6. **Title-list recording, 2026-12-17.** With `VICTORY_HOST_RT=1`, the build hooks capture transforms
   and put requests on the actual command list. Graphics queue preparation resolves input spans in issue
   order, including replayed lists. Independent full BLAS builds share a Vulkan build call and their
   decodes share pipeline binds. Compatible refits use a fresh destination to keep existing TLASes valid.
   TLASes rebuild because remapping a missing mesh can change instance activity. Pointer arrays of
   instances are refused. Storage suballocations, decode outputs, uploads and scratch live through the
   queue timeline. A TLAS retains the snapshot of BLASes used for its instance patch. Only an accepted
   submission publishes scene changes and restamps matching views. An aborted submit leaves the prior
   generation visible. Copies before compacted-size readback and the title's own postbuild slots use
   the conservative result-size bound. A host compact copy after readback uses the queried size.
   The device test runs with `VICTORY_HOST_RT=1 VICTORY_GATES=GRT` and
   `cargo test -p victory-gpu --lib grt_title_scene -- --nocapture` under `scripts/gpu`. With
   `VICTORY_RPF` it takes the register layout of the first near walk from the title archive.
   **Still open** are same-submission TLAS visibility to shaders, title allocation release tracking,
   live footprint and a full game test. Keep host RT opt-in until those are checked.
7. Translator: port `sites.rs` and `table.rs` (7 entries) onto our IR, emit ray queries behind `bvh_ray_query()`.
   CPU proof: spirv-val, the archdiff of the non-walk code against the original translation, and the site checks'
   unit tests on the real containers (`#[ignore]`d when `shaders.rpf` is absent, as `vodka_map.rs` is).
   **Done so far (`bfae5117`, `95f471d1`):** `SPV_KHR_ray_query` in `victory-spirv` (builder `ray_query.rs`,
   spirv-val at 1.4); the walk lowering `victory-spirv-emit/src/rt_walk.rs` (a structured
   Initialize/Proceed/Confirm loop with the 0xFFFF pass cap and accept-first, committed getters, vodka's output
   meanings: Hit/Instance 1|0, t or the value at E, barycentrics, HitKind 0xFE/0xFF, count; spirv-val tests);
   the site model and the shadow table `victory_shader::rt_sites` (`SHADOW32`: the 20 `CS_RTShadowTrace32*`,
   256 sites, from vodka's replacement headers: vodka's `table.rs` does not hold this family) and
   `rt_sites::check_site`, which passes 256 of 256 sites on our decode of `shaders.rpf`
   (`victory-shaders/tests/rt_sites.rs`). `rt_site::Binding` lowers their decoded VGPR inputs and typed
   outputs, with a supplied per-candidate decision. All 256 isolated sites validate. `rt_site::Fields`
   keeps prior committed values on a continuation miss. **Left** are extracting each original candidate
   body and redirecting the root and post-walk node reads in the full program. Cut the IR blocks of
   E..X, read the ray from the node test's 11 address VGPRs at E, the top level from the stamped slot (root
   parameter 1's table + the view's dword * 4 + 16), emit `rt_walk::trace` and set each output by its meaning,
   continue at X; then put `VICTORY_BVH_RAY_QUERY` in `emitter.rs` KEYED and `fast_cache.rs` PROBE_VARS.
8. The walk census tool; fill tables for the shadow family first, then GI. **Census done (`18e5c2e2`,
   `cargo run -p victory-shaders --example rt_walks -- <shaders.rpf>`):** 64 programs with a node test, 288 walk
   caps; every tabled program has as many caps as sites. Next tables: the 5 `CS_RTDistant*` (18 caps),
   `shadowmask:CS_TraceShadowRays_*` (11), `sr_tracing:CS_RaytraceShadows_Shared` (3); the 36 GI / VBuffer
   programs have no 0xFFFF cap (another walk shape, vodka's `table.rs` entries).
9. Lift `is_rt_shader_skipped` for every program with a substitution when T0 and `VICTORY_HOST_RT` are on.
   Live A/B (GPU owner): lit-world `lit` % and the shadow passes' pictures, and GPU ms/frame of the RT families.
10. Phase B allocator detour, only if step 6's footprint shows the arena pinned.
11. T1 policy in `pc_graphics` (RT off plus `VICTORY_AMBIENT` on devices without ray query) and `VICTORY_RT_FAMILIES`.

### The first live run with `VICTORY_HOST_RT=1` (GPU owner): what to check

After the remaining scene lifetime checks, a `--for 60` saved-profile load with
`VICTORY_HOST_RT=1` (and no `VICTORY_BVH_BUILDER`, so the builder's own compute programs stay off) should show:

1. The log line `host ray tracing: the builder's prebuild, build, rehydrate and copy are answered by the host
   device`, not the warning with `Mode::MissingSymbol` / `NoDevice` (which would mean an import was not seen or
   the device lacks acceleration structures or ray query).
2. `dxr.*` in `counters-*.json`: `prebuild_top` / `prebuild_bottom` non-zero and `prebuild_refused` small;
   `build_calls` / `build_elements`, `rehydrate_calls` / `rehydrate_elements`, `copy_calls`; `refused` and
   `unreadable` near 0 (each refusal is a title shape `dxr_vk` does not plan); `recorded` should rise with successful issues.
   Check `not_recorded` and inspect `views_no_top` after TLAS publication.
3. No `D3D12 XDXR Error` line and no C++ throw from `XboxBvhBuilder.dll`: our prebuild sizes and scratch are
   what the title then allocates and passes back.
4. No watchdog `+0x23cf683` and no guest crash after the first builds: the compacted-size slots are answered
   with the host result size, and the title then copies into storage of that size.
5. No kernel Xid; compare `footprint` and VRAM against the same scene without the switch.
6. The title's own RT arena (its `XMemVirtualAlloc` graphics reservations) against the host sizes the prebuilds
   answered: the input to phase B (step 10).
7. With `VICTORY_CAPS_MASK=ray_query` as well: the `NoDevice` warning, and the run as without the switch.

## 6. Site tables: how one is made and checked

A site table tells the translator where one program's console walks are, so
that `rt_sites::cut` can replace each with a ray-query loop. Three tables per
program, all in `crates/victory-shader/src/rt_sites/`, in the same order:

| file | holds |
|---|---|
| `shadow32.rs` | per program its hashes and `views`, per walk one `s(...)` row |
| `shadow32_bodies.rs` | per walk the candidate body `(C, J)` |
| `shadow32_keys.rs` | per program `(code length, FNV-1a)`, printed by the `rt_cut` example |

A new family needs its own three statics beside `SHADOW32`, `BODIES` and
`CODE_KEYS`; `cut::table` and `cut::wanted` (its cache array is `[_; 20]`) have
to look there too.

### 6.1 The fields of a row

All offsets are console byte offsets in the program's GFX10 code.

| field | how to find it |
|---|---|
| form | *far* if the flags are built per lane (`0x204 \| cull \| 0x80?`, mask 0xA0), *near* if constant (0x4, mask 0xE5). Another flag or mask value needs a new `Form`: do not reuse these |
| E | the first instruction of the walk (vodka's site header); the loop is entered there |
| X | the first instruction after the walk's loop, where the hit results are used |
| view | index into the program's `views`: the dword of root parameter 1 the structure view is at |
| flags, t min, t max | the node test's inputs at E |
| count, stop | the pass counter VGPR and the offset of `v_cmp_gt_u32 vcc, 0xffff, vC` |
| outputs | every VGPR the code after X reads that the walk wrote, with its `Meaning` |
| fields | which committed node words are loaded after X |
| C, J | first instruction of the candidate (alpha test) code, and its `v_cmp_eq_u32 vcc, -1, vD` |

Sources: the header of vodka's replacement of the program
(`shaders/replace/<theirs>.compute.hlsl`, GPL-3.0, keep the attribution) gives
everything but C and J. Without one, read the disassembly
(`victory shader-info --disasm`, or `victory-shaders --example rt_walks` to find
the programs). C and J are read from the disassembly either way: J is the only
compare against -1 between the node test and the loop's back edge.

### 6.2 Worked example: `928ff18128a724a2` (`CS_RTShadowTrace32HQFarOnly`), walk 0

```
views: &[8]
s(Far, 0x1d10, 0x2c20, 0, R(31), 36, 0x45800000, 32, 0x2b44,
  &[(18, BJ), (19, BI), (26, T), (27, H), (28, I), (32, N)], 15)
body: (0x27d0, 0x2a14)
```

- E `0x1d10` is `v_lshlrev_b32 v53, v30, 1`, the lane bit of the walk's lane mask test.
- The ray flags are in v31 at E, t min in v36, t max is 4096.0.
- `views[0] = 8`: the view's four dwords are loaded from the root table at offset `8 * 4 = 0x20` (into s72:73 here).
- The root node's `s_load_dword` at `0x1c48` is before E and is tested by a bypass branch at `0x1ccc` that
  jumps to the miss epilogue at `0x2c0c`. The cut forces the root to 1 and keeps the epilogue.
- The body is `0x27d0` (`s_and_b32 s14, s20, 0xffffff00`) to the compare at `0x2a14`.
- After X, `0x2cb4..0x2d8c` load words through the node pointers in v27 and v28 (the `fields` = 15).

### 6.3 Checks

1. `rt_sites::check_site` (`crates/victory-shaders/tests/rt_sites.rs`, needs
   `VICTORY_RPF`, `--run-ignored only`): E, X and the stop are instruction
   boundaries, a node test lies between, inputs are read and outputs written in
   the walk.
2. `cargo run -p victory-shaders --example rt_cut -- <shaders.rpf>`: prints the
   code key, and per program how many walks are wired and why each other one is
   not. Put the key into the keys file; without a matching key nothing is cut.
3. What the matcher (`cut/matcher.rs`) demands of a walk, else it keeps the
   console form: 32 lanes; `E < C < J < end`; a self-contained body (no branch
   out, stores, atomics, LDS, readlane); ray registers not written before the
   first node test; the lane mask made before E; the view loaded from root
   parameter 1; every node load in the body one of +48, +52, +60; the body's
   walk-made inputs only t, the two node pointers and address pieces of those
   loads; and no register the walk wrote read elsewhere unless listed in
   `outputs` (`cut/live.rs`).
4. `VICTORY_BVH_RAY_QUERY=1 VICTORY_SPV_FEATURES=8000007f cargo run -p
   victory-shaders --example rt_emit -- <shaders.rpf> --tabled --out <dir>`,
   then `spirv-val --target-env vulkan1.3 --scalar-block-layout` on each file.

The matcher cannot check the *meaning* of an output: two outputs swapped in the
table give a wrong picture and pass every check above. Compare each row with
the code after X by hand.

`victory_shader::rt_tables` (`docs/status/rt-tables-2026-12-22.md`) holds tables for 9 more walkers in vodka's own
format. The cut does not read those: to wire one, give it rows in the form above (the entry and exit, ray
registers and outputs carry over; `C`, `J` and the code key do not exist there).
