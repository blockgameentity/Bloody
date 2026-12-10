# GTX 1060 6 GB (Pascal GP106): what breaks, the mesh fallback, and what 120 fps needs

Status 2026-12-10. CPU-only research; no Pascal card here, nothing was run on one. Rows marked **verify** are not
confirmed by a source and must be checked with `vulkaninfo` on a real card before they are relied on.
The coordinator's correction applies: Pascal runs **Vulkan 1.4** on the user's NVIDIA driver. I could not confirm that
independently (NVIDIA's own page lists "full support: Ampere and above, experimental: Turing" in some mirrors, and an older
release note lists Maxwell/Pascal; Mesa NVK is Vulkan 1.4 conformant on Maxwell/Pascal/Volta). The user's statement is taken as
given; every row below is per-feature anyway.

GP106 hardware: 10 SMs, 1280 FP32 lanes, ~1.7 GHz boost = ~4.4 TFLOPS, 192 GB/s GDDR5, 6 GB, **1.5 MB L2**, PCIe 3.0 x16
(~12 GB/s real), no ReBAR (Pascal has no resizable BAR support in firmware/driver; BAR1 stays 256 MB), warp 32.

## 1. Capability table

| need | Pascal / GTX 1060 on NVIDIA proprietary | consequence for us |
|---|---|---|
| `VK_EXT_mesh_shader` | **No.** Mesh/task shaders start with Turing (NVIDIA's own mesh shading intro; Pascal has the legacy pipeline only). | every world pipeline (MS_VS_Transform*, MSR_VS_TransformSkin, meshlet culling consumers) is refused today: `pipeline/vulkan.rs:596` `mesh_enabled = device.extensions.mesh_shader`, `unsupported_graphics_stage` returns "mesh". World = black. Section 2. |
| `VK_EXT_descriptor_heap` | NVIDIA ships it in drivers 610+ ([NVIDIA blog](https://developer.nvidia.com/blog/streamlining-resource-binding-with-end-to-end-support-for-vulkan-descriptor-heaps/)); no statement for Maxwell/Pascal found. **verify** | fallback is the existing descriptor-buffer path (`caps.descriptor_heap=false` also hides untyped pointers). |
| `VK_EXT_descriptor_buffer` | not confirmed for Pascal. **verify** | if absent too: plain descriptor sets with `descriptorIndexing` (1.2 core, Pascal has it: update-after-bind, runtime arrays) + push descriptors (1.4 core). The Set-1 65,536-entry sampled array and the 1,245,184-descriptor heap emulation need a rewrite as bindless sets; the stamping path (`heap_roots`) assumes the heap lives in a buffer. Cost: **large work item**, not a switch. |
| sparse binding / residency | Pascal supports `sparseBinding`, `sparseResidencyBuffer`, image residency (NVIDIA has had it since Kepler); `residencyNonResidentStrict` **verify** (NVIDIA historically reports false) | sparse windows (branch sparsewin): reads of non-resident pages must be tolerated: with strict=false the *value* is undefined (not zero) and writes may be dropped. Keep the pointer guard on non-strict devices; 64 KiB bind granularity as on Ada. Pascal's page-table walk cost for 64 KiB pages is unmeasured. |
| `VK_EXT_external_memory_host` | Pascal has it (the code's own comment says so: `mirror::host_import_limits`); `minImportedHostPointerAlignment` 4096 on NVIDIA (G6, measured on Ada; same driver family) | imports work but every title buffer read is **PCIe, ~12 GB/s** (not 1008 GB/s VRAM, not even 192). At 120 fps that is 100 MB/frame total for all buffers. Hot buffers (vertex/meshlet/index, instance, bone palettes, constant data) must be copied into VRAM (`device_heap.rs` devmem path, the "plain-VRAM placement cut replay GPU time 41%" finding is 4x stronger here). 6 GB VRAM is tight: see section 4. |
| `bufferDeviceAddress`, `shaderInt64` | Yes (Vulkan 1.2 core, Maxwell+). | the translator's `Int64` + PhysicalStorageBuffer usage works. Int64 ALU is emulated (2-4 32-bit ops): the guard's 64-bit address math is **more** expensive here: hot. |
| `VK_EXT_graphics_pipeline_library` | NVIDIA exposes GPL on Maxwell+ (not confirmed for the exact driver). **verify** | GPL is default in our design; the `VICTORY_GPL=0` whole-pipeline path exists. Compile time on a 4-8 core CPU matters more than anything (warm caches are the plan). |
| subgroup size / ops | `subgroupSize` 32 fixed, no `subgroupSizeControl` range (min=max=32); all basic/vote/ballot/shuffle/shuffle-relative/arithmetic/clustered/quad ops supported in compute AND fragment (Vulkan 1.1 NVIDIA all stages). | host wave 32: same as the 4090, so the wave32 gate and lane-exact plans carry over. `wave32_info`'s `requiredSubgroupSize` is a no-op (range is 32..32). |
| `shaderFloat16` / `shaderInt16` | `shaderFloat16` exposed on Pascal consumer parts **verify**; rate **1/64 of FP32 on GP104/GP106** ([AnandTech](https://www.anandtech.com/show/10325/the-nvidia-geforce-gtx-1080-and-1070-founders-edition-review/5), [Wikipedia](https://en.wikipedia.org/wiki/Pascal_(microarchitecture))). `shaderInt16` yes (emulated on 32-bit ALU). | **must not emit native f16 arithmetic**. See section 3. |
| 64-bit atomics | `shaderBufferInt64Atomics` yes on Pascal (CUDA atomicAdd u64 native); image int64 atomics **no** (Ampere+). **verify** | buffer atomics on u64 (taint/`buffer_atomic_*_x2`) fine; image 64-bit atomics not used by the translator today (not found). |
| `fragmentShaderInterlock` | `VK_EXT_fragment_shader_interlock` on NVIDIA since Maxwell (ROV equivalent). **verify** | only needed if a title ROV shader is translated; none found in the audit below. |
| `maxComputeSharedMemorySize` | 48 KB (49,152 B) per workgroup on Pascal (the 4090 reports 48 KB too; per-SM 96 KB on GP104/106 gives 2 workgroups of 48 KB). **verify** limit | every compute declared a 64 KiB LDS array (AGENTS: `VICTORY_LDS_EXACT=1` fixes this). **A module that declares 64 KiB shared fails `vkCreateComputePipelines` on Pascal.** Make `LDS_EXACT` the default (size from the shader's own `lds_size`; RDNA's max is 64 KiB per workgroup so a shader that truly uses > 48 KB cannot run: count them with `lds_size.rs`). |
| ReBAR | none | BAR1 = 256 MB: no CPU-visible VRAM beyond that. Uploads go through staging (already the default since BAR1 exhaustion, `staging/`). The "ReBAR type avoided" rule is moot. |
| timeline semaphores, dynamic rendering, sync2 | Vulkan 1.2/1.3 core on Pascal | fine. |
| `extendedDynamicState3` | supported on NVIDIA Maxwell+ for most sub-features; `features.rs` logs `extended_dynamic_state3={}/10 (missing: ..)` | already feature-checked; missing sub-features take the pipeline-variant path (more pipelines: compile time). **verify** which are missing. |
| `VK_EXT_host_image_copy`, `VK_EXT_memory_decompression`, DLSS/Reflex | Pascal: host_image_copy no (NVIDIA: Turing+ **verify**); no DLSS (needs tensor cores), `low_latency2` Maxwell+ yes | the repo already keeps host image copy off. Upscaler: FSR1/2-class compute, to write ourselves. |
| memory budget | `VK_EXT_memory_budget` yes; device-local heap ~6 GB minus the desktop's share. | `budget.rs` derived budgets work; the title's own VRAM use today is 8.7 GB (`budget_usage_exact` at t=90 s in wcap-10): **does not fit**. |

## 2. Mesh shaders: audit and the fallback

### What the tree does today
- Translator: `Stage::Mesh` modules declare `MeshShadingEXT`, `OutputTrianglesEXT`, `OutputVertices`, `OutputPrimitivesEXT`
  (`module.rs` 130-134, 715-735); limits are the title's `max_vertices/max_primitives` clamped to 256/256
  (`set_mesh_limits`). Outputs are `Output` arrays (`gl_MeshVerticesEXT[].Position`, one vec4 array per Location,
  `gl_PrimitiveTriangleIndicesEXT`: `Interface::declare_outputs`), written by `export/mesh.rs::export_mesh` guarded by
  `LocalInvocationIndex < mesh_sync[0|1]`; the primitive word is the NGG packed triangle (10 bits per index, null flag bit 31)
  unpacked and clamped. `OpSetMeshOutputsEXT` is placed once at a uniform alloc point (`mesh_alloc.rs`, `machine.rs`,
  `immediate.rs`, `mesh_defer.rs`) from the console's `s_sendmsg GS_ALLOC_REQ`. No task/amplification stage (`stage` is only
  vertex/pixel/mesh/compute). Only **per-vertex** attributes and the triangle index exist as outputs (Target::Primitive is just
  the indices), which makes the fallback simple.
- Runtime: `pipeline/vulkan.rs:596` refuses mesh pipelines when `device.extensions.mesh_shader` is false; draws arrive as
  `DrawMeshTasks[Indirect[Count]]` (`command/render.rs`, `indirect.rs`).
- Scale, from the wcap-10 frame capture (`victory replay ... --inspect`): **601 direct + 2,647 indirect mesh draws in one frame**
  (of 3,354 pipeline binds), plus 1,748 dispatches and 928 indirect dispatches (the culling computes that fill the mesh args).
  Cumulative mesh probe (`wcap-10/run-1-1.log`, 31 mesh programs): 120k meshlet workgroups sampled, **avg ~100 vertices and ~103
  primitives per meshlet** (size buckets: <=32 v: 4,986; 33-64: 2,399; 65-96: 40,412; 97+: 72,602). So the title uses big
  (96-128 vertex) meshlets.

### Options
A. **Compute + indirect indexed draw (vertex pulling).** Run the translated mesh program as a compute workgroup (same thread
   group, same LDS, barriers and subgroup ops: they are valid in compute), store exports into a per-meshlet slot of a device
   buffer, then draw the slots.
B. **Direct vertex-shader translation.** Run the mesh program per (primitive, corner) as a vertex shader. Works only for
   programs with no cross-thread LDS exchange; the title's mesh programs load packed indices, share transformed vertices via
   LDS/workgroup barriers, and cull per primitive; the general case cannot be turned into a VS, and the pure case triples the
   vertex ALU (3 corners per primitive vs ~1 vertex per primitive in a mesh shader, 100 v : 103 p). Rejected as the general path.
C. **Fully compute rasterization.** Out of scope (a Nanite-like pipeline); it would be the fastest on neither GPU.

**Pick A.** It reuses the translator output with a mechanical change (outputs -> stores) and keeps the pixel shader and the
GPL/pipeline interface unchanged.

### Design of A
1. **Compute pass** (per mesh draw `DrawMeshTasks*{x,y,z}` -> `vkCmdDispatch*{x,y,z}`; the title's indirect args are already
   `VkDispatchIndirectCommand`-compatible: `{x,y,z}` as in `DrawMeshTasksIndirectCommandEXT`). Workgroup id (x + y*X + ...)
   = slot. Exports: `export_mesh` stores `Position`/params at `slot*max_verts + local_idx` in the vertex area (record =
   `1+params` vec4, position first) and the 3 clamped indices at `slot*max_prims*3 + 3*local_idx` in the index area (u32, 12 B
   per primitive, the existing clamping/null-to-0 logic is kept so culled primitives become degenerate triangles).
   The alloc point stores the counts instead of calling `OpSetMeshOutputsEXT`; the last thread of the workgroup (after a
   barrier) writes one `VkDrawIndexedIndirectCommand {indexCount = 3*prims, instanceCount = prims>0, firstIndex =
   slot*max_prims*3, vertexOffset = slot*max_verts, firstInstance = 0}` for the slot.
2. **Draw pass:** one `vkCmdDrawIndexedIndirectCount` (core 1.2; `multiDrawIndirect` and `drawIndirectCount` are supported on
   Pascal) over all slots of the draw. The slot index order = meshlet order, so draw order (blending, decals) is preserved
   (a global atomic-compaction scheme would not keep it and is only good for opaque passes). The vertex shader has no vertex
   input and reads its record by `gl_VertexIndex` (includes `vertexOffset`): `mesh_pull::pull_vertex_shader` (below).
   The pixel shader and its input Locations are unchanged.
3. **Barrier** compute-write -> vertex-shader-read + index-read between the two (one `vkCmdPipelineBarrier2` per mesh draw,
   or one per run of draws that share a target; the title already emits barriers).
4. **Scratch buffer** sized `meshlets * slot_bytes` per frame, ring-allocated in VRAM (never PCIe); a slot is
   `max_v * (1+params)*16 + max_p*12` bytes (128/128, 3 params: 8.2 + 1.5 = 9.7 KB). 16k meshlets x 9.7 KB = 160 MB: if one
   draw has more, split into chunks (compute, barrier, draw) of <= N meshlets.
5. **Where it plugs in:** `pipeline/vulkan.rs` `mesh_enabled` false + `VICTORY_MESH_FALLBACK=compute` -> build, per
   (mesh, pixel) pair, a compute pipeline from the mesh SPIR-V with the store-form exports, and a graphics pipeline
   (pull VS + the existing PS); `Command::DrawMeshTasks*` -> dispatch + barrier + indexed-indirect draw. GPL parts: the
   pre-raster part becomes the pull VS (one per distinct set of Locations: tiny, shared by all mesh programs with the same
   outputs).

### Cost estimate (memory traffic, per meshlet)
Per used meshlet of 100 vertices / 100 primitives with position + 3 params: vertices 100 x 64 B = 6.4 KB, indices 100 x 12 B =
1.2 KB: **7.6 KB written by compute, 7.6 KB read back by the draw** (index fetch + vertex pull; the 1.5 MB L2 holds ~200 meshlets
so the readback is DRAM unless a draw's meshlets are processed in small chunks). 15.2 KB of DRAM per meshlet. Packing indices
to 3 x u8 (vertex count <= 256) would cut 1.2 KB to 0.3 KB but the index buffer must be real u16/u32 for `DrawIndexed`; u16
(6 B) is the practical form (-0.6 KB). Position as f32x4 could be f16-compressed (clip-space needs f32; no).

Budget: 192 GB/s peak, ~70% reachable = ~135 GB/s; at 120 fps = 1.1 GB/frame for **everything** (textures, G-buffer at 720p:
8 targets x 4-8 B x 0.92 MP ~ 60 MB write + reads, lighting, shadow maps, post). If the world's geometry gets ~0.4 GB/frame
(the other half of the bandwidth is not ours to take), that is **26k meshlets per frame, ~2.7 M triangles** through the fallback
across all passes (G-buffer + every shadow cascade + depth pre-pass). The captured frame has 3,248 mesh draws; the actual
meshlet count per frame is **unmeasured** (the probe's counters are cumulative): the GPU runner should read `indirect args`
sums from the capture (command below). Likely the shadow passes dominate; at the Pascal settings (fewer/lower-res cascades)
the budget is plausible, at the console's settings it is not.

Compute cost: the mesh program's own ALU is the same as on Ada (it runs as compute; occupancy limited by registers and by
the up-to-256-thread groups); fully extra cost is the stores (coalesced: thread i writes record i, 64 B stride: full 128 B
lines) and the end-of-workgroup indirect command write. VS cost: 1 vec4 x (1+params) loads per vertex invocation
(vertex invocation count = index count, post-transform cache hits are the hardware's), no ALU: cheaper than a normal VS.

Risks: (1) per-draw overhead: 3.2k mesh draws -> 3.2k dispatches + 3.2k indirect-count draws + barriers; on a 4-core CPU the
recording cost is ~10 ms/frame unless draws sharing pipeline+targets are merged (title's own indirect draws are already
batched). (2) A mesh program using `SetMeshOutputs` counts after divergent barriers is the `mesh_sync` machinery: it works in
compute unchanged. (3) PS interpolant decorations (flat/provoking vertex): the pull VS must write `Flat` ints identically
(`psv_rows::flat_output`); not done in the prototype. (4) Provoking-vertex/primitive-id semantics differ (gl_PrimitiveID
restarts per draw command: with one indirect draw per meshlet it restarts per meshlet, the mesh shader's
`SV_PrimitiveID` is per workgroup too, so they agree).

### What is in this branch
- `crates/victory-spirv-emit/src/mesh_pull.rs` (new, `pub mod mesh_pull`):
  - `SlotLayout` (slot sizes, `traffic_bytes`), tests assert the numbers above.
  - `pull_vertex_shader(locations)`: the pull vertex shader as SPIR-V words (`PhysicalStorageBuffer64`, push constant 0 =
    buffer address, `address + gl_VertexIndex * (1+locations)*16`), **`spirv-val` validated** for 0, 1 and 6 locations
    (`nextest run -p victory-spirv-emit mesh_pull`: 2 passed, run in the dev shell where `spirv-val` exists). No translator or
    runtime behaviour changes; nothing is wired, so `VICTORY_MESH_FALLBACK` is not read yet.
- **Not done** (list for whoever continues, ~2 days): (a) `Module`: when the fallback is on declare `GLCompute`, no
  `MeshShadingEXT`, and give `mesh_vertices`/`mesh_primitives`/`mesh_output_at` StorageBuffer/PSB-pointer targets (four
  declaration sites in `interface.rs`, access chains in `export/mesh.rs`); (b) `set_mesh_outputs` sites (`machine.rs:429`,
  `immediate.rs:140-144`, `mesh_defer.rs:72`) store counts instead; (c) the base-address block slot (a new slot beside
  `POINTER_CHECK_SLOT` = 62; slots 61/63 are stamping's: use 59) and key the env switch in `shader_cache`/`fast_cache`
  `KEYED`; (d) `mesh_verify` (rules require `OpSetMeshOutputsEXT`) skip for the compute form; (e) runtime in
  `pipeline/vulkan.rs` and `command/*`. Test on the 4090 first: the fallback runs there too (`VICTORY_MESH_FALLBACK=compute`
  forces it), so it can be A/B-ed against the mesh path with replay pixels (0 px diff expected) and costed.

## 3. Feature audit: what the current code needs, what breaks on Pascal

| code | requirement | on Pascal | fallback and cost |
|---|---|---|---|
| `emitter/half_packed.rs:21` `require_float16` (lazy `OpCapability Float16`, `v2f16`, `half.rs` `half_native_f16_op`, `fma_mix`) | `shaderFloat16` + native f16 ALU | if the driver offers it, it runs at 1/64 (a packed-f16 shader slows down ~32x on the f16 instructions); if not, **the module fails to create** (capability without feature; the emitter does not know the host) | **f32 path:** emit f16 ops as f32 with `OpFConvert`-free rounding (`PackHalf2x16`/`UnpackHalf2x16` already exist in `d16.rs` for the one rounding-to-half case) and keep exact half rounding only where the result is stored. Gate on a translator `host_fp16_fast` flag (false for vendor 0x10de when `architecture < Turing`; true on RDNA/Ada), **keyed in the shader caches** (translator hash). Cost: 2 f32 ops per packed op instead of 1 (acceptable); rounding differences must be proved with the `tests_diff*` fuzzer in an f32-emulation mode. |
| `half.rs`/`d16.rs` `OpPackHalf2x16` style rounding, FP16 render targets | core GLSL.std.450, no feature | fine | none. |
| FP16 MRT exports (compr colour export) | rendertarget formats `R16G16B16A16_SFLOAT` | core, 1x rate fine | none. |
| `module.rs:145` `Int64` always declared; address math in `ptr_check`, `memory_guard` | `shaderInt64` | yes (emulated, ~4x per op) | hoist/avoid: the guard (6 dependent loads per access) costs more on a 10-SM GPU with 192 GB/s; sparse windows (guard-free) are the real fix; `ptr_check` loop table (64 ranges) is a loop of 64-bit compares per access: on Pascal prefer sorted binary search or a single window compare. |
| `StorageImageWriteWithoutFormat`, `ReadWithoutFormat` (`module.rs:443`, `image_ext.rs:73`) | `shaderStorageImageWriteWithoutFormat` | Pascal: **yes** (all desktop NVIDIA) | none. |
| `GroupNonUniform{,Ballot,Shuffle,BallotBitCount,BroadcastFirst}` | subgroup features in compute/fragment/mesh | yes (arithmetic/vote/quad/relative too) | none. `v_readlane` lane 63 at host wave 32 is the same refusal as on the 4090 (`LANE_EXACT`). |
| mesh pipelines | `meshShader` | **no** | section 2. |
| descriptor heap / untyped pointers (`UntypedPointersKHR`, `DescriptorHeapEXT`, `mod.rs:1057`) | `VK_EXT_descriptor_heap`+`VK_KHR_shader_untyped_pointers` | probably no (**verify**) | descriptor buffer path (default for non-heap), or bindless sets: see table 1. |
| pointer guard `PhysicalStorageBuffer` + `Int64` loads | BDA | yes | see above. |
| `VICTORY_PHYS_IMPORT` chunks 256 MiB | `external_memory_host`, `maxMemoryAllocationSize` | yes; imports are 4 KiB-aligned; the title's pinned 7.5 GB host memory stays host | `phys_pinned` is not a VRAM cost; all reads are PCIe (see table 1). |
| compute LDS 64 KiB array | `maxComputeSharedMemorySize` 48 KB | **creation fails** | `VICTORY_LDS_EXACT=1` default; refuse (or split the workgroup, impossible) any shader whose real LDS > 48 KB; count them (`lds_size.rs`). |
| compute workgroup size | up to 1024 invocations, 3D limits 1024x1024x64 | same as Ada | none. |
| `workgroup_size` x64-lane console groups | host wave 32 | same as the 4090 | none. |
| image formats: BC1-7, `R32G32B32A32_UINT` UAV, D32S8, `R11G11B10` | BCn sampling yes (`textureCompressionBC`); block-texel views (G5) core 1.1 | fine | none. |
| texture memory | title textures live in VRAM (28k images live, 4.2 GB in wcap-10 `image.live_bytes`, 5.3 GB made) | **6 GB total** minus desktop (~0.5 GB), G-buffer, shadow maps, our scratch (mesh fallback 0.2 GB), compiled pipelines | the title's texture pool is the title's own; lever is its texture-quality setting plus lazy upload (`TEX_LAZY` already on), mip streaming (`first_mip`); keep resident only what draws sample. Must not exceed the budget or the driver spills to system memory over PCIe (stutter). |
| pipeline compile | NVIDIA compiler on 4-8 CPU cores | pipeline cache not shareable across GPU architectures: **every Pascal user compiles cold** (SM 6.1 SASS; the on-disk cache holds NVIDIA's own binary keyed per GPU/driver) | warm with `victory precompile` per device; ship SPIR-V cache only. |
| Vulkan features used in 1.4 core: push descriptors, maintenance5/6, dynamic rendering local read | on Pascal (user: 1.4) | per-feature **verify** |  |
| `VK_KHR_ray_query/acceleration_structure` | Pascal has none (RT on Pascal is emulated by driver only in DXR, not Vulkan) | RT shaders already skipped (`is_rt_shader_skipped`) | none. |

## 4. Feasibility of ~120 fps on a GTX 1060 6 GB

Assumption (stated, unmeasured): the Series X runs this title at about 30 fps at about 4K (3840x2160 = 8.3 MP) at its normal
settings; the console's real frame cost is unknown to us.

| | Series X | GTX 1060 6 GB | ratio |
|---|---|---|---|
| FP32 | 12.15 TFLOPS | 4.4 TFLOPS | 2.8x less |
| memory BW | 560 / 336 GB/s | 192 GB/s | 1.75-2.9x less |
| VRAM budget | ~13.5 GB unified to the title | 6 GB + PCIe 3.0 x16 (~12 GB/s) to host RAM | |
| ISA | RDNA2, native code | NVIDIA SASS from our SPIR-V, wave32, no mesh, f16 1/64 | |

Arithmetic: 120 fps vs 30 fps is 4x less time per frame; a 2.8x weaker GPU means ~11x less work per frame than the console.
Pixel-proportional work scales with resolution: 8.3 MP / 11 = 0.75 MP (about 1180x640). So **internal ~540p-720p** (0.5-0.9 MP)
plus a spatial upscaler to the display, on low-settings shadows/volumetrics, is the budget *if* the work were all resolution
bound and our translated shaders were as efficient per FLOP as the console's. They are not guaranteed to be:
- Geometry and shadow-map work does not shrink with resolution; the mesh fallback adds ~15 KB/meshlet of DRAM traffic that the
  console does not have (section 2): with ~0.4 GB/frame for geometry that is 26k meshlets per frame across all passes.
- The pointer guard and the Int64 emulation are a larger tax on a 10-SM GPU (22% of SASS today on the 4090).
- Everything the title reads out of host-visible buffers crosses PCIe at ~12 GB/s: 100 MB per frame at 120 fps; anything not
  copied into VRAM (6 GB total, with textures already at 4.2-5.3 GB in our world frame) makes the frame time unbounded.
- CPU: a 1060 is typically paired with 4-6 older cores; the title's own 8-core frame cost (see steamdeck.md section 4) is
  the other blocker.

Honest conclusion: **120 fps at 4K-class output is impossible; 120 fps at ~540p internal with an upscaler and low settings is
possible only if (1) the mesh fallback fits ~0.4 GB/frame, (2) f16 is emulated in f32, (3) hot buffers live in VRAM inside 6 GB
(world textures reduced by the title's own setting), (4) the guard is gone (sparse windows) and (5) CPU frame time is under
8 ms.** My probability estimate: 60 fps at 720p on low settings is plausible (>50%); 120 fps is a stretch goal (<20%)
that is decided by the unmeasured meshlets-per-frame number and the console's real frame cost. Everything here is design;
no Pascal number was measured.

## 5. Order of work for Pascal
1. `VICTORY_LDS_EXACT` default (device creation failure otherwise); f32 path for packed f16 behind a keyed switch.
2. Mesh fallback emitter + runtime, A/B on the 4090 with replay (0 px diff), then cost its traffic live.
3. VRAM placement for hot buffers (6 GB budget), guard-free sparse windows, descriptor-buffer-or-bindless fallback if
   `VK_EXT_descriptor_buffer` is absent.
4. `vulkaninfo` from a real GTX 1060 (every **verify** row).

## Commands for the GPU runner (nothing was run here)
- Per-frame meshlet counts (static, no GPU): `./target/release/victory replay <vcap> --inspect --list --passes` already prints
  mesh draw counts; the sums of indirect `x` values need `VICTORY_MESH_PROBE=count` in a capture run (existing counter);
  report `vertex_slots / frames`.
- When the emitter work lands: `scripts/gpu ./target/release/victory replay <vcap> --ab VICTORY_MESH_FALLBACK=compute --out target/loop/mf1`
  (replay is for pixels; decide perf only on a live A/B on the 4090: expected slower than the native mesh path).
- On a Pascal machine: `vulkaninfo --summary; vulkaninfo | rg -i "meshShader|shaderFloat16|residencyNonResidentStrict|descriptor_(heap|buffer)|external_memory_host|maxComputeSharedMemorySize|subgroupSize|graphics_pipeline_library|extendedDynamicState3|shaderBufferInt64Atomics|fragmentShaderInterlock|minImportedHostPointerAlignment"`.

## Sources
- AnandTech, GTX 1080/1070 review, FP16 throughput on GP104 (1/64): https://www.anandtech.com/show/10325/the-nvidia-geforce-gtx-1080-and-1070-founders-edition-review/5
- Wikipedia, Pascal microarchitecture (FP16 1/64 on GP104/106/107/108): https://en.wikipedia.org/wiki/Pascal_(microarchitecture)
- NVIDIA, descriptor heaps blog (drivers 610+): https://developer.nvidia.com/blog/streamlining-resource-binding-with-end-to-end-support-for-vulkan-descriptor-heaps/
- NVIDIA Vulkan driver support page: https://developer.nvidia.com/vulkan-driver (generation table not confirmed in the fetched excerpts)
- Mesa NVK Vulkan 1.4 on Maxwell/Pascal/Volta: https://www.gamingonlinux.com/2025/04/mesa-nvk-nvidia-vulkan-driver-now-vulkan-1-4-conformant-on-maxwell-pascal-and-volta-gpus
- gpuinfo.org device list could not be read (empty table on fetch); no gpuinfo report for the 1060 was available.
- Mesh shaders being Turing+ and Pascal's FP16/L2/BAR figures, and the 48 KB shared-memory limit, are from background knowledge and not re-fetched: marked **verify**.
- Our numbers: `.claude/worktrees/replay/target/loop/wcap-10/{run-1-1.log,counters-1-1.json}` and the `victory replay --inspect` of `capture/frame-15216.vcap`.

## 6. As built (branch `pascal`, CPU-proven)

Done, all behind switches that default off and are keyed in the shader caches (`-mf` / `-f16` fast-cache subdirs, `shader_cache` hash):

- **`VICTORY_MESH_FALLBACK=compute`** (forced on when the device has no `mesh_shader`, `record.rs`): the emitter translates a `Stage::Mesh`
  program as `GLCompute` (same `LocalSize`, no `MeshShadingEXT`, no `OpSetMeshOutputsEXT`). It writes through three block slots
  (`MESH_CMD_SLOT` 57, `MESH_INDEX_SLOT` 58, `MESH_VERTEX_SLOT` 59: u64 device addresses; all non-zero or nothing is stored):
  the 5-dword `DrawIndexedIndirect` command at `cmd + slot*20` (slot = flattened `WorkgroupId` over `NumWorkgroups`;
  `indexCount = 3*min(prims, max_p)`, `firstIndex = slot*max_p*3`, `vertexOffset = slot*max_v`), triangles as 3 u32 at
  `idx + (slot*max_p + i)*12`, vertices as `(1 + n_params)` vec4 records at `vtx + (slot*max_v + i)*stride`
  (record 0 = position, then params by ascending Location). `Translation.mesh_pull` = `[max_v, max_p, locations (| FLAT)...]`;
  `mesh_pull::pull_vertex_shader` is the matching pull VS (indexed by `gl_VertexIndex`).
- **Proof**: `archdiff/tests_mesh_compute.rs` runs real `MS_VS_Transform*`, `MSR_VS*`, `MSNC_VS*` containers of `shaders.rpf` as whole workgroups on the
  simulator in both forms (workgroup 0..2 of 3, so slot arithmetic is checked) and compares counts, the draw command, every position and
  param vec4 and every triangle bit for bit, plus `spirv-val` on the compute module: 80 (`MS_VS_Transform`) + 25 + 25 + 25 containers agree, 0 differ.
  A synthetic test checks no mesh capability/op and a GLCompute entry point.
- **`VICTORY_F16=f32`** (forced when `shaderFloat16` is absent): scalar `v_{add,sub,subrev,mul,min,max,fma,mad,fmamk,fmaak,fmac}_f16` and
  `v_pk_{add,mul,min,max,fma}_f16` compute on singles and round once at the end (no `Float16` capability). Existing isa-ref fuzzers
  (`tests_diff4`, `tests_diff7*`, `tests_half`) pass with `VICTORY_F16=f32` set in the environment, plus a unit test.
  Only `fma` can differ from the native half result (double rounding in a tie).
- **`VICTORY_MESH_PROBE=count`** already existed; the `naninit` WARN now also prints `meshlets=`.

### 6.1 Runtime (written CPU-only, never run on a GPU)

`victory-gpu/src/mesh_fallback.rs` (+ `victory-vulkan/src/mesh_scratch.rs`, `list/roots/mesh.rs`), live path only:

- **Pipelines.** With `VICTORY_MESH_FALLBACK=compute` (forced when the device has no mesh shader, `record.rs`): the graphics pipeline of a
  mesh + pixel pair is made whole (not GPL) with the mesh stage replaced by `pull_vertex_shader` (`pipeline/vulkan.rs`); the mesh
  program's compute form is a compute pipeline of its own (`compute::bind_mesh_command`, same slot map as title compute pipelines, async compile,
  a bind is dropped until it is ready).
- **Per draw** (`list.rs::draw_mesh_tasks`, `execute_indirect` kind 10): `barrier, [zero the command area, barrier], bind compute + sets,
  dispatch / dispatch_indirect, barrier, graphics sets, bind index buffer, draw_indexed_indirect(cap), then the list's own sets, index buffer and
  compute bind again` (`mesh_fallback::sequence`, unit-tested for order and counts). The sets point at a per-draw copy of the graphics root
  slice with slots 56-59 = cap, command, index and vertex area addresses (`roots::publish_with`; slot 56 is new: the compute form stores nothing
  for `slot >= cap`, so a GPU-side group count larger than the scratch is clipped, not a wild write). One 256 MiB device-local scratch
  (`VICTORY_MESH_SCRATCH_MIB`) is reused by every draw, fenced both ways (`mesh_scratch::Hazard`); a draw holds `min(groups, fit)` meshlet slots
  (`plan`: unit-tested that the areas fit, do not overlap, and that the emitter's store addresses equal the pull VS / index-fetch read addresses).
  The pull VS reads its base from slice slot 59 (set 0 binding 0), not a push constant.
- **Limits (these drop draws):** more meshlets in one draw than the scratch holds (~16k at 128 x 128); an indirect run longer than 64 commands, or a
  GPU-counted run with `max > 1` (past the count the arguments are stale); a pipeline still compiling. Each logs `a mesh draw was not recorded`
  / `an indirect mesh draw run is too long`.
- **Not supported: `victory replay`.** A capture holds the mesh-form SPIR-V and `DrawMeshTasks*` commands; lowering them needs the compute form
  retranslated from the archive plus per-draw slices. A/B this live (`victory-soak --ab-live`), not by replay.
- **Known costs:** one render-pass close/reopen per mesh draw (a dispatch inside a pass closes it, `stream.rs` dispatch-reopen); a full barrier pair per
  draw; scratch reuse serialises mesh draws on the GPU.
