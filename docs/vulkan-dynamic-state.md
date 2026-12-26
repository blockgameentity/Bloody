# Vulkan dynamic state, pipeline libraries and shader objects

Status: proposal, 2026-12-03. Nothing here is implemented. Written against
`b9e2d67b`; `victory-gpu/src/{list.rs,pipeline/*,state*.rs,record*,queue*}` and
`victory-vulkan/src/{stream.rs,command/*}` were being edited by other agents
while this was written, so line numbers there will drift.

Marks: **[measured]** = read from `vulkaninfo`, a log, a frame dump or the
source on this tree. **[inferred]** = reasoning from the Vulkan spec or memory;
verify with the validation layer before relying on it.

## 1. Driver reality (vulkaninfo, scripts/shell vulkaninfo)

GPU0: NVIDIA GeForce RTX 4090, driver 620.73.4, Vulkan 1.4.357. Device-local
heap 23.99 GiB, host heap 23.26 GiB. Instance 1.4.363. Everything asked about
is present **[measured]**.

| extension / feature | RTX 4090 | enabled by `device/create.rs`? |
|---|---|---|
| `VK_EXT_extended_dynamic_state` (EDS1, core 1.3) `extendedDynamicState` | true | **no** (no struct chained; the 1.3 commands still need the EDS1 feature bit) |
| `VK_EXT_extended_dynamic_state2` `extendedDynamicState2`, `...LogicOp`, `...PatchControlPoints` | true, true, true | no |
| `VK_EXT_extended_dynamic_state3` (rev 2): `TessellationDomainOrigin` `DepthClampEnable` `PolygonMode` `RasterizationSamples` `SampleMask` `AlphaToCoverageEnable` `AlphaToOneEnable` `LogicOpEnable` `ColorBlendEnable` `ColorBlendEquation` `ColorWriteMask` `RasterizationStream` `ConservativeRasterizationMode` `ExtraPrimitiveOverestimationSize` `DepthClipEnable` `SampleLocationsEnable` `ColorBlendAdvanced` `ProvokingVertexMode` `LineRasterizationMode` `LineStippleEnable` `DepthClipNegativeOneToOne` `ViewportWScalingEnable` `ViewportSwizzle` `CoverageToColorEnable/Location` `CoverageModulationMode/TableEnable/Table` `CoverageReductionMode` `RepresentativeFragmentTestEnable` `ShadingRateImageEnable` | **all 31 true** | no |
| EDS3 property `dynamicPrimitiveTopologyUnrestricted` | true (topology class may change freely) | - |
| `VK_EXT_vertex_input_dynamic_state` (rev 2) | true | no |
| `VK_EXT_dynamic_rendering_unused_attachments` | true | no |
| `VK_EXT_graphics_pipeline_library` `graphicsPipelineLibrary`; `graphicsPipelineLibraryFastLinking`; `graphicsPipelineLibraryIndependentInterpolationDecoration` | true; true; true | no |
| `VK_EXT_shader_object` `shaderObject`; `shaderBinaryUUID` 7c7a36c8-0dfc-92f0-b7f6-e60cdc3129af, version 1 | true | no |
| `VK_KHR_pipeline_binary` `pipelineBinaries`; props `pipelineBinaryInternalCache`, `...InternalCacheControl`, `...CompressedData` true; `...PrefersInternalCache`, `...PrecompiledInternalCache` false | true | no |
| `VK_KHR_present_id` / `present_id2`, `present_wait` / `present_wait2` | all true | no |
| `VK_EXT_swapchain_maintenance1` and `VK_KHR_swapchain_maintenance1`; instance `VK_KHR_surface_maintenance1` + `VK_EXT_surface_maintenance1` also listed | true | no |
| `VK_NV_low_latency2` (rev 3), `VK_NV_low_latency` | listed (no feature struct) | no |
| `VK_EXT_device_generated_commands` `deviceGeneratedCommands`, `dynamicGeneratedPipelineLayout`; `maxIndirectPipelineCount` / `maxIndirectShaderObjectCount` 16384; input modes include **`DXGI_INDEX_BUFFER`** | true | no |
| `VK_EXT_memory_budget` | listed | no |
| `VK_NV_fill_rectangle` | listed | no (see section 2, rectangle lists) |
| `VK_EXT_depth_clip_enable`, `depth_bias_control`, `color_write_enable`, `provoking_vertex`, `primitive_topology_list_restart` | listed / true | no |
| `VK_EXT_pipeline_creation_cache_control` (core 1.3 `pipelineCreationCacheControl`) | true (gives `FAIL_ON_PIPELINE_COMPILE_REQUIRED`, `EARLY_RETURN_ON_FAILURE`) | no |

What `create.rs:360-376` does enable: swapchain, BDA, descriptor buffer,
multi_draw, conditional_rendering, robustness2, external memory (host, dma-buf,
fd), plus 1.3/1.4 features (dynamic rendering, sync2, ...). No dynamic-state
extension, no GPL, no shader object.

The other two local adapters (Intel RPL-S Mesa 26.3.1, llvmpipe) also report
EDS3 colour-blend/write-mask/polygon-mode/depth-clamp/rasterization-samples/
alpha-to-coverage/logic-op bits, vertex-input dynamic state, unused
attachments, GPL (with fast linking), shader object and swapchain_maintenance1
**[measured]**. Intel also reports `pipelineBinaries`, `presentId2`, `presentWait2`; llvmpipe lacks those, and
`VK_NV_*` exists only on NVIDIA. So the dynamic-state path is
portable across all three adapters; only NV-only items (fill_rectangle,
low_latency2) need a capability gate, as `Extensions` already does.

ash: the pinned fork (`Cargo.toml:36`, rev 80e5856) has wrappers for
`ext::extended_dynamic_state3`, `ext::vertex_input_dynamic_state`,
`ext::shader_object`, `ext::device_generated_commands`, `ext::swapchain_maintenance1`,
`khr::present_wait2`, `nv::low_latency2`. GPL has no commands (struct-only).
`VK_KHR_pipeline_binary` has no loader wrapper in that rev
**[measured]**; `device/` already resolves unwrapped entry points through
`vkGetDeviceProcAddr` (command/indirect.rs header).

## 2. Current state map

Where it lives today: `victory_vulkan::pipeline::Pipeline::graphics`
(`pipeline.rs:1141-1305`) bakes everything below; the only dynamic states are
`VIEWPORT`, `SCISSOR` and, when the stencil test is on, `STENCIL_REFERENCE`
(`pipeline.rs:1219-1227`). The title-side key is a string
(`victory-gpu/src/pipeline/vulkan.rs:634-680`): `stage:hash;` per shader,
`|` colour formats `/` depth format `#topology`, then `@s<stride>`,
`@b<CB_BLEND0_CONTROL>`, `@z<depth>.<stencil>.<masks>`, and every
`format:offset:slot` input element. Pipelines are made on first bind
(`vulkan.rs:123-196`) under the global `MADE` lock (`:185`) **and** the
recorder's queue lock (`:308`), so a driver compile stalls every submission.
The `VkPipelineCache` argument is `Default::default()` = null (`:600`):
`make()` never uses the disk cache `cache.rs` maintains (only `victory warm`
does, `apps/victory/src/warm_vulkan.rs:104`). **[measured]**

Where the title's state comes from (Vulkan target = Xbox GFX10 blocks):
`pipeline/description.rs` reads the block whose first word is `0x4005d8xx`:
`CB_BLEND0_CONTROL` at byte 208 (`blend()`), and `DB_DEPTH_CONTROL`,
`DB_STENCIL_CONTROL`, `DB_STENCILREFMASK` at bytes 184/188/192
(`depth_stencil()`); input elements come from `D3D12_INPUT_ELEMENT_DESC`-shaped
pairs (`elements()`); topology and stride are list state
(`list/state.rs:395-420`, `list/views.rs:136-160`); pass formats are list state
(`list/state.rs:326`). `victory descriptions` shows which other word offsets of
that block vary. The Windows-only host path carries the full
`D3D12_BLEND_DESC` / `RASTERIZER_DESC` / `DEPTH_STENCIL_DESC` in
`pipeline/host.rs:22-36` (`GraphicsState`), which is the superset to design for.

| state | title source | baked where today | dynamic command that carries it | stays in key? |
|---|---|---|---|---|
| VS / PS (+ rect-list GS) | description blocks, stage from DXIL header | stage infos, `pipeline.rs:1141` | none | **yes** (shader hashes) |
| Rect-list completion GS | `IASetPrimitiveTopology(17)` | extra stage from `victory_spirv_emit::rect_gs::rect_list_gs(vs_outputs)`, `vulkan.rs:402-420` | with `VK_NV_fill_rectangle`: `vkCmdSetPolygonModeEXT(FILL_RECTANGLE_NV)` **[inferred: it rasterizes the bounding box of a right-angle triangle, which is the rectangle]** | **yes** on non-NV (GS presence is shader-set) |
| Primitive topology | `IASetPrimitiveTopology` | input assembly, `pipeline.rs:1207-1215`; key `#n`; re-bind on change (`topology.rs:25`, `state.rs:395`) | `vkCmdSetPrimitiveTopology` (EDS1) | no, except rect list |
| Primitive restart / strip cut | PSO `IBStripCutValue` | not carried | `vkCmdSetPrimitiveRestartEnable` (EDS2) | no |
| Vertex stride + layout | `IASetVertexBuffers` stride, input elements, shader `vertex_inputs` | binding + attributes, `pipeline.rs:1175-1212`, derived with the stride heuristics at `vulkan.rs:430-545`; key `@s`, elements; stride change re-binds (`views.rs:146-160`) | `vkCmdSetVertexInputEXT` (VID); stride alone via `vkCmdBindVertexBuffers2` pStrides (EDS1) | no (shader attribute *locations* are in the shader hash) |
| Cull mode | PSO rasterizer / `PA_SU_SC_MODE_CNTL` | raster state; **always `None`** in the live path: `Graphics::cull` is never set in `make()` **[measured]**, only `signature.rs` translates it | `vkCmdSetCullMode` (EDS1) | no |
| Front face | fixed clockwise (flipped viewport, `pipeline.rs:1235`) | raster state | `vkCmdSetFrontFace` (EDS1) | no |
| Polygon mode / line width | fixed FILL / 1.0 | raster state | `vkCmdSetPolygonModeEXT` (EDS3), `vkCmdSetLineWidth` | no |
| Depth clamp / clip | not carried | default | `vkCmdSetDepthClampEnableEXT`, `vkCmdSetDepthClipEnableEXT` (EDS3 + `VK_EXT_depth_clip_enable`) | no |
| Depth bias | not carried (`PA_SU_POLY_OFFSET_*`; counted by `pipeline/depth_census.rs`) | none | `vkCmdSetDepthBiasEnable` (EDS2), `vkCmdSetDepthBias` | no |
| Depth test / write / compare | `DB_DEPTH_CONTROL` bits 1, 2, 4-6 | `depth_stencil.rs:36`; forced off by `VICTORY_DEPTH_TEST=off` and absent depth format | `vkCmdSetDepthTestEnable`, `...WriteEnable`, `...CompareOp` (EDS1) | no |
| Depth bounds | `OMSetDepthBounds` (list slot 0x230, 0x220 on older lists) and `DB_DEPTH_CONTROL` bit 3; counted by `pipeline/depth_census.rs` | disabled | `vkCmdSetDepthBoundsTestEnable` (EDS1), `vkCmdSetDepthBounds` | no |
| Stencil test/ops/masks | `DB_STENCIL_CONTROL`, `DB_STENCILREFMASK` | `depth_stencil.rs:52-66` baked; **reference** dynamic only if `stencil()` | `vkCmdSetStencilTestEnable`, `vkCmdSetStencilOp` (EDS1), `...CompareMask`, `...WriteMask`, `...Reference` | no |
| Blend enable / equation (target 0) | `CB_BLEND0_CONTROL`, `translate::gfx10_blend` | `Blend::attachment`, `pipeline.rs:1071`; key `@b` | `vkCmdSetColorBlendEnableEXT`, `vkCmdSetColorBlendEquationEXT` (EDS3) | no |
| Blend, targets 1..7 | none read; written opaque (`pipeline.rs:1243-1254`) | baked | same, per attachment index | no |
| Blend constants | `OMSetBlendFactor` | **no `BLEND_CONSTANTS` dynamic and no stream command**: constant-colour factors (13, 14, 19, 20 are translated) read zero **[measured: no match in victory-vulkan]** | `vkCmdSetBlendConstants` (core) | no |
| Colour write mask | stream: `RenderTargetWriteMask`; native: `CB_TARGET_MASK`, position in the `0x4005d8xx` block found per layout on each run by the write-mask census against each pixel program's own `CB_SHADER_MASK` (`description::masks`; `VICTORY_TARGET_MASK` = `auto` default, `0` every channel, `<bytes before tail_end>` fixed); target n = colour attachment n | dynamic per target (`pipeline::dynamic`) | `vkCmdSetColorWriteMaskEXT` (EDS3) | no |
| Logic op | `CB_COLOR_CONTROL` ROP3 (DISABLE_ROP3 set in all 643 measured descriptions, `description.rs:blend` doc) | none | `vkCmdSetLogicOpEnableEXT` (EDS3), `vkCmdSetLogicOpEXT` (EDS2) | no |
| Rasterization samples / sample mask / alpha-to-coverage | PSO sample desc / `OMSetSampleMaskX` | `TYPE_1` fixed (`pipeline.rs:1237`) | `vkCmdSetRasterizationSamplesEXT`, `...SampleMaskEXT`, `...AlphaToCoverageEnableEXT` (EDS3) | **sample count must match the attachments: keep in key if MSAA ever appears** |
| Viewport / scissor | `RSSetViewports/ScissorRects` | already dynamic | (with-count variants, EDS1, if the count ever varies) | no |
| Colour attachment formats | `OMSetRenderTargets` | `PipelineRenderingCreateInfo` (`pipeline.rs:1256`); key `\|fmt,` | **cannot**: `dynamicRenderingUnusedAttachments` only lets a pipeline *omit* (UNDEFINED) an attachment the pass has, or vice versa; a written attachment's format must still match **[inferred]** | **yes** |
| Depth/stencil format | `OMSetRenderTargets` DSV | same | with unused-attachments, a pipeline whose depth *and* stencil tests are off can use UNDEFINED, so the format leaves the key for the common UI case | only when depth or stencil test is on |
| Shader specialization | none used (`rg Specializ` finds nothing) | - | n/a | n/a |
| Sample shading, pipeline layout, push-constant ranges | one shared `Layout::new` (`pipeline.rs:89-168`) | layout | **not dynamic** (no `VK_DYNAMIC_STATE_SAMPLE_SHADING`) | **yes**, but a constant today |
| Descriptor binding model | push descriptor set 0 + sampled set 1 (`pipeline.rs:89-160`) | layout | n/a | constant |

Things that can never be dynamic: the shader code and its stage set (VS, PS,
rect-list GS; hull/domain/geometry from the title are skipped,
`vulkan.rs:316-324`), the pipeline layout, sample shading, and the attachment
formats of written targets.

Corollary **[measured]**: two latent state bugs hide behind the current key
(always-`None` cull; no blend constants), and three of the four historical
bugs in AGENTS.md (`a6da596` wrong bind at pass open, the topology/stride
re-bind that restored the wrong pipeline, `325e0e8b` null binds before the
first target) are all consequences of "state is part of the bind".

## 3. The new pipeline key, and counts

### 3.1 The legal screen today **[measured]**

One presented frame of the loading/legal screen, from
`target/loop/{readme,streamstate,inputs}/frame-dump.txt` (5 passes, 39 draws,
2 of them rect lists, 37 triangle lists): 10 / 7 / 7 distinct VS, equal PS, and
the same number of distinct (VS,PS) pairs; 5 vertex strides (0, 12, 16, 20,
24); 3 (colour, depth) pass shapes ([37]+d130, [37]+none, [A8]+none); 2-4
distinct (blend, depth/stencil) pairs.

Pipelines needed per presented frame, counted from those dumps:

| scheme | readme frame | streamstate / inputs frames | what is counted |
|---|---|---|---|
| today (shaders + pass formats + topology + stride + blend + depth + elements) | 12 | 10 | key at `vulkan.rs:634` |
| (a) EDS1/2/3 + VID + unused attachments | 12 | 9 | (VS, PS, rect-GS, colour formats) |
| (b) GPL, fast-linked | 12 links from 10 pre-raster + 10 fragment-shader libs + 2 fragment-output libs + 5 vertex-input libs (1 if VID) | 9 links from 7 + 7 + 2 + 1 | each shader compiled once |
| (c) shader objects | 0 pipelines; 10 VS + 10 PS + 1-2 rect-GS objects, 20-22 objects | 14-16 objects | one object per (shader) |

Honest reading: on the legal screen the shaders dominate. The pairs are 1:1
with states, so (a) removes almost nothing by count here. The win from (a) is
in correctness (no re-binds, no snapshots) and in-game, where one shader pair
is used with many blend/depth/stride/topology/format combinations. The win from
(b) and (c) is in the compile unit: one shader compiled once, not once per
combination it appears in.

Run-wide **[measured, phase 1, `--repeat 3`; 6 of 6 runs identical]**: a 20 s
legal-screen run makes **48 pipelines** from **13 distinct (VS,PS)** pairs
(13 VS, 13 PS, 14 shader sets, 18 VS x rect-list variants). The older
`pipelines=128` log lines, and the "128-255" estimate drawn from them, came from
earlier trees, before the key lost fields. Key fields in that run: 4 pass
shapes (3 colour, 2 depth formats), 3 topologies, 5 strides, 4 blends, 2
depth/stencils, 4 element layouts. All-dynamic state takes it from 48 to **26
keys, 23 with the depth format dropped** too; the 12 -> 9 in the table above was
a single frame, not the run.

The title creates **84,000** pipelines while loading and draws with ~2,000
(`pipeline/known.rs:3-7`); the shader archive holds 25,758 programs and a
`victory warm --used` of 4,010 pipelines on Windows took 567 s on 8 jobs with
per-pipeline **median 202 ms, p90 2,977 ms, p99 10,764 ms, max 19,421 ms**
(`docs/findings.md:345-350`, D3D12 path on an RTX 5090 D; the driver compiler
is the same, so this is the stall a cold Linux run would see **[inferred]**).
The Linux logs show 0.09 ms median / 11.7 ms p99 / 21 ms max over 3,481
sampled `ms=` values **[measured]** only because `~/.cache/nvidia/GLCache`
(80 MB here) was warm; on a cold driver cache expect the Windows distribution.
In-game, compile stutter is the product problem, not the legal screen.

### 3.2 Key under each option

(a) **EDS1/2/3 + vertex-input dynamic + unused attachments** (monolithic
pipelines, one per key): `{VS hash, PS hash, rect-GS flag, colour formats,
depth/stencil format only if depth or stencil test enabled, sample count}`.
Dynamic: everything else in the table (topology, stride/layout, cull, front
face, depth, stencil, blend, write mask, logic op, polygon mode, depth bias).
The pipeline declares ~30 dynamic states; the recorder must set them before
the first draw, so `Draw` becomes a tracked `DynState` initialised to the
title's defaults at list start.

(b) **GPL** (four libraries, linked; the pipelines of (a) become link results):

| library | contents | key |
|---|---|---|
| vertex-input interface | `VkPipelineVertexInputStateCreateInfo`, input assembly | with VID and dynamic topology: **one global library**, no key |
| pre-rasterization shaders | VS (+ rect GS), layout, viewport, rasterization state, `VkPipelineRenderingCreateInfo` view mask | `{VS hash, rect-GS flag}` (+ static raster state if not dynamic) |
| fragment shader | PS, layout, depth/stencil, multisample | `{PS hash}` (+ depth state if not dynamic) |
| fragment output interface | colour blend state, attachment formats, samples | `{colour formats, depth/stencil format, sample count}` (+ blend if not dynamic) |

With (a)'s dynamic state *also* on, each library keys on shader hash alone, and
the interface library on formats only: a handful of objects for the whole run.
The final pipeline is `{pre-raster, fragment, output}` triple. Interpolation
decorations need not match between VS and PS libraries on this driver
(`graphicsPipelineLibraryIndependentInterpolationDecoration` true). Every
library takes the one shared layout, so `INDEPENDENT_SETS` is unnecessary
**[inferred]**; the emitter must agree on VS-output/PS-input locations without
the driver reconciling them (a PS input the VS does not write is undefined, an
unread VS output is fine), so add an interface check in `victory-spirv-emit`.
Link-time vs optimized: `VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION` is the slow
path; fast-link (`graphicsPipelineLibraryFastLinking` true) is the default and
what the first draw uses. Build libraries with
`RETAIN_LINK_TIME_OPTIMIZATION_INFO`, then compile the optimized monolithic
pipeline on a background thread and swap the handle in the table for later
binds. Existing streams hold the old handle, so never destroy a pipeline (the
file already says it never does, `vulkan.rs:21-23`). All libraries go through
the `VkPipelineCache` (which `make()` currently skips).

(c) **Shader objects**: no pipelines and no key at all. `vkCreateShadersEXT`
per (shader hash, stage), unlinked, `{VS, PS, rect-GS-per-VS}`; formats are not
in anything, because pass formats come from `vkCmdBeginRendering` and every
state is dynamic. Binding is `vkCmdBindShadersEXT(stages, handles)` and the
stages not in use (GS when not a rect list, tess) must be bound `VK_NULL_HANDLE`
**[inferred]**. Every dynamic state the spec lists as required for the bound
stages must have been set before each draw (about 30 states; same set as (a)
plus vertex input and viewport/scissor with count), so the tracker defaults the
full block at list start. Persistence is the driver's binary only:
`vkGetShaderBinaryDataEXT` plus `shaderBinaryUUID` (measured above), our own
cache file; a `VkPipelineCache` does not cover them.

## 4. Recommendation

**GPL as the stutter fix, built on (a) as its precondition; shader objects as a
measured spike, not the plan.** Reasons, weighed:

* *Stutter*: (b) and (c) both make the compile unit the shader. (b) keeps a
  one-bind draw, so per-draw CPU is unchanged; (c) adds 2-3 shader binds and
  ~30 state sets per draw (delta-tracked, still more calls than a pipeline
  bind), measured nowhere yet. At the 2,000-pipeline / 3,000+ draws-per-frame
  scale seen (`frame=1985 draws=9658` in `target/loop/next-padL`), draw CPU
  matters.
* *Descriptor buffer / push descriptors*: graphics uses push set 0 and an
  UPDATE_AFTER_BIND sampled set (`pipeline.rs:89-160`); compute-style heap
  layouts use `DESCRIPTOR_BUFFER_EXT` (`:170-185`). Pipelines/libraries using
  descriptor buffers need `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT` and,
  I believe, the flag consistent across the linked libraries; shader objects
  take set layouts at creation without a flag **[inferred, verify with the
  layer]**. This is a wash because graphics currently does not use descriptor
  buffers.
* *Caching*: libraries and monolithic pipelines persist in `VkPipelineCache`
  (and, optionally, `VK_KHR_pipeline_binary`, internal cache enabled by the
  driver), and the existing `victory warm` job format (`warm.rs:64-75`) stays
  valid. Shader objects need a second binary cache keyed on `shaderBinaryUUID`.
* *Tooling*: `frame_dump::register_pipeline` and the harness' `pipelines_built`
  key on `VkPipeline` handles. Shader objects have none. To my recollection
  RenderDoc and the layers cover GPL better than shader objects **[inferred]**;
  DXVK ships GPL on NVIDIA as a precedent **[from memory]**.
* *NVIDIA notes* **[from memory, unverified]**: fast link is cheap but the
  fast-linked pipeline can lose cross-stage optimisation, hence the background
  optimised relink; unlinked shader objects defer part of the work to first
  draw. Test both on this machine rather than trusting that.
* *Recorder simplification*: with all state dynamic, `pipeline/draw_state.rs`
  (`topology`, `bind_topology`, `stride`, `elements`, `blend`, `depth_stencil`,
  `opens[]`) shrinks to `{shaders, colour formats}`; `bind_topology` and the
  topology/stride re-bind paths (`topology.rs:25`, `state.rs:395-420`,
  `views.rs:146-160`) disappear because the title's call is the Vulkan command
  (`IASetPrimitiveTopology` -> `SetPrimitiveTopology`, `IASetVertexBuffers` ->
  `BindVertexBuffers2` / `SetVertexInput`). `inject::passes`
  (`pipeline/inject.rs`) no longer has to *choose* a pipeline per pass format
  for the depth-less case, and the shaders+state bind need not be rebuilt when
  `ClearTarget` closes and reopens a pass (`stream.rs:672-700`). Colour formats
  still need the pass-open injection under (a) and (b); under (c) the pipeline
  injection vanishes entirely (state persists across `vkCmdEndRendering` in the
  command buffer **[inferred]**). Spec scope for `vkCmdBindPipeline`,
  `vkCmdBindShadersEXT` and the `vkCmdSet*` commands is "Both", yet
  `stream.rs:626-640` says a bind outside the pass "does not take": re-measure
  with the validation layer before deleting the `held` / `last_bind`
  machinery.

Independent of the choice: **make pipeline creation off-thread and cached**
(null `VkPipelineCache` at `vulkan.rs:600`; compile under the queue lock at
`:308`). That is most of the stutter by itself and needs no extension.

### Migration steps (each mergeable alone, each with its proof)

Coordinate with the agents editing the listed files before starting.

0. **Counters.** Log `pipelines`, distinct (VS,PS), and per-key-field distinct
   counts at exit (not just at powers of two); count null binds. Files:
   `victory-gpu/src/pipeline/vulkan.rs`, `victory-harness/src/report.rs`
   (`pipelines_built`). Proof: baseline table for the legal screen,
   `--repeat 3`. **Done** (`d500ebfa`): 48 pipelines, 13 (VS,PS), 0 null binds.
   The old "1,995 null binds" was the report's 2,000-line tail cap, not a
   count: they ran about one per presented frame (5k-11k per run) and are 0
   since `6eda30d1`.
1. **Enable and plumb features.** Chain `ExtendedDynamicState{,2,3}Features`
   with the bits in section 2, `VertexInputDynamicState`,
   `DynamicRenderingUnusedAttachments`; add `Extensions` flags and
   `Extensions::describe` lines. Files: `device/create.rs:360-376`,
   `device/features.rs`. Proof: `vulkaninfo`-like log line; `--diff` picture
   identical, 0 VUIDs (`--fail-on-vuid`), same frames.
2. **Dynamic list + commands, no behaviour change.** Add `SetCullMode`,
   `SetFrontFace`, `SetPrimitiveTopology`, `SetDepth*`, `SetStencil*`,
   `SetColorBlend{Enable,Equation}`, `SetColorWriteMask`, `SetBlendConstants`,
   `SetVertexInput`, `BindVertexBuffers2` as `Command` variants and
   `CommandBuffer::set_*` wrappers. Files: `stream.rs` (`Command`, `name_of`,
   `record`), `command/render.rs`, `command/record.rs`. Proof: stream unit
   tests (`stream.rs` tests) plus frame identical.
3. **Pipeline declares them dynamic.** `Pipeline::graphics` lists the dynamic
   states; the key loses `@s`, `@b`, `@z`, elements, topology (rect list
   stays). `make()` stops reading `draw.stride/blend/depth_stencil`. The
   *title-side* sources (`set_pipeline`, topology, vertex-buffer calls)
   instead push the commands at call time. Files: `victory-vulkan/src/pipeline.rs`
   (1141-1305), `victory-gpu/src/pipeline/vulkan.rs` (key 634-690, `make`),
   `pipeline/draw_state.rs`, `list.rs:1441-1520`, `list/state.rs:395-420`,
   `list/views.rs:136-160`. Proof: `pipelines=` count on the legal screen
   (48 -> 26, what the report's `if dynamic` line predicts), topology/stride re-bind paths
   removed (grep count 0), frames and `--assert-picture drawn` unchanged,
   `--diff` identical.
4. **Fix the latent state with the new knobs.** Wire the title's cull
   (currently always `None`), blend constants (`OMSetBlendFactor`), write mask
   and blends of targets 1..7 through the dynamic commands. Files:
   `pipeline/description.rs`, `list/state.rs`. Proof: `--diff` shows only the
   intended pixels moving; each change one commit.
5. **Drop the depth format from the key** where depth and stencil tests are off
   (the legal screen's `d130` passes): `dynamicRenderingUnusedAttachments`
   removes `VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`
   (`inject.rs:41-44`). Files: `vulkan.rs` key, `pipeline.rs`. Proof:
   `bind_in` no longer needs `command`; keys 26 -> 23 on the 20 s legal-screen
   run (the `if dynamic` line predicts it); VUID count stays 0 with the
   validation layer.
6. **Simplify injection.** `inject::passes` injects only
   `{pipeline, sets, vertex, index}` from the opening-time snapshot;
   delete `bind_topology`, `stride`, `elements`, `blend`, `depth_stencil` from
   `Draw`. Files: `pipeline/inject.rs`, `draw_state.rs`. Proof: null-bind
   warning count 0, `a6da596`'s glyph draws still drawn
   (`--screenshot last --diff`), lines of `draw_state.rs` down.
7. **Async + cached creation.** Move `make()` out of the queue lock onto a
   worker; pass `Cache::handle()` instead of null; a draw whose pipeline is not
   ready is the existing "refused for now" path (WITHOUT_FORMATS style) with
   `FAIL_ON_PIPELINE_COMPILE_REQUIRED` for the cache-only probe. Files:
   `vulkan.rs`, `frame.rs:73`, `warm.rs`. Proof: `--cpu`/`perf-boot` queue-lock
   hold time, cold vs warm `~/.cache/nvidia` runs, worst frame time.
8. **GPL.** Add `LIBRARY` create flags and four library builders in
   `victory-vulkan/src/pipeline.rs` (new `pipeline/library.rs` to stay under the
   line cap); key tables per library in `vulkan.rs`; fast-link on first use,
   background optimised relink with `RETAIN_LINK_TIME_OPTIMIZATION_INFO`;
   `victory precompile` builds libraries. Files: `device/create.rs` (extension),
   `pipeline.rs`, `warm.rs`, `vulkan.rs`, `frame_dump.rs` (register the link).
   Proof: cold-cache first-boot worst frame time and pipelines compiled on the
   draw path (target: ~0 on the second boot, and fast-link under 1 ms);
   `--diff` identical for fast-linked vs optimised.
   **Partly done, opt-in** (`VICTORY_GPL=1`; `VICTORY_GPL_LTO=1` links with
   link-time optimisation): `victory-vulkan/src/pipeline_library.rs` (four
   builders + link), `victory-gpu/src/pipeline/linked.rs` (part tables: vertex
   input by topology class, pre-rasterization by VS + rect stage + integer
   inputs, fragment by PS, output by formats); anything else falls back to
   the whole pipeline. Legal-screen flow, `--for 30 --repeat 2`: 19 pipelines
   either way, linked from 17 pre-raster + 10 fragment + 2 output parts, 0
   refused, no crash or stall; GPL runs pixel-identical to each other and
   463-473 px from the baseline runs, which differ from each other by 936 px
   (an animated element). Compile time 428/896 ms vs 131/182 ms, but those
   were first-ever library compiles against a warm whole-pipeline cache, so
   not a fair comparison.
   **The default now** (`VICTORY_GPL=0` off; it was opt-in for the
   measurements below, taken with `VICTORY_GPL=1`). **Since then:** `victory precompile` builds every
   translation's parts into the cache file a run reads (`linked/precompile.rs`:
   non-rect and rect pre-raster per VS, fragment per PS; a VS a run retypes for
   integer inputs is not covered). Its whole-pipeline step writes that file
   too (it used to write `pipelines/vulkan`, which no run read). A fast-linked
   pipeline is relinked with link-time optimisation on a worker and bound in its
   place (`vulkan/made.rs`, `VICTORY_GPL_RELINK=0` keeps the fast link). Every
   part and link reports whether the cache answered
   (`VK_EXT_pipeline_creation_feedback`), printed as `libraries` in the soak
   report. Measured with `__GL_SHADER_DISK_CACHE=0`, so only our cache counts:
   precompile 926+926 pre-raster and 2,106 fragment parts from 3,180
   translations in 0.9 s (20 MB). A run after it: 17/17 pre-raster and 10/10
   fragment parts from the cache, compile 56 ms in all vs 184 ms cold. A second
   boot: 16/16, then 17/17 on the third with the cache written a second after
   the last part (it was dropped when a run ended inside that second). Fast
   links at most 10-65 us; optimised relinks 10-114 ms cold on the worker,
   about 1 ms once cached. Pictures: at 60 s the baseline and GPL batches show
   the same two frame classes, and the matching pair differs only in the band
   where two baseline runs also differ. Validation layer, 30 s: `--fail-on-vuid`
   PASSED with and without GPL (0 error lines), the same one
   `pCode-08742` line in both.
9. **Shader-object spike** behind `VICTORY_SHADER_OBJECTS=1`: bind VS/PS/GS,
   same state commands. Proof: draw-CPU per frame (`perf-boot`), frame time at
   `frame=...draws=9658`-scale loads, cold-start stalls. Decide keep or drop by
   data.

## 5. Presentation, latency, DGC, memory

**Present id2 / wait2** (`VK_KHR_present_id2`, `present_wait2`): give each
present an id and let the CPU wait until that image is on screen, which bounds
frames in flight and gives a real display-latency number. Today the harness
counts presented frames only (`frames_presented` 16,770 in 20 s, ~840 fps of a
loading screen, so nothing paces). Do it with the first real frame-pacing work,
not before; `ash::khr::present_wait2` exists. One-commit plumbing in
`presenter.rs`/`present.rs`.

**`swapchain_maintenance1`** (needs instance `VK_KHR_surface_maintenance1` and
`VK_KHR_get_surface_capabilities2`, both listed): a present fence tells when
the image is safe to release (no `vkDeviceWaitIdle` on resize/shutdown), and
`VICTORY_PRESENT` modes (`swapchain/policy.rs:38-60`) can switch without
recreating the swapchain. Do it when resize or mode switching starts to hitch;
low risk, `ash::ext::swapchain_maintenance1` exists.

**`VK_NV_low_latency2`**: Reflex-style sleep and markers so input sampling
lands late in the frame. Only useful once the title's own loop is paced and
only on NVIDIA; the Windows path already has Streamline (`streamline.rs`)
for DLSS/frame generation, so check whether Streamline's Reflex covers it
there. Do it last of the three; gate on the device extension.

**`VK_EXT_device_generated_commands`**: this driver's DGC offers the D3D12
shape directly (`INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT`, pipeline
or shader-object execution sets up to 16,384, `dynamicGeneratedPipelineLayout`),
so a title's `ExecuteIndirect` signature with root-constant, vertex-buffer or
index-buffer changes between draws is a one-to-one `vkCmdExecuteGeneratedCommandsEXT`
instead of what `command/indirect.rs` can do (counted draw, multi-draw,
dispatch). Not needed for the legal screen; do it when a title signature
(`signature.rs`) contains non-draw arguments, and after step 8 because the
execution set wants stable pipelines or shader objects.

**`VK_EXT_memory_budget`**: per-heap `heapBudget` / `heapUsage` through
`vkGetPhysicalDeviceMemoryProperties2`. The allocator (`allocator.rs`) reports
its own usage and the harness enforces `--vram` from outside; budget lets the
process shrink caches before the driver does. Trivial to enable (one extension
name, one struct); do it with the first streaming-heavy scene, and add a
`vram budget` line to the harness report.
