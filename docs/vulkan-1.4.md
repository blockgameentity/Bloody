# Vulkan 1.3/1.4 features beyond the dynamic-state plan

Status: proposal, 2026-12-03. Nothing here is implemented. Written against
`main` at `ba6ed22f` (pipeline counters `d500ebfa` and feature enablement
`ba6ed22f` are in). Scope: what [`docs/vulkan-dynamic-state.md`](vulkan-dynamic-state.md)
does **not** schedule. That document owns EDS1/2/3, vertex input dynamic state,
unused attachments, GPL, shader objects, pipeline cache use, and its section 5
(present id/wait, swapchain_maintenance1, low latency, DGC, memory budget) as
*parked* items. This one re-evaluates the parked items with measured driver
data, adds the 1.4 core and roadmap-2024 items it never looked at, and orders
all of it. It does not edit the other document; where a step here overlaps a
parked item it says so and takes ownership of the *scheduling* only.

Marks follow the other document: **[measured]** = read from `scripts/shell
vulkaninfo` this session, from the source on this tree, or from a report in
`target/loop`. **[inferred]** = reasoning from the spec or memory; verify with
the validation layer first. **[unknown]** = not checked, and the step says how.

Two other branches were read, read-only, so this plan composes with them:

* *dynamic-state phase 2* (steps 2-9 of the other document), starting in
  another agent. Files it will own: `victory-vulkan/src/{pipeline.rs,stream.rs,
  command/*}`, `victory-gpu/src/pipeline/*`, `list/{state,views}.rs`.
* *zero-copy per-draw path* (`worktree-agent-a76c9bf8bca1c532c`, 5 commits:
  `fa2b8c88` Arc snapshots + hashed pipeline key, `2ec96fc9`/`7afca78b`
  `alloc-probe`, `134fd5b7`, `6eda30d1` null-bind fix, `dc18ba85`). It touches
  `victory-gpu/src/{record.rs,list/*,pipeline/{draw_state,inject,vulkan}.rs}`,
  `victory-vulkan/src/{stream.rs,command/render.rs}`. Its measured number is
  process allocations per submission (1465 -> 70, `alloc-probe`), plus the
  null-bind WARN count (7,484 -> 0 per 20 s). **Everything below that edits the
  same files is ordered after both branches land**, or is explicitly
  file-disjoint.

## 1. Driver reality (this machine)

`scripts/shell vulkaninfo` **[measured]**: GPU0 NVIDIA GeForce RTX 4090,
driver 620.73.4, device Vulkan 1.4.357, instance 1.4.363. One graphics+compute+
transfer+sparse family with 16 queues, a compute+transfer family with 8, a
transfer family with 2 (plus video and optical flow). Heaps: device-local 23.99
GiB (budget reported 20.57 GiB at idle), host 23.26 GiB; five memory types
including `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` (the type `mirror.rs` uses).
Other adapters (Intel RPL-S Mesa 26.3.1, llvmpipe) are also listed; every
claim below is for GPU0 unless it says otherwise.

| item | value on RTX 4090 |
|---|---|
| Vulkan 1.4 features | **all 21 true**: `pushDescriptor`, `hostImageCopy`, `dynamicRenderingLocalRead`, `maintenance5/6`, `indexTypeUint8`, `vertexAttributeInstanceRateDivisor`/`ZeroDivisor`, `shaderSubgroupRotate`(+`Clustered`), `shaderFloatControls2`, `shaderExpectAssume`, `pipelineRobustness`, `pipelineProtectedAccess`, `globalPriorityQuery`, `rectangularLines`, `bresenhamLines`, `smoothLines`, `stippled*Lines` |
| 1.4 properties | `maxPushDescriptors` 32; `dynamicRenderingLocalReadDepthStencilAttachments` and `...MultisampledAttachments` true; `defaultRobustness{StorageBuffers,UniformBuffers}` DISABLED, `...VertexInputs` ROBUST_BUFFER_ACCESS_2, `...Images` ROBUST_IMAGE_ACCESS_2; `copySrc/DstLayouts` 28 layouts each (incl. `GENERAL`, `SHADER_READ_ONLY_OPTIMAL`, `COLOR_ATTACHMENT_OPTIMAL`); `maxCombinedImageSamplerDescriptorCount` 1 |
| `VK_EXT_descriptor_buffer` | features all true (`descriptorBufferPushDescriptors`, `ImageLayoutIgnored`, `CaptureReplay`). Descriptor sizes: sampled image **4 B**, sampler **4 B**, combined image sampler 4 B, uniform buffer 8 B, storage buffer 16 B. Offset alignment 64, 32 bindings, 4,000 embedded immutable samplers |
| **`VK_EXT_descriptor_heap`** (rev 1) | `descriptorHeap` true, `...CaptureReplay` true. `maxResourceHeapSize` 32 MiB, `maxSamplerHeapSize` 128 KiB, image descriptor 32 B / align 32, buffer descriptor 16 B / align 8, sampler 32 B, `minResourceHeapReservedRange` 0x17a00 (94 KiB), `maxPushDataSize` **256 B**, `maxDescriptorHeapEmbeddedSamplers` 2,032, `sparseDescriptorHeaps` true |
| `VK_KHR_device_address_commands` | `deviceAddressCommands` true (rev 1) |
| descriptor indexing limits | `maxPerStageDescriptorUpdateAfterBindSampledImages` and `maxDescriptorSetUpdateAfterBindSampledImages` **1,048,576**; `maxPerStageUpdateAfterBindResources` 4,294,967,295; `maxBoundDescriptorSets` 32; `maxPushConstantsSize` **256** |
| `VK_EXT_device_generated_commands` | `deviceGeneratedCommands`, `dynamicGeneratedPipelineLayout` true; 16,384 pipelines/shader objects; 32 tokens; 4,194,303 sequences; input modes `VULKAN_INDEX_BUFFER` and `DXGI_INDEX_BUFFER`; stages include `TASK`/`MESH` |
| `VK_EXT_mesh_shader` | `taskShader`, `meshShader`, `multiviewMeshShader` true; 128 invocations, 28,672 B mesh shared, 16,384 B payload |
| `VK_EXT_memory_priority` / `pageable_device_local_memory` / `memory_budget` | all true / true / listed |
| sparse | `sparseBinding`, `sparseResidencyBuffer/Image2D/Image3D/Aliased`, 2-16x MSAA residency true; `sparseAddressSpaceSize` 1 TiB; sparse on every family |
| robustness | `VK_KHR_robustness2` and `VK_EXT_robustness2`: `robustBufferAccess2`, `robustImageAccess2`, `nullDescriptor` true; `VK_EXT_image_robustness` listed |
| presentation | `VK_KHR_present_id`, `present_id2`, `present_wait`, `present_wait2` true; `VK_EXT_swapchain_maintenance1` and `VK_KHR_swapchain_maintenance1` true; **`VK_EXT_present_timing` rev 3** (`presentTiming`, `presentAtAbsoluteTime`, `presentAtRelativeTime` true); `VK_KHR/EXT_present_mode_fifo_latest_ready` listed; `VK_NV_low_latency2` rev 3 listed |
| diagnostics | `VK_EXT_device_fault` rev 2 and `VK_KHR_device_fault` (`deviceFault` true, `deviceFaultVendorBinary` false); `VK_EXT_device_address_binding_report` listed; `VK_EXT_calibrated_timestamps` / `KHR_` listed |
| ROV and friends | `VK_EXT_fragment_shader_interlock`: `fragmentShaderPixelInterlock` and `...SampleInterlock` true; `VK_KHR_fragment_shader_barycentric`, `VK_EXT_sample_locations`, `VK_EXT_conservative_rasterization`, `VK_EXT_custom_border_color` (`customBorderColors` true), `VK_KHR_ray_query` (`rayQuery` true), `VK_KHR_draw_indirect_count`, `VK_KHR_shader_subgroup_rotate`, `VK_KHR_unified_image_layouts` listed |

ash: the pinned rev 80e5856 (`Cargo.toml:36`) has wrappers for
`ext::descriptor_heap`, `ext::device_generated_commands`, `ext::mesh_shader`,
`ext::swapchain_maintenance1`, `khr::present_wait2`, `khr::device_address_commands`
and `nv::low_latency2`; `memory_priority`, `memory_budget`, `pageable_device_
local_memory`, `present_id` are struct-only (no commands needed)
**[measured: listing of the checkout under `~/.cargo/git/checkouts/ash-*`]**.
`VK_EXT_present_timing` has no wrapper there **[unknown for commands: not
listed in `ext/`]**.

## 2. What is enabled, and what is actually used

`device/create.rs:362-378` asks for these device extensions: swapchain, BDA,
descriptor buffer, multi_draw, conditional rendering, robustness2, external
memory host/dma-buf/fd; `ba6ed22f` adds the dynamic-state group
(`device/dynamic_state.rs`). `features.rs:257-272` enables **every** Vulkan 1.4
core feature the adapter offers except `globalPriorityQuery`,
`pipelineProtectedAccess` and the line-rasterization bits (the builder never
sets them). Enabled is not used; the table is the honest state **[measured:
`rg` over `crates/`]**:

| 1.4 / roadmap feature | enabled | used in the live path |
|---|---|---|
| `pushDescriptor` | yes | **yes**: set 0 (root-parameter block) is a push-descriptor set (`pipeline.rs:95-125`), pushed per draw by `Command::PushDescriptorBuffer` (`stream.rs:139`, `pipeline/vulkan.rs:250`); `VICTORY_PUSH_DESCRIPTORS=0` falls back |
| `hostImageCopy` | yes | **yes**: `upload::host_upload` (`upload.rs:173,224-252`), `refresh_region` (`upload.rs:263-325`, the glyph-cache refresh), `readback.rs:108`, `image.rs:181` |
| `maintenance5` | yes | **yes**: inline `VkShaderModuleCreateInfo` (`device/shader.rs:41`), `A8_UNORM` (`format.rs:79`); not yet `PipelineCreateFlags2`, `vkCmdBindIndexBuffer2` |
| `maintenance6` | yes | no (`vkCmdBindDescriptorSets2`, `vkCmdPushConstants2`, `vkCmdPushDescriptorSet2` unused) |
| `dynamicRenderingLocalRead` | yes | no (no input attachments in any recorded pass) |
| `indexTypeUint8`, `vertexAttributeInstanceRate{,Zero}Divisor` | yes | no. Index types are only `UINT16`/`UINT32` (`stream.rs:446-454`); the vertex binding is always `VERTEX` rate, one binding 0 (`pipeline.rs:1176-1190`), and the title's `slot_class`/`step_rate` are read and thrown away (`victory-gpu/src/pipeline.rs:1036-1043`, `_slot_class`, `_step_rate`) |
| `shaderSubgroupRotate`, `shaderFloatControls2`, `shaderExpectAssume` | yes | no (emitter does not emit them) |
| `pipelineRobustness` | yes | no (no `VkPipelineRobustnessCreateInfo` chained) |
| `robustness2` (`nullDescriptor`, `robustBufferAccess2`) | yes | enabled; emitter switch not driven by it (`docs/vulkan-backend.md`, work item 6) |
| `synchronization2` | yes | **yes** for barriers (`command/record.rs:357-390`), **no** for submits: `queue_submit` v1 with `ALL_COMMANDS` wait stages (`command/mod.rs:100-114,158,202`) |
| `timelineSemaphore` | yes | **yes**: `sync::Timeline` is every `ID3D12Fence` (`sync.rs:121-217`), `record.rs:112-231` |
| `VK_EXT_descriptor_buffer` | yes | **partly**: heaps in descriptor-buffer memory and `vkGetDescriptorEXT` writes (`descriptor/buffer.rs`, `texture.rs`), bound by `set_descriptor_offsets` (`stream.rs:108`, `buffer.rs:662-696`). `Layout::from_signature` (`pipeline.rs:170`) has **no caller outside tests**; the graphics path uses set 0 + set 1 below |
| `VK_EXT_external_memory_host` | yes | yes (`mirror.rs`, `heap.rs`) |
| memory priority / pageable / budget | **no** | no |
| `VK_EXT_swapchain_maintenance1`, `present_id/wait` | **no** | no. `tune.rs:266-300` has a `present_wait` bool that nothing reads **[unknown: `rg` finds only tune.rs and its tests]** |
| DGC, mesh shader, sparse, device_fault, interlock | **no** | no. `warm.rs:35-50` refuses stage 13 (mesh) and amplification by name |

Hand-emulated today, in the order they matter for this document:

* **Descriptors.** Set 1 is `SAMPLED_COUNT = 256` combined image samplers
  (`pipeline.rs:51`), written one at a time with `update_sampled_raw`
  (`pipeline.rs:916`) from `bind_sampled_texture` (`pipeline/textures.rs:51`:
  `slot = 1 + (raw-1) % 255`) and `bind_placed_texture` (`:103`: `slot = 128 +
  (raw-128) % 128`). Two defects follow from the code, not from a run **[measured:
  source]**: the two rings **overlap** on slots 128..255, and both **wrap onto
  slots a recorded-but-unexecuted draw still names** once more than 255
  distinct textures are bound between submissions. The device offers 1,048,576
  (section 1), so 256 is a choice, not a limit. Whether a title run hits the
  wrap is **[unknown]**; step 1 counts it.
* **Root parameters.** `write_slice` (`pipeline.rs:~625`) copies each draw's up
  to 64 root addresses into a 512-byte slice of a 4,096-slice mapped ring
  (`PARAMETERS_SLICES`, `pipeline.rs:526-533`), at *record time*, and the draw
  later pushes `{buffer, offset, 512}` into set 0. The ring is indexed
  `fetch_add % 4096` with no fence, so a submission with more than 4,096 draws
  in flight reads a slice already overwritten. A 20 s soak logged
  `frame=1985 draws=9658` (`docs/vulkan-dynamic-state.md` section 4) but whether
  that is per frame or cumulative is **[unknown]**; `VICTORY_SLICE_STAMP=1`
  (`pipeline.rs:541-561`) already detects the overwrite. The same code uses a
  `std::sync::Mutex` with `unwrap_or_else(|e| e.into_inner())` (`pipeline.rs:516,
  ~634`), which AGENTS.md calls the tell for the wrong lock.
* **Render-target layouts and barriers.** The title's `ResourceBarrier` is
  recorded on the wire (`list/thin.rs:738`) but the Vulkan path synthesises its
  own: a process-global layout table (`target_layout.rs`) and one
  `ALL_COMMANDS/MEMORY_WRITE -> COLOR_ATTACHMENT_OUTPUT` image barrier per
  attachment at every `BeginTarget` (`stream.rs:797-830`).
* **Glyph cache.** `target::refresh_mapped` (`target/made.rs:216-290`)
  `memcmp`s the whole mapped texture every 4 ms (0.2 ms for 2048x2048, its own
  comment) and `vkCopyMemoryToImage`s the changed band. It already is the host
  image copy; what is hand-made is the *change detection*.
* **Robustness.** `robust.rs` and the emitter's clamps; the "null-pipeline-bind
  WARN class" is **not** a descriptor problem: it is a `vkCmdBindPipeline` with a
  null host pipeline (`pipeline/vulkan.rs` `bind_command`, `WITHOUT_FORMATS`),
  fixed at the source by `6eda30d1` on the zero-copy branch (7,484 -> 0). Null
  *descriptors* are a separate matter, section 3.9.

## 3. The candidates

Each: D3D12 concept, today, support, win, risk, dependencies, measurement.
"Report number" names a field of `victory-soak`'s `report.json`/`report.txt`
(frames presented, `median_frame_ms`, `median_draws`, `median_preparing_ms`,
`frames.durations_ms` p50/p99, `rss`/`vram`, `pipelines` + `null_binds`, `message
classes`, VUID count) or of `alloc-probe` on the zero-copy branch.

### 3.1 Descriptor model: one big array, descriptor buffer, or descriptor heap

* *D3D12*: a shader-visible CBV/SRV/UAV heap (up to 1,000,000) and a sampler heap
  (2,048); SM 6.6 `ResourceDescriptorHeap[i]`; root signature = push constants,
  root descriptors (GPU VAs) and tables (heap offsets). The title's heap is
  RDNA descriptor memory (`descriptor.rs`: views 32 B, samplers 16 B), written by
  the CPU with ordinary stores and observed by the GPU at draw time.
* *Today*: see section 2. Heap bytes are decoded into Vulkan descriptors by
  `descriptor.rs`/`sync_heaps` (`VICTORY_HEAP_SYNC`), the graphics shaders
  sample set 1 by a slot number, and the root signature's tables never become
  `VkDescriptorSetLayout`s (`from_signature` unused).
* *Options*, in increasing distance from today:
  1. **Widen set 1** to 65,536 (or 1,048,576, the measured limit) update-after-
     bind, partially-bound entries, separate `SAMPLED_IMAGE` and `SAMPLER`
     arrays. Core 1.2, no extension, no layout-flag mixing. Cost: pool memory
     (a descriptor is 4 B in descriptor-buffer terms; pooled sets are larger,
     **[unknown]** how much for 1 M entries) and `vkUpdateDescriptorSets` per
     bind, as today. Removes both slot-ring defects.
  2. **Descriptor buffer for set 1** (and set 0): one buffer per frame in flight
     holding sampled-image/sampler descriptors at 4 B each (1 M entries = 4 MiB
     **[measured sizes]**), written with `vkGetDescriptorEXT` straight into
     mapped memory (code exists: `descriptor/buffer.rs`), bound once per
     submission with `vkCmdBindDescriptorBuffersEXT` and selected per draw with
     offsets (`Command::SetDescriptorOffsets`, `stream.rs:108`, already exists). Removes
     `vkUpdateDescriptorSets`; the layout needs `DESCRIPTOR_BUFFER_BIT_EXT`,
     which is **the same flag the GPL step has to agree on across libraries**
     (other document, section 4) and which shader objects accept without a
     flag **[inferred]**. Real coupling: do it *before* GPL, or the GPL
     libraries are built twice.
  3. **`VK_EXT_descriptor_heap`** (rev 1, measured: heap 32 MiB, push data 256 B,
     32-byte image descriptors, embedded samplers, **no pipeline layout**: shader
     bindings are mapped to heap offsets at pipeline/shader-object creation).
     This is the closest Vulkan object to D3D12's model and to `D3D12 SM6.6
     ResourceDescriptorHeap`, and it removes the descriptor-set-layout/pipeline-
     layout objects (and with them `Layout`, `from_signature`'s set layout,
     `dynamicGeneratedPipelineLayout`). But it is brand new, the validation layer
     and RenderDoc coverage is **[unknown]**, and whether libraries and DGC
     accept it is **[unknown]**. `maxPushDataSize` 256 equals `maxPushConstantsSize`
     256: no more root-constant room than push constants.
* *Win*: correctness (the aliasing defects), CPU per draw (`update_sampled_raw`
  and `vkCmdBindDescriptorSets` of set 1), and for 2/3 a structural match for
  `Shape::Heap` signatures.
* *Risk*: option 1 low; 2 medium (layout flag coupling, update-after-bind is
  gone, so a heap slot rewritten while in flight is the title's problem as on
  D3D12, and `descriptorBindingUpdateUnusedWhilePending` true makes that legal
  **[measured]**); 3 high (new).
* *Dependencies*: touches `pipeline.rs` layout + `stream.rs` binds, i.e. the
  **same files as dynamic-state steps 3, 5, 6, 7 and 8**. Option 1 is a
  constant change plus `textures.rs` (disjoint); do it first. Option 2 goes
  after dynamic-state step 7 and before step 8 (GPL). Option 3 is a spike after
  the shader-object spike (step 9).
* *Measure*: step 1 counters (slot reuse per submission must be 0 and
  textures-bound-per-frame is the number that justified the width);
  `median_preparing_ms` and `median_frame_ms` for the CPU win; `--screenshot
  last --diff` pixel-identical for the correctness claim.

### 3.2 Root parameters via buffer device address (the parameter block)

* *D3D12*: root CBV/SRV/UAV are 64-bit GPU virtual addresses and root constants
  are 32-bit words, both inside the root signature's 64 DWORDs.
* *Today*: already BDA for *contents* (`OpConvertUToPtr`, `shaderInt64`); the
  *table of addresses* is a push-descriptor storage-buffer binding re-pushed per
  draw (section 2), which costs a `vkCmdPushDescriptorSet` + a dynamic-offset
  slice, and needs the 4,096-slice ring.
* *Plan*: pass **one 8-byte push constant** holding the BDA of the slice
  (`PhysicalStorageBuffer64`), and read the 64 words through it. Set 0, the
  push-descriptor layout, `PARAMETERS_BINDING` and the `STORAGE_BUFFER_DYNAMIC`
  fallback disappear; `Command::PushDescriptorBuffer` carries 8 bytes instead of
  `{buffer, offset, range, sampled_set}`. Pushing the *whole* block as push
  constants is not possible: 64 x 8 = 512 B > 256 B (measured
  `maxPushConstantsSize`; 128 B is only the guaranteed minimum). `VK_KHR_device_
  address_commands` (true) removes the last `VkBuffer` handle from copies and
  fills; **[unknown]** whether it is worth its own step.
* *Also fixes*: the slice ring becomes a per-submission arena sized by the
  submission, with the timeline value as its fence (the recorder already knows
  `last_submit`, `record.rs:134-142`), instead of `% 4096`.
* *Win*: CPU per draw (one `vkCmdPushConstants` vs one `vkCmdPushDescriptorSet`
  + an extra bind of set 1), simplicity (no push-descriptor feature path, no env
  fallback), correctness (ring wrap). GPU: one extra dependent load per
  parameter read, the same as today's SSBO load.
* *Risk*: medium. The emitter (`victory-spirv-emit` `module::parameters`) and
  the shader-cache key change (`docs/vulkan-backend.md`: key = content + build
  hash, so all cached SPIR-V misses once). Every pipeline gets a push-constant
  range, which also makes the one shared layout constant (`from_signature`
  already has the range, `pipeline.rs:181-193`).
* *Dependencies*: emitter + `pipeline.rs` layout: serialise with dynamic-state
  step 3 (it edits `Pipeline::graphics` right next to it) and with the zero-copy
  branch (`command/render.rs`, `pipeline/vulkan.rs:250`). Best done as the
  **first** step after both land, since 3.1 option 2 then only has set 1 to move.
* *Measure*: `median_preparing_ms`, `median_frame_ms` at the 9,658-draw scale
  (`target/loop/next-padL`), `alloc-probe` per submission (must not rise),
  `VICTORY_SLICE_STAMP` mismatches (must be 0), `--diff` identical picture.

### 3.3 Dynamic rendering, local read, and the pass model

* *D3D12*: render passes (`BeginRenderPass`) or plain `OMSetRenderTargets`;
  there is **no D3D12 equivalent of an input attachment**. A title reads a
  render target it is writing only through a UAV/ROV, which is not local read.
* *Today*: pure dynamic rendering (`command/render.rs`, `BeginTarget` /
  `ClearTarget`/`EndRendering`), a pass reopened with `LOAD` whenever the title
  changes targets, `target_layout::load_op`. Local read would let a pass that
  *samples its own output* stay open; no recorded pass does.
* *Verdict*: no work until a title needs it. The properties are favourable
  (`dynamicRenderingLocalReadDepthStencilAttachments` and `...Multisampled...`
  true) so a later feedback-loop or tile-deferred trick is not blocked. The
  related, *actionable* items are `loadOp = NONE` / `storeOp = NONE`
  (`VK_EXT_load_store_op_none` is core 1.4 **[inferred]**) for passes that
  neither clear nor write an attachment (`ClearTarget` + reopen churn,
  `stream.rs:672-700`), and a pass-open barrier narrower than `ALL_COMMANDS`
  (3.5). Both are in files the dynamic-state plan edits; leave to its step 6.

### 3.4 Host image copy (the mapped glyph cache)

* *D3D12*: `WriteToSubresource`-style host writes to a texture, or the
  console's linear texture that the CPU writes in place and the GPU samples.
* *Today*: **already adopted** (section 2): upload, `refresh_region`, readback.
  `host_image_copy` removes the staging buffer, the queue submit and the
  `vkDeviceWaitIdle` that `upload::upload` otherwise needs (`upload.rs:209`).
  1.4 lists 28 copy layouts, `GENERAL` and `SHADER_READ_ONLY_OPTIMAL` included,
  so the copy can run into an image the GPU may be reading without the layout
  transition. `identicalMemoryTypeRequirements` is **false** **[measured]**, so
  a host-copy image must not be assumed to share a memory type with its
  `OPTIMAL` twin; nothing here relies on it.
* *What is left*, in decreasing value:
  1. **Change detection** (`memcmp` every 4 ms, whole texture): replace with the
     dirty hint the title already gives indirectly (`note_mapped`,
     `memory_changed`, `target/made.rs`) where it exists, else keep. The
     compare is bounded (0.2 ms per 4 ms per mapped texture) and its own
     comment says it was a quarter of the run's CPU at one-per-frame, so the cap
     is the fix and more is not clearly worth a step **[unknown: a
     `--cpu`/`perf-boot` share for `refresh_mapped` is not recorded]**.
  2. **No copy at all**: bind the title's mapped memory as a `VK_IMAGE_TILING_
     LINEAR` image via `external_memory_host` (the mirror already imports it).
     Sampled linear `R8_UNORM` support on this driver is **[unknown]** (query
     `vkGetPhysicalDeviceImageFormatProperties2` with `LINEAR` +
     `SAMPLED`); linear sampling is slow and capped, and the glyph cache is 2048
     x 2048 A8, so this is a measured spike, not a plan.
  3. The "torn frame" caveat in the comment (rows written while a list in
     flight samples them) is a synchronisation fact that `host_image_copy`
     does not change. Note it, do not fix it here.
* *Measure*: `refresh_mapped` rows-reached log line count, `--screenshot last
  --diff` (glyphs present), `median_preparing_ms`.

### 3.5 Synchronization2 and timeline semaphores

* *D3D12*: fences (monotonic 64-bit values, `GetCompletedValue`, waits) and
  explicit resource barriers (transition, UAV, aliasing).
* *Today*: timeline = fence, **done and correct** (`sync.rs`, `record.rs`). Barriers
  are sync2 (`command/record.rs:357`). Gaps: (a) **submit still v1**
  (`vkQueueSubmit`, `command/mod.rs:114,158,202`) with a blanket `ALL_COMMANDS`
  wait stage per semaphore; (b) every attachment transition at `BeginTarget` is
  `ALL_COMMANDS -> COLOR_ATTACHMENT_OUTPUT` (`stream.rs:813`), a full pipeline
  drain per target per pass open; the title's real barrier is dropped (section 2).
* *Plan*: `vkQueueSubmit2` (`SubmitInfo2`: per-wait stage mask, timeline value in
  the semaphore info, no `TimelineSemaphoreSubmitInfo` chain) is a mechanical,
  behaviour-neutral change in `command/mod.rs` and `presenter.rs`. The valuable
  part is narrowing the pass-open barrier: source stage = what the last use of
  *that image* was (`COLOR_ATTACHMENT_OUTPUT`/`FRAGMENT_SHADER`/`TRANSFER`), which
  needs per-image last-use tracking next to `target_layout`. That is a
  behaviour change that **can** reintroduce a hazard: gate on
  `VICTORY_BARRIER_TEST=skip` style switch and `--fail-on-vuid` with
  synchronization validation (`VK_LAYER_KHRONOS_validation` syncval,
  **[unknown]** if available in the dev shell).
* *Win*: GPU time (less drain; magnitude **[unknown]**, bounded by how often a
  target is reopened: `BeginTarget` count per frame is in `List::counts`),
  clarity. *Risk*: low for submit2, medium for barrier narrowing.
* *Dependencies*: submit2 is file-disjoint from dynamic state (`command/mod.rs`,
  `presenter.rs`); the barrier narrowing is in `stream.rs`, so after the
  zero-copy branch and dynamic-state step 6.
* *Measure*: submit2: no number moves (`--diff` identical, 0 VUIDs). Barrier:
  `median_frame_ms` and the GPU-side frame time from the timeline file
  (`present_timeline.rs`) at a heavy scene; barriers per frame (count
  `Command::Barrier` in `frame-dump.txt`).

### 3.6 Presentation, pacing and latency

* *D3D12*: `IDXGISwapChain::Present`, `SetMaximumFrameLatency` + the frame-latency
  waitable object, `GetFrameStatistics`; the title itself paces on the
  waitable and on fences.
* *Today*: one in-flight fence, `wait_for_fences(u64::MAX)` before each submit
  (`presenter.rs:149,239`), acquire with `u64::MAX` (`swapchain/object.rs:190`),
  FIFO unless `VICTORY_PRESENT` says otherwise (`swapchain/policy.rs:38-92`). A
  loading screen presents ~840 fps (20 s soak: 16,770 frames), so nothing paces
  and `frames_presented` is a throughput benchmark, not a frame-rate.
* *Items* (the other document parked all three):
  * **`swapchain_maintenance1`** (true): present fences (image-release without
    `vkDeviceWaitIdle`; the one in `presenter.rs:509` is on resize/shutdown),
    switch present modes without recreating the swapchain, and
    `VK_EXT_swapchain_maintenance1`'s deferred allocation. Low risk, no title
    visibility. *Value*: resize/mode-switch hitch; the presenter is the only
    place to touch (`presenter.rs`, `swapchain/*`), file-disjoint from every
    other plan. **Do early.**
  * **`present_id2` + `present_wait2`** (true; `tune.rs` already has a
    NVIDIA/Ada `present_wait` knob): present with an id, wait for "on screen",
    giving a bounded frames-in-flight and a real present-to-glass number.
    Implement the D3D12 *waitable object* with it
    (`SetMaximumFrameLatency` -> wait for `present_id - N`). Pacing **changes
    `frames_presented`** (it caps it): do not call a lower number a regression;
    the number that moves is `frames.durations_ms` p99 and *its variance*.
  * **`VK_EXT_present_timing`** (rev 3, true here): actual present timestamps and
    a `presentAtAbsoluteTime`/relative schedule; the one extension that answers
    "when did the display scan this out". New, no ash wrapper
    **[unknown]**; **spike only** (3.14).
  * **`VK_NV_low_latency2`** (rev 3, NV only): Reflex sleep/markers. Useful only
    after a real paced loop exists *and* only if the title's own input sampling
    is late in the frame (it is a 60 Hz title, so **[unknown]**); `streamline.rs`
    has Reflex on the Windows path. **Not now.**
  * `VK_KHR_present_mode_fifo_latest_ready` (listed): "FIFO, but replace stale
    queued images": the mode a 60 Hz title on a 144 Hz panel wants. Cheap to try
    in `policy.rs` once present_wait exists (`VICTORY_PRESENT=latest`).
* *Measure*: `frames.durations_ms` (median/p99), the `present` rows of the
  timeline file, `frames_presented`/s under `VICTORY_PRESENT=fifo` and `mailbox`
  (the *uncapped* baseline must be taken with `mailbox`, not with a new pacer).

### 3.7 Device-generated commands for `ExecuteIndirect`

* *D3D12*: `ExecuteIndirect` with a command signature whose arguments are draw,
  draw-indexed, dispatch, **mesh dispatch**, VB/IB changes, root constants and
  root CBV/SRV/UAV addresses, optionally with a count buffer.
* *Today*: `command/indirect.rs` covers counted draw/dispatch and `VK_EXT_multi_
  draw`; non-draw arguments in a signature go through `signature.rs` lowering
  and `victory-gpu/src/indirect.rs` (a large file whose `ID3D12GraphicsCommandList`
  uses show it is Windows host-side code; how much of it the Linux path shares
  is **[unknown]**). `list/thin.rs:615` receives `ExecuteIndirect`.
* *Support*: measured above. `DXGI_INDEX_BUFFER` input mode means the title's
  index-buffer-view argument is taken as-is; 32 tokens; pipeline *or* shader-
  object execution sets (16,384) so it composes with GPL (step 8) and shader
  objects (step 9); `dynamicGeneratedPipelineLayout` lets the token-set layout
  differ from the bound one.
* *Win*: correctness for signatures with root-constant/VB/IB changes between
  draws (a hand loop of draws plus pushes costs CPU, and cannot read a count
  the GPU produced). CPU only if such signatures are common. *Risk*: high:
  preprocess buffers, execution sets, an `ExecuteIndirect` count that the GPU
  writes (title-dependent). *Dependencies*: after dynamic-state step 8; needs
  3.2 (root parameters as an address) because a token that sets root-CBV
  addresses writes 8-byte *pointers*, which is exactly the BDA-of-the-block form.
* *Measure*: **[unknown]** how many signatures a title uses with which argument
  kinds: `victory census` or `--hle-trace` on a signature creation; that census
  decides. Until it exists, **not scheduled**.

### 3.8 Mesh shaders

* *D3D12*: `DispatchMesh`, amplification (task) shader, `D3D12_INDIRECT_ARGUMENT_
  TYPE_DISPATCH_MESH`; the title's stage table names `amplification` and
  `mesh` stages (`pipeline/known.rs:45`, `description.rs:213`); `README-fxceless.md:214`
  says "mesh shaders for the world".
* *Today*: refused: `warm.rs:35-50` ("this backend does not enable
  VK_EXT_mesh_shader") and `list/state.rs:131` ignores `dispatch_mesh`
  (`draw_ignored`). Windows replay carries the command (`replay/wire.rs:347`).
* *Support*: `VK_EXT_mesh_shader` true (task + mesh, multiview mesh), limits
  128 invocations / 28 KiB shared / 16 KiB payload, a superset of D3D12's mesh
  shader tier 1 limits **[inferred]**. The emitter (`victory-spirv-emit`)
  would need `MeshEXT`/`TaskEXT` execution models, `SetMeshOutputsEXT`, payload.
* *Win*: **a missing picture, not a speed-up**: whatever the world draws with
  mesh shaders draws nothing today. How many pipelines and draws is
  **[unknown]**: `victory warm --used` or `victory census` over the pipeline
  book gives "stage 13 pipelines used"; that number decides this item and must
  be taken before anything is built.
* *Risk*: high (emitter work is the cost; the Vulkan side is small).
  *Dependencies*: GPL's pre-raster library can hold a mesh shader instead of a
  vertex shader **[inferred]**, so build it with the key from dynamic-state step 8
  in mind; DGC token `DISPATCH_MESH`. *Measure*: pipelines/draws that were
  refused (`unbound.rs` reason `mesh`), and the picture (`--assert-picture
  drawn`, `--diff`).

### 3.9 Robustness: robustness2, null descriptors, `pipelineRobustness`

* *D3D12*: out-of-bounds typed/structured reads return 0, writes dropped; null
  descriptors read zero (required by D3D12 resource binding tier 3);
  uninitialised descriptors in the heap are undefined but never fault.
* *Today*: `nullDescriptor` + `robustBufferAccess2` enabled (`create.rs:~430`),
  `robustImageAccess2` **not** (`robust.rs` and the features struct ask only for
  the first two **[measured]**); the emitter's `RAW_OFFSET_MAX` clamp and its
  null-view branch remain behind `robust.rs`'s switch. Set 1's unwritten slots
  are partially bound, and slot 0 is a stand-in white texture
  (`textures.rs:15-17`), a hand-made null descriptor.
* *Plan*: (a) enable `robustImageAccess2` (true; also `VK_EXT_image_robustness`
  core in 1.3 `robustImageAccess`, true) so an out-of-range texel fetch reads 0
  instead of the unspecified value it may today; (b) once set 1 is an array of
  `nullDescriptor`-able entries, write a `VK_NULL_HANDLE` view for an
  unpopulated slot (`VK_EXT_robustness2` allows it, and maintenance6 extends
  it) and delete the white stand-in only when a title is shown to *expect* zero,
  not white; (c) `pipelineRobustness` (1.4, true; defaults measured: storage and
  uniform buffers DISABLED, vertex inputs and images ROBUST_*_2) lets each
  pipeline say which accesses must be robust: a pipeline the emitter knows has
  clamped offsets can opt storage out and recover the cost of
  `robustBufferAccess2` on its loads (a few percent on bandwidth-bound loads
  **[inferred]**). It is the only way to keep robustness on for *translated*
  shaders without paying for it on *hand-clamped* ones.
* *Risk*: (a) trivial, (b) behaviour change, (c) medium, needs a per-shader
  decision. *Dependencies*: (c) edits `Pipeline::graphics` (dynamic-state step 3
  territory), so after. *Measure*: GPU frame time on a load-heavy scene for (c);
  `--diff` for (a),(b); `message classes` for any new VUID.

### 3.10 Memory: priority, budget, pageable, map_memory2, placed/sparse

* *D3D12*: `SetResidencyPriority`, `QueryVideoMemoryInfo`, `MakeResident`/`Evict`;
  heaps, committed, **placed** (many resources in one heap, aliasing) and
  **reserved/tiled** (sparse) resources; `CopyPageMappingsBatchX` and
  `UpdateTileMappings` for the console's page model (`docs/vulkan-backend.md`
  mapping table).
* *Support* **[measured]**: `memoryPriority` true, `pageableDeviceLocalMemory`
  true, `VK_EXT_memory_budget` listed (heap 0 budget 20.57 GiB of 23.99 GiB at
  idle), `VK_KHR_map_memory2` listed, sparse as in section 1.
* *Today*: `allocator.rs` is `gpu-allocator` (a TLSF sub-allocator, no
  priority, no budget query); the harness enforces `--vram` from outside
  (`vram_proc.rs`); mapped memory is persistent (`mirror.rs`, `heap.rs`), so
  `map_memory2` buys nothing (no map/unmap cycle) **[measured]**.
* *Plan*:
  1. **`memory_budget`** (parked in the other document, section 5): read
     `heapBudget`/`heapUsage` through `vkGetPhysicalDeviceMemoryProperties2`;
     report `vram budget` in the harness next to the external `vram`. Zero-risk
     and **enable-only**.
  2. **`memory_priority` + `pageable_device_local_memory`**: set 1.0 on render
     targets and the descriptor/parameter buffers, 0.5 on textures and 0.1 on
     staging/streamed data via `VkMemoryPriorityAllocateInfoEXT`. With
     `pageableDeviceLocalMemory` the driver demotes low-priority allocations
     under pressure instead of failing `vkAllocateMemory`. This **requires
     `gpu-allocator` to pass the chain**: **[unknown]** whether the pinned
     version has a hook (`AllocationCreateDesc` has no priority field in the
     version at `allocator.rs:88-108` **[unknown]**); otherwise the `Heap`
     path (`heap.rs`) is the place and the allocator stays as is.
  3. **Placed resources / aliasing, reserved resources**: placed resources map
     to *one `VkDeviceMemory` bound at several offsets with `VK_IMAGE_
     CREATE_ALIAS_BIT`* (core 1.1), not to sparse; they are a memory-model
     feature the title already exercises through `heap.rs` + `mirror.rs`.
     Sparse (`sparseBinding`, `sparseResidencyAliased`, 1 TiB address space)
     is the right object only for D3D12 **reserved** resources and
     `UpdateTileMappings`, and needs a queue with `SPARSE_BINDING` (true on
     every family, **[measured]**) and `vkQueueBindSparse` ordered with the
     timeline (it has to signal/wait the same semaphore). **[unknown]** whether
     any measured title uses reserved resources; `victory census` over
     `CreateReservedResource` calls answers it. Not scheduled.
* *Measure*: `vram` in the report vs `--vram` guard trips (zero trips under a
  forced budget cap), `message classes` for allocation failure, RSS peak.

### 3.11 Device fault, address binding report, diagnostics

Not in the request, but the highest value-to-risk item found: AGENTS.md's
**BLIND** verdict (device lost, no VUID, "when no layer names a GPU fault") is the
most expensive failure mode on this tree, and the driver offers
`VK_KHR_device_fault`/`VK_EXT_device_fault` (`deviceFault` true;
`deviceFaultVendorBinary` false) and `VK_EXT_device_address_binding_report`
(allocation/binding events by address, so a BDA pointer that faults can be named
by the allocation it fell off). Enable at device creation, call
`vkGetDeviceFaultInfoEXT` on `VK_ERROR_DEVICE_LOST` in the code that already
dumps "the commands in flight when the card went away" (`record.rs`, `queue.rs`
`wait_idle`/`tdr.rs` sites). Whether NVIDIA fills `pAddressInfos` (fault address
+ precision) is **[unknown]**: the call can only be measured by provoking a
fault (`VICTORY_*_TEST` switches do not; a `--hle-ret`-style fault injection
would). Cost: one extension, one struct, ~60 lines in the loss path. *Measure*:
a forced-fault run shows an address in `report.txt`; no change on healthy runs.

### 3.12 Pipeline-adjacent 1.4 items (small, mostly enable-and-use-when-needed)

| item | D3D12 concept | verdict |
|---|---|---|
| `maintenance5` `PipelineCreateFlags2`, `vkCmdBindIndexBuffer2` (explicit size), `vkGetRenderingAreaGranularity`, `vkGetImageSubresourceLayout2`, `VK_FORMAT_A8_UNORM` | index buffer view with size, A8 | `bindIndexBuffer` already carries a `size` (`stream.rs:178-179`); using `BindIndexBuffer2` gets the OOB-robust index fetch of a view smaller than the buffer. Do with dynamic-state step 2/3's `Command` edits |
| `maintenance6` `vkCmdBindDescriptorSets2`, `vkCmdPushConstants2`, `vkCmdPushDescriptorSet2`, `VK_NULL_HANDLE` in `BindIndexBuffer` | root constants | push constants with a pipeline-less layout (`VkPushConstantsInfo.layout` may be null with `VkPipelineLayoutCreateInfo` chained) are *required* by 3.1 option 3 and by GPL without a layout; otherwise nothing |
| `vertexAttributeInstanceRateDivisor` | `D3D12_INPUT_ELEMENT_DESC::InstanceDataStepRate` N > 1 | the title's step rate is discarded today; the divisor belongs to dynamic-state step 3's `SetVertexInput` (it carries `divisor` per binding). **Flag it to that owner**, no separate step |
| `indexTypeUint8` | none: D3D12 has only `R16_UINT`/`R32_UINT` index formats | not worth it |
| `rectangularLines`/`bresenhamLines`/`smoothLines`/stippled | none (D3D12 lines are one width, no stipple) | not worth it |
| `shaderSubgroupRotate`(+`Clustered`) | SM 6.x `WaveReadLaneAt`/quad ops | emitter work, only if a translated shader has a rotate pattern; **[unknown]** |
| `shaderFloatControls2` | `precise`/`NoContraction`/fast-math flags, denorm modes | a correctness tool for translated shaders (D3D12's `precise` is *defined*; today the emitter may lose it). Emitter-side; **[unknown]** whether a bug traces to it |
| `shaderExpectAssume` | none | not worth it |
| `globalPriorityQuery` / `VK_KHR_global_priority` (1.4) | `D3D12_COMMAND_QUEUE_PRIORITY_{NORMAL,HIGH,GLOBAL_REALTIME}` | the title's high-priority compute queue; matters only with multi-queue (3.13) |
| `pipelineProtectedAccess` | PlayReady/PROTECTED resources | not worth it (no protected content) |
| `loadOp NONE` | 3.3 | see there |

### 3.13 Multiple queues (found, not asked)

D3D12 has direct, compute and copy queues; the title may use all three.
`device/queue.rs` creates **one** queue (`PRIORITY` 1.0, family chosen once)
and everything, including `Recorder::execute`, serialises through it
(`Device::queue_access`). The device offers an 8-queue compute family and a
2-queue transfer family **[measured]**. Async compute is the one place where the
console's own graph overlaps work the driver can overlap. Cost: a queue per
`ID3D12CommandQueue`, cross-queue timeline waits (the semaphores already
support it), ownership transfers avoided because `sharingMode` can be
`CONCURRENT` for buffers and **not** for the render targets (`EXCLUSIVE` needs
queue-family ownership barriers on images). **[unknown]** whether a measured
title submits to a compute queue concurrently at all; the HLE queue creation
call count answers it. Not scheduled; listed because it is where the next
10-20% GPU time would come from on a compute-heavy world **[inferred]**.

### 3.14 ROV, barycentrics, ray query, present timing: noted, no plan

`fragment_shader_interlock` (pixel and sample interlock true) is Vulkan's only
route to D3D12 **ROV** (`RasterizerOrderedTexture2D`), and
`VK_KHR_fragment_shader_barycentric` to `SV_Barycentrics`. Both are
emitter features gated by a title using them (**[unknown]**; SM 6.1/6.3).
`rayQuery`/acceleration structures are the DXR path already described in
`docs/fork-ray-tracing.md` and `dxr.rs`; not this document.

## 4. How this composes with the other two plans

```
zero-copy branch ----------\                  (files: record.rs, list/*, draw_state, inject, vulkan.rs)
dynamic-state steps 2-9 ----+-> they edit stream.rs / pipeline.rs / vulkan.rs
this document, disjoint ----> presenter.rs, swapchain/*, sync.rs, device/create.rs,
                              upload.rs, allocator.rs/heap.rs, harness report
this document, shared -------> pipeline.rs layout (3.1, 3.2, 3.9c), stream.rs (3.5 barrier, 3.12)
```

* **Zero-copy** shrinks the per-draw CPU path; it makes 3.2's CPU claim harder
  to see (the baseline allocation count is already 70/submission) but does not
  conflict. Re-take `alloc-probe`/`median_preparing_ms` after it merges and use
  *that* as the baseline for 3.1/3.2.
* **Dynamic-state step 3** rewrites `Pipeline::graphics` and the layout call
  site; 3.2 changes the layout's *contents* (push-constant range, no set 0).
  Do 3.2 right *after* step 3's merge (one conflict-free rebase), or give step 3
  the push-constant-range as part of its own change and keep 3.2 emitter-only.
* **GPL (step 8)**: needs one answer to "descriptor buffer flag on or off for
  every library". Choosing 3.1 option 2 *before* step 8 makes that a constant.
  Option 3 (descriptor heap) changes the question to "no layout at all" and
  should wait for step 9's shader-object result.
* **DGC (3.7)** needs 3.2's pointer form to write root addresses in a token.
* The phase-1 counters (`d500ebfa`) already print distinct keys and null binds;
  this plan adds counters of its own as step 1.

## 5. Ranked, phased plan

Each step is mergeable alone, with the number that proves it. "Baseline" =
`scripts/shell ./target/debug/victory-soak --for 20 --stall 5 --out target/loop/<n>
--vram 1024 --repeat 3 --parallel 3 --screenshot last -- ./target/debug/victory
run <title> --execute`, `VICTORY_PAD=off` for the prompt screen and
`VICTORY_PAD=legal` for the walk, as AGENTS.md's "Already measured" does; every
before/after pair is `--diff`'d.

Ranked by (value x certainty) / (risk x edit-conflict):

| rank | step | value | risk | conflict with |
|---|---|---|---|---|
| 1 | 1 counters | unblocks 2-5 | none | none |
| 2 | 2 memory budget + priority + pageable | robustness under pressure | low | none |
| 3 | 3 device fault + address binding report | BLIND diagnosis | low | none |
| 4 | 4 swapchain_maintenance1 + `robustImageAccess2` | hitch-free resize; read-0 | low | none |
| 5 | 5 widen set 1 to 64K+, fix slot rings | **correctness** | low-med | `textures.rs` only |
| 6 | 6 `vkQueueSubmit2` | tidy | low | none |
| 7 | 7 present_id2/wait2 pacing | latency | med | none (frames metric changes) |
| 8 | 8 root block via one BDA push constant | CPU/correctness | med | step 3 of dyn-state |
| 9 | 9 descriptor buffer for set 1 | CPU | med | GPL |
| 10 | 10 per-image barrier narrowing | GPU | med | stream.rs |
| 11 | 11 pipelineRobustness per shader | GPU | med | step 3 |
| 12 | spikes: descriptor heap, DGC, mesh, present_timing | decided by counts | high | later |

### Migration steps

0. **Land the other two.** Nothing below that shares files starts before
   dynamic-state step 3 and the zero-copy branch merge; steps 1-7 are
   file-disjoint and may start now.

1. **Counters, no behaviour change.** Per submission and per run, to the log and
   the pipeline-counters file the harness already reads
   (`report_pipelines.rs`): distinct sampled textures bound, **slot reuse before
   the submission that last named the slot executed**, root slices written per
   submission and the maximum over a run, `Command::Barrier` and `BeginTarget`
   counts per frame, host-image-copy bytes per second, and `heapBudget`/`heapUsage`
   (needs step 2). Files: `pipeline/textures.rs`, `pipeline.rs`
   (`write_slice`), `record.rs`, `report_pipelines.rs`. Proof: the baseline
   table, and the `[unknown]`s in sections 2, 3.1, 3.2 turned into numbers. If
   slot reuse or slice wrap is non-zero, steps 5 and 8 are bugs, not
   optimisations, and move to the front.

2. **Memory budget, priority, pageable.** Enable `VK_EXT_memory_budget`,
   `memory_priority`, `pageable_device_local_memory` (+ their feature structs) in
   `device/create.rs`/`features.rs` with `Extensions` flags and `describe()`
   lines; read the budget and print it in the harness; pass
   `VkMemoryPriorityAllocateInfoEXT` where the owning allocation allows it
   (`heap.rs`, then `allocator.rs` if `gpu-allocator` can). Proof: `vram budget`
   line in `report.txt`; zero VUIDs; frames and `--diff` unchanged; a run with
   `--vram` forced below the working set no longer ends in an allocation
   failure but in a demotion (RSS/VRAM before/after).
   **[measured, done]** `device/extras.rs` (own module, so the dynamic-state
   edits to `device/create.rs` stay disjoint), `budget.rs`. Enabled here:
   `memory_budget`, `memory_priority`, `pageable_device_local_memory`
   (`VICTORY_EXTRAS=0` turns the whole group off for an A/B). `report.txt`
   prints `vram budget 20297 MiB budget, 321 MiB usage, peak 321 MiB` on the
   legal screen. A/B `--repeat 3 --parallel 2 --for 30` (`target/loop/s2-ab0`
   vs `s2-ab1`): same outcome every time, the pictures differ only by the
   usual timing spread (6.90M-6.91M non-bg px both sides), submissions
   27-42k (extras off) vs 43-50k (on; machine noise from the other agents'
   soaks, no regression); validation run: 3 VUID lines both with and without
   (`VUID-VkShaderModuleCreateInfo-pCode-08742`, pre-existing, 0 new). **Not
   measured:** the demotion under a forced budget (`--vram` is enforced from
   outside by the harness, and 321 MiB is far below any budget here).

3. **Device fault.** Enable `VK_EXT_device_fault` (or the KHR form) and
   `device_address_binding_report`; on `ERROR_DEVICE_LOST` print the fault
   description and any address; on `--features` flag only the binding report
   (it is a debug-messenger source, not free). Files: `device/create.rs`,
   `record.rs`/`tdr.rs`. Proof: a deliberately faulted run (`VICTORY_VERTEX_TEST`
   with a bad address, or a `--patch` that stores through a garbage pointer)
   shows an address in `report.txt`; healthy runs are byte-identical.
   **[measured, done]** `device/fault.rs`: `Device::fault_report`/`log_fault`
   (called where `record.rs` sets `lost`), `Device::provoke_fault` (a compute
   dispatch storing through `0xdead0000`; unit test
   `a_store_to_garbage_names_itself`, and `VICTORY_FAULT_TEST=1` in a soak).
   **NVIDIA does fill the addresses.** Output of the soak (`target/loop/s3-fault`):
   `device fault: address 0xdead0000 (+/- 0x1000) type WRITE_INVALID` and
   `address 0xdefdfeb950 (+/- 0x10) type INSTRUCTION_POINTER_FAULT`, printed
   above the `BLIND (the device was lost 1x)` verdict and in `report.json`
   `device_fault`; the description string is empty. The harness reads
   `VICTORY_DEVICE_FAULT=<file>`. **Dropped:** `device_address_binding_report`
   is only an opt-in (`VICTORY_ADDRESS_BINDING_REPORT=1`) feature enable with
   no consumer: events arrive through a `VK_EXT_debug_utils` messenger, which
   the instance code does not create; with the fault address already named it
   is not worth a messenger now.

4. **swapchain_maintenance1 and `robustImageAccess2`.** Present fences for image
   release (no `vkDeviceWaitIdle` on resize, `presenter.rs:509`), mode switch
   without recreate; separately, set `robustImageAccess2` in the robustness
   chain. Files: `presenter.rs`, `swapchain/*`, `device/create.rs`. Proof: resize
   stress (`--repeat` with window resize) shows no stall >N ms; `--diff`
   identical; 0 VUIDs.
   **[measured]** *Done:* `VK_EXT_swapchain_maintenance1` is enabled with its
   instance half (`VK_EXT_surface_maintenance1` + `get_surface_capabilities2`;
   `device extras: ... swapchain_maintenance1=yes` in the log) and
   `robustImageAccess2` is in the robustness chain (`robust_image_access2=yes`),
   both in the step-2 commit (`device/extras.rs`): 0 new VUIDs
   (3 pre-existing both ways), pictures within the run-to-run spread.
   *Dropped:* the present-fence code (per-image `SwapchainPresentFenceInfoEXT`,
   waiting for a retired swapchain's presents instead of an idle device) was
   written and reverted, because it cannot be proven here: **the swapchain
   cannot be created without a window on this driver**. A headless test
   (`VK_EXT_headless_surface`, instance extension accepted by the loader)
   fails in `vkGetPhysicalDeviceSurfaceFormatsKHR` with `Extension specified
   does not exist`: the NVIDIA ICD has no headless surface, and every soak is
   headless (no swapchain at all), so only an interactive Wayland/X11 run
   exercises `Presenter`. Shipping an unmeasured change to the present path
   was judged worse than leaving it. The resize stall, present-mode switching
   without a recreate, and step 7's `present_id2`/`present_wait2` all need
   that same interactive run.

5. **Widen set 1; fix the slot rings.** `SAMPLED_COUNT` to 65,536 (the limit is
   1,048,576), allocate by a free-list keyed on the submission's timeline value
   instead of `% 255` / `128 + % 128`; separate the `bind_placed_texture` range
   from `bind_sampled_texture`. Files: `pipeline.rs:51`, `pipeline/textures.rs`.
   Proof: step 1's slot-reuse counter reads 0; `pool` memory delta in RSS; frames
   and `--diff` identical on the legal screen; a title scene with >255 textures
   (the world) no longer shows a texture swap on screen (`--diff` to a
   pre-change capture, which is the evidence for a wrap).
   **[measured, done]** `SAMPLED_COUNT` 256 -> 65,536 (also in the emitter's
   own `SAMPLED_COUNT`, so the SPIR-V array matches the layout), and the two
   rings are now disjoint halves (`1..32768` ordinary, `32768..` placed)
   instead of a free-list: step 1's counter showed 22-43 binds per run, so
   reuse in flight needs 32k distinct textures between two submissions and the
   counter stays as the tripwire (`slot_reuse_inflight` 0 in 12 of 12 runs).
   The placeholder write is a heap `Vec` now (65,536 x 24 B would be a 1.5 MiB
   stack array). ABAB `--for 30 --repeat 3 --parallel 2` (`s5-narrow-*`,
   `s5-wide-*`; the machine is shared, so noisy): submissions 34-55k narrow vs
   31-56k wide, median 48k vs 38k, i.e. possibly a 10-20% lower loading-screen
   throughput from the wider array (boot-time placeholder write); pictures in
   the usual spread, 0 null binds, 34 pipelines both. Not measured: a world
   scene with >255 textures (the title never leaves the loading art here), and
   pool memory (the 1M-entry test was not run; 65,536 allocates fine).

6. **`vkQueueSubmit2`.** `SubmitInfo2` with per-semaphore stage masks, timeline
   values in `SemaphoreSubmitInfo`; `ALL_COMMANDS` only where it was a
   placeholder. Files: `command/mod.rs`, `presenter.rs`, `sync.rs`. Proof: 0
   VUIDs with `VK_LAYER_KHRONOS_validation` (sync validation if available),
   frames and picture identical, timeline waits unchanged
   (`timeline waits Nx` in `--repeat`).
   **[measured, done]** `submit2.rs` (`Sem`, `submit`; v1 fallback without
   `synchronization2`) now backs `command/mod.rs` (`submit`,
   `submit_timeline{,_many}`) and `Timeline::signal`; waits stay `ALL_COMMANDS`
   (the title's fence waits cross queues, no narrower stage can be vouched
   for) and signals are after `ALL_COMMANDS`. Validation run
   (`target/loop/s6-vuid`): the same 3 pre-existing VUID lines
   (`08742`), 0 new; plain `--repeat 3 --parallel 2` (`s6-plain`): same
   outcome 3 of 3, 34 pipelines, 0 null binds, 0 timeline waits. Syncval was
   not available/checked. *Not converted:* the two `presenter.rs` submits
   (window-only, unmeasurable here, see step 4).

7. **Presentation pacing.** `present_id2`/`present_wait2` in `presenter.rs` plus
   a frames-in-flight bound; expose the D3D12 waitable object through it; try
   `fifo_latest_ready`. Gate on the device extension (`tune.rs`'s `present_wait`
   becomes a real switch). Proof: `frames.durations_ms` p50/p99 and the present
   timeline vs the `mailbox` baseline; `frames_presented` falls *by design*:
   record the cap as the new baseline.
   **[not done]** Blocked by the same fact as step 4: every soak is headless
   and presents no swapchain (and `VK_EXT_headless_surface` does not work on
   this ICD), so `present_id2`/`present_wait2`, the waitable object and
   `fifo_latest_ready` have nothing to be measured on; frame time and latency
   need an interactive window run (state it out loud per AGENTS.md). Nothing
   was written, rather than shipping an unmeasured change to the present path.

8. **Root block as a BDA push constant** (3.2). Emitter reads the block through a
   push-constant pointer; `Layout` loses set 0 and gets one 8-byte range; the
   ring becomes a per-submission arena fenced by the timeline value.
   Files: `victory-spirv-emit` `module::parameters`, `pipeline.rs`,
   `pipeline/vulkan.rs`, `stream.rs`, `command/render.rs`. Proof:
   `median_preparing_ms`/`median_frame_ms` at the 9,658-draw scale, `alloc-probe`
   not up, `VICTORY_SLICE_STAMP` mismatches 0, picture identical, shader cache
   rebuilt once (cold boot noted).

9. **Descriptor buffer for set 1.** One descriptor buffer per frame in flight,
   written with `vkGetDescriptorEXT` (4 B per sampled image), bound once per
   submission, selected per draw by offset. Files: `pipeline.rs`, `stream.rs`
   (`SetDescriptorOffsets`), `descriptor/buffer.rs`. Proof: `vkUpdateDescriptorSets`
   count per frame 0 (step 1 counter), `median_preparing_ms`, `--diff`
   identical. *Before* dynamic-state step 8.

10. **Narrow the pass-open barrier.** Per-image last-use stage/access beside
    `target_layout`; `BeginTarget` source = that, not `ALL_COMMANDS`.
    Files: `target_layout.rs`, `stream.rs`. Proof: `median_frame_ms` and GPU
    frame time at a heavy scene; **0 VUIDs and `--diff` identical in 3 of 3
    `--repeat` runs**, with `VICTORY_BARRIER_TEST=skip`-style kill switch left in
    for a release.

11. **`pipelineRobustness`** per pipeline for shaders whose offsets the emitter
    clamped (3.9c): GPU time on a load-heavy scene, 0 VUIDs, no reads of the
    wrong value (`--diff`).

12. **Spikes, decided by the counts above, none before.** Each is behind an env
    switch and ends in "keep" or "drop" with a number:
    * descriptor heap (3.1 option 3), after the shader-object spike (dynamic-state 9);
    * DGC `ExecuteIndirect` (3.7), if the signature census shows non-draw args;
    * mesh shaders (3.8), if `victory warm --used` shows used stage-13
      pipelines;
    * `VK_EXT_present_timing` (3.6) for a present-to-glass histogram;
    * a linear-image alias of the glyph cache (3.4 item 2);
    * multi-queue (3.13).

## 6. Not worth it now

| item | why not |
|---|---|
| `dynamicRenderingLocalRead` | no D3D12 concept to translate; no pass reads its own output (3.3). Revisit only for a translator-invented technique |
| `indexTypeUint8` | D3D12 has no 8-bit index format |
| line rasterization / stippled / smooth / rectangular lines | D3D12 has one line mode and no stipple |
| `pipelineProtectedAccess`, protected memory | no protected content |
| `shaderExpectAssume` | no source concept; emitter gain unmeasurable |
| `VK_KHR_map_memory2` | all mappings are persistent; there is no map/unmap cycle to improve |
| `VK_NV_low_latency2` | NV-only, needs a paced loop first; Windows has Streamline's Reflex; revisit after step 7 |
| `VK_KHR_device_address_commands` as its own step | folds into step 8 if the `VkBuffer` removal helps there; no number says otherwise |
| sparse for placed resources | placed resources are aliasing in one `VkDeviceMemory`; sparse is for *reserved* resources and nothing here uses them **[unknown]**: census first |
| rewriting the glyph cache to a linear alias | the 4 ms `memcmp` is bounded and `host_image_copy` already removed the staging cost; spike only |
| descriptor heap now | rev 1, no tool coverage **[unknown]**, and a layout-less model rewrites `Layout`/`from_signature`, GPL and DGC at once; 3.1 option 2 gets most of the CPU win with a flag the GPL step needs to decide anyway |
| `shaderSubgroupRotate`, `shaderFloatControls2` | emitter-side, and no known miscompile traces to them **[unknown]** |
| moving off `gpu-allocator` for placed/aliased allocation | the heap path (`heap.rs`) already owns the aliasing-capable memory; replacing the allocator is a rewrite for no measured gain |

## 7. Left [unknown], with how to settle each

* **[measured, step 1]** Whether a title run wraps set 1's 255 slots or the 4,096-slice ring in flight: it does not, on the legal screen or the legal walk. Counters: 30-43 texture binds in a whole 30-70 s run (8 max per submission), 0 rebinds of a named slot, 0 slices overwritten in flight, 124 slices max per submission (ring 4,096). Steps 5 and 8 stay optimisations plus headroom for the world, not bug fixes. `target/loop/s1-legal`, `s1-walk`. Caveat: a draw is stamped with the value of the *next* submission, so a list executed in a later one is under-counted (never over-counted).
  step 1 counters (`VICTORY_SLICE_STAMP=1` already detects the second).
* **[measured, step 1]** `frame=1985 draws=9658` is cumulative: a submission carries 83-124 slices at most (4.8 barriers and 2.2 pass opens on average, 0.4-0.7 MiB/s of host image copy).
* **[measured, step 2]** `gpu-allocator` (0.27) cannot carry `VkMemoryPriorityAllocateInfoEXT`: `AllocationCreateDesc` has no priority field and `rg priority` in its `vulkan/mod.rs` finds nothing, so sub-allocations keep the driver default (0.5). Priority is set on the direct allocations instead (`heap.rs` 0.5, `image.rs` targets 1.0 / textures 0.5, parameter block and descriptor buffers 1.0). Original question: read the
  pinned version's `AllocationCreateDesc` (3.10).
* **[measured, step 3]** NVIDIA's `VkDeviceFaultAddressInfoEXT` contents: it names the faulting address (`0xdead0000 +/- 0x1000 WRITE_INVALID`) and the instruction pointer; the description is empty.
* A `refresh_mapped` share of CPU: `scripts/perf-boot` with the glyph screen.
* Sampled linear `R8_UNORM` image support on a host-imported memory type:
  `vkGetPhysicalDeviceImageFormatProperties2` (3.4).
* Pool memory for a 1 M-entry `COMBINED_IMAGE_SAMPLER` set: allocate once in a
  test (step 5).
* Whether any measured title uses stage-13 mesh pipelines, non-draw
  `ExecuteIndirect` arguments, reserved resources, a second queue, ROVs: a
  `victory census` pass over the pipeline book and signature/queue creation
  logs; none of these is written down in the repo today.
* `VK_EXT_present_timing` command wrappers in the pinned ash.
* Whether synchronization validation is in the dev shell's validation layer.
