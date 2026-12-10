# Descriptor-heap shaders (`VICTORY_DESC_HEAP=1`, off by default)

Goal: translated shaders that beat the console's. The pointer guard is 45-75 % of
translated instructions, and a large part of it guards *descriptor reads*: every
image/buffer view is a guarded 16/32-byte read of the title's T#/V# words
(`resolve_table_address` + `guarded_load_4/8`) before use. `VK_EXT_descriptor_heap`
(gate G4 PASS on the RTX 4090) lets the host write real Vulkan descriptors at the
title's own heap index, so the shader needs only the index.

## Numbers (sassq, `crates/victory-shaders/examples/sassq.rs`, wave 32, static)

Slice implemented: `image_sample*` (plain, non-compare, non-MS) and
`s_buffer_load_dword*` whose descriptor is loaded from a root **table** at a
constant offset; the `s_load` of the descriptor is dropped when nothing else reads it.
"expanded" = SPIR-V instructions with helper bodies counted at every call.

| shader | expanded base -> heap | guarded accesses | descriptor resolves |
|---|---|---|---|
| TAA2_Resolve | 17673 -> 9295 (-47 %) | 63 -> 19 | 23 -> 0 |
| PS_Textured_Eight | 57435 -> 29842 (-48 %) | 263 -> 73 | 44 -> 9 |
| UpdateParticles | 208841 -> 79039 (-62 %) | 847 -> 143 | 394 -> 38 |
| scattering_b | 50464 -> 15084 (-70 %) | 233 -> 27 | 75 -> 1 |
| LightMixOutput | 46621 -> 29320 (-37 %) | 198 -> 115 | 83 -> 36 |
| MS_VS_Transform | 9262 -> 4865 (-47 %) | 42 -> 17 | 14 -> 3 |
| composite_PS | 198 -> 52 (-74 %) | 1 -> 0 | 0 |

Raw `spv` count moves little (+-5 %): the win is the helper bodies NVIDIA inlines.
Not measured: real SASS (needs the driver; GPU runner).

## Census: what can be expressed (`examples/descheap_census.rs`)

Per descriptor operand, source kind (Resources::descriptors):
TAA2: 35 image + 19 s_buffer descriptors, all `loaded:table:const`; samplers all
immediate constants. PS_Textured_Eight: 43 image + 9 buf + 151 s_buffer `table:const`,
23 images `heap:dyn` (SM 6.6 `ResourceDescriptorHeap[i]`), 25 samplers from a table.
Whole-archive census was queued behind other exclusive jobs and not completed; run descheap_census under HEAVY_EXCLUSIVE.
Inexpressible by an index: descriptors built in VGPRs/`Built` (V# around a raw
address), `Fetched`/`Lanes`/`LanePhi` (per-lane), phi/select of different descriptors,
code-constant tables, `register` addresses. Those keep the guarded path (a shader may
mix both).

## Index mapping

- Title heap index `i` = our heap index `i`, at `i*32` bytes (G4: one stride, 32, for
  every kind; no remap table). Resource heap max 1,045,552 slots; title high-water 341,410.
- Root table argument `slot` (D3D12 gpu handle -> host address `a` in the title heap):
  the host publishes `block[TABLE_INDEX_BASE(32) + slot] = (a - heap_start)/step`
  (`victory_shader::emit::TABLE_INDEX_BASE`). Do **not** subtract device addresses in the
  shader: imports/phys chunks are not linear. Limit: root slots 0..=20.
- T# at byte offset `off` in the table: index = `table + off/32`. V#/CBV same (32-byte slots,
  `off%32==0` else not converted). Sampler tables: 16-byte S# on the console, index
  `table + off/16`, stored at `index*32` in our sampler heap (separate `block[32+slot]`).
- Immediate samplers: sampler heap index `IMMEDIATE_SAMPLER_BASE(2048)+n`, `n` = position in
  `Translation::samplers`; emitted as `OpSpecConstant` (`SpecId n`) so a pipeline may relocate.
- SM 6.6 dynamic (`heap:dyn`): index = `dyn >> 5` clamped to the heap; not done (23 of 66 images in
  PS_Textured_Eight). Root descriptors (64-bit buffer address) keep the pointer path or get a
  reserved heap slot written per bind (buffer write ~10 ns). Root constants unaffected.

## How T#/S#/V# fields are honoured

The host builds the descriptor from the T# when the title writes it (heap_roots/descriptor::record):
format -> view format; width/height/depth/levels -> image + subresourceRange (base/last level =
mip clamp); dst_sel swizzle -> `VkComponentMapping`; type -> view type (1D/2D/3D/cube/array; cube is
the 2D-array alias with face as layer, as today); S# -> `VkSamplerCreateInfo` (filter, wrap,
aniso, border, lod clamp, bias). Today the sampler is the *view's* baked sampler and the S# is ignored
(`emit_sample_call`); the heap path samples with the instruction's own S#, which is more faithful.
Null/unbound T# -> stand-in descriptor of the instruction's dimension (host), so no tag/slot/dim
select remains in the shader.

Not expressible statically: **float vs uint** sampled type for `image_load`/`image_store`
(today a run-time branch on bit 31 of `s[rsrc+6]`). A UINT image cannot be read through a float
`OpTypeImage`. Options: (a) static kind from the consumer (not reliable), (b) second descriptor
bank at `index + 2^19` holding an integer-reinterpreted view (only where format classes are
compatible), (c) keep today's path for load/store. Sampling is always float, so samples are done.

## Host write cost

G4: image descriptor write 300-450 ns, buffer 10 ns, sampler similar. The measured title load makes
~28k texture stamps/s (rd-on1, 859,699 in 30 s): 28k x 0.45 us = ~13 ms/s, ~1.3 % of one core, and
the image creation (5-7 ms per placed texture today) dominates by 4 orders. The heap is memory the
title already treats as non-volatile-while-in-flight, so mirroring index for index keeps its own
synchronization.

## What exists / what is missing for a GPU run

Done (CPU, tested): emitter slice (`emitter/heap_image.rs`), SPIR-V validated by `spirv-val`
(`tests_heap_image.rs`: 3 tests), `module_uses_descriptor_heap(spirv)`, builder: untyped variables
join the entry interface, cache keys (`VICTORY_DESC_HEAP` in the three shader-cache key lists).
Existing (P1): mirror heap bind per pass (`desc_heap`), `Mirror::write_storage_buffer`.
Missing, in order: (1) pipelines of heap modules created with
`PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT` plus `VkShaderDescriptorSetAndBindingMappingInfoEXT`
mapping the remaining legacy bindings (parameter block, Set 1/2 arrays still declared by mixed
modules, push constants -> `vkCmdPushDataEXT`); (2) host writes of image/sampler descriptors at the
title index (only storage buffers today), immediate-sampler entries; (3) publishing
`block[32+slot]` in `list/roots.rs`; (4) drop Set 1 declarations of converted accesses (the
OpTypeImage still comes from them). Stores/atomics are untouched by this slice, so the devmem
bitmap mark (`devmem_mark`) is unaffected.

## Follow-up slice (host side, CPU only)

Done: `HEAP_USER_SLOTS` (1,045,552) / `SAMPLER_USER_SLOTS` (4,080) in `victory-shader::emit`; the emitter plan
refuses statically any table offset at or past them. `list/heap_index.rs` publishes `block[32 + root slot]` (table
index in descriptors, `NO_INDEX` = u64::MAX) from `roots::device_words` when `VICTORY_DESC_HEAP=1`; a table outside the heap or whose
reach (`note_span`, set when a heap pipeline is made) passes the cap yields `Verdict::Legacy` and bumps `heap_index::LEGACY`.
The run-time fallback is a pipeline *variant* choice (bind the guarded build), not a branch in the shader.
Unit tests: 3 (index, cap edge, unused-table case).

Not done, and coupled (a heap pipeline has no layout, so everything it touches must be mapped):
1. Pipeline creation: `PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT` + `ShaderDescriptorSetAndBindingMappingInfoEXT`
   (ash has `DescriptorSetAndBindingMappingEXT`, source `PUSH_ADDRESS` with `push_address_offset`, `HEAP_DATA`, `CONSTANT_OFFSET`).
   Set 0 block -> push address of the slice (`vkCmdPushDataEXT`, replaces the dynamic offset); Set 1 / Set 2 arrays -> constant heap offsets
   into a reserved region of the heap; a module whose images are not all converted keeps Set 1/2 through those mappings.
2. Image/sampler writes: `Mirror::write_image/write_sampler` exist; the missing part is calling them from `bind_sampled_texture` /
   `bind_placed_texture` / `stamp_slot` at the title's heap index. `Record::note` already makes writes change-only.
3. Step 4 (dropping Set 1 variables) needs `OpTypeImage` types declared independently of the Set 1 variables; only worthwhile once 1 exists.

Expected writes (crawl-1, 98.5 s, 11,335 frames): 82,369 sampled binds + 2,380 ring binds + 702 storage binds, i.e. about 0.85k image
descriptor writes/s = 7.3 per frame; at 300-450 ns that is 37 ms in the whole run (0.04%). Highest heap index written 341,414 (cap 1,045,552).
Heap publishes stamp 87-779 descriptors each (`looked` 1.3-1.8k), so a change-only write is needed to avoid rewriting ~27k per publish.

## Review follow-ups (sampler state, device gate, Legacy)

- **S# is ignored in heap form, so heap form is not default-eligible.** It uses one
  shared sampler (sampler heap slot 0): no console filtering, wrap/border or
  shadow compare. The `sampler` branch (`VICTORY_SAMPLER_STATE=1`) turns each
  literal S# into an index through specialization constants. Hook: `heap_sampled`
  must use that index as the sampler *heap* index (host fills sampler heap slot n
  from the S# words of dense index n) and `SAMPLER_STATE_IN_HEAP_FORM` flips to
  true. Until then `VICTORY_DESC_HEAP=1` + `VICTORY_SAMPLER_STATE=1` gives the
  **legacy form** (the S# wins; tested, `form_allowed`). The sampler branch is now in main (`sampler_pick.rs`, `VICTORY_SAMPLER_STATE` is
  keyed). Still to do before flipping the const: the host fills sampler heap slot
  n from the dense S# list, `heap_sampled` uses `pick` (literal S#) as the heap
  index, and compare (`dref`) samples keep the legacy form (the depth guard).
  Not done here: it needs the sampler-heap fill, a host change on their module.
- **Legacy fallback is not built; the gate is.** A heap-form module is never
  built on a device without `VK_EXT_descriptor_heap` (Pascal or
  `VICTORY_CAPS_MASK=descriptor_heap`): `compute.rs` refuses it with a message
  (`device_can_run_heap_form`, tested). Translation is device-independent and
  cached under the env value, so a Pascal run must simply not set
  `VICTORY_DESC_HEAP=1`; heap form stays opt-in, never a default for all GPUs.
  An out-of-range table index is clamped to the last user slot (a stand-in
  descriptor), never a fault; `Verdict::Legacy`/`note_span` only count today.

## Sampler state in heap form (`VICTORY_SAMPLER_STATE=1` + `VICTORY_DESC_HEAP=1`)

- A literal S# (`Source::Constant`, 4 words) of a plain `image_sample*` becomes a spec
  constant named like the legacy one (`victory.sampler.<2048+n>.0.<canonical words>`).
  At module creation `Spec::of` sees `DescriptorHeapEXT` and sets it to the **sampler
  heap slot** from `desc_heap::sampler_slots::slot_of` instead of the Set 1 array index:
  stateless first choice `1 + dense_index % 4079`, linear probe on a collision (only
  then does a value depend on order; 13 literals in the title), the sampler written
  into the mirror's sampler heap from `sampler_state::create_info` (same words, same
  `Caps`, so the same filter/wrap/border/aniso as the legacy path). Slot 0 = the
  stand-in (no mirror, heap full).
- **Whole module or nothing under sampler state.** A heap pipeline maps set 1
  binding 0 only; the legacy S# array (set 1 binding 1, 65,536 hashed samplers) has no
  heap mapping (the sampler heap has 4,080 slots). So with the switch on, a module with
  any sample/gather that is not a converted plain literal-S# sample (computed S#,
  table S#, `_c` compare, gather4) is left entirely legacy. Compare samples need the
  depth-image guard (`dref_guard` reads the T# stamp), which a heap descriptor does not
  carry; a compare sampler heap slot exists in `sampler_slots` terms but the guard is
  what must be replaced first (a view-aspect test per image descriptor), not done.
- Graphics stages: translation is **compute only** by default (`enabled_for`); pixel,
  vertex and mesh stages convert only with `VICTORY_DESC_HEAP_GFX=1`, which is static
  analysis (sassq) until the graphics host exists, because a heap-form module in a
  layout-ful pipeline is invalid. What the graphics host needs: each stage's pNext
  gets the same `ShaderDescriptorSetAndBindingMappingInfoEXT` (block `PUSH_ADDRESS`,
  sets 1/2 constant offsets); pipeline and every GPL part `flags2 DESCRIPTOR_HEAP`,
  layout null; the push of the block address at every graphics bind; and, the hard
  part, **one decision per pipeline**: all stages of a heap pipeline must have no
  unmapped binding, but stages are translated one at a time, so a VS in heap form
  paired with a PS that stayed legacy (set 1 binding 1) cannot be linked. Needs either a
  legacy twin translation of the heap stage (scoped override, own cache key) or the
  decision made from the whole pipeline before translating.
