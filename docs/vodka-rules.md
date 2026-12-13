# vodka per-program rules and code patches: what we do instead

vodka ([skuza-oss/vodka](https://github.com/skuza-oss/vodka), GPL-3.0, a fork of larp, cloned
2026-12-12) fixes programs by hash: `crates/larp-shader/src/emit/by_hash/*.rs` (rules), `code.rs`
(`CODE`, GFX10 words replaced, keyed by code length + FNV-1a) and lowering tables. This file has one
row per rule and per patch with our answer. Hash map: `docs/vodka-map.md`.

**Policy (user, 2026-12-12):** the translator has to be right on its own, with no hand-written
shaders and no per-program rewrites for speed. A vodka rule turns into **general emitter behaviour**
wherever the console semantics can be worked out. A per-program `code_patch` entry is allowed only
when the title's own GFX10 code depends on something about the console that we cannot work out in
general (a correctness fix). Each such entry says below why it could not be general.

Status codes:

- **a**: already handled by us in general.
- **b**: a console-semantics fix we lacked, now ported or pending.
- **c**: specific to vodka's design (DXIL, its split-wave lowering, its D3D12 driver), so nothing
  for us to do.

Evidence tool: `archdiff/tests_vodka.rs`, which runs on the CPU with no device.

- `ARCHDIFF_VODKA=1|<name or hash substring>` runs every program `docs/vodka-map.md` lists through
  a 32-lane host translation plus `spirv-val`. For each program it prints:
  - the cross-half hazards by kind;
  - whether the exact lane plan (`lane_exact.rs`) applies;
  - whether each wave-wide `execz`/`vccz` skip is kept or walked skip-free.
- `ARCHDIFF_VODKA_HZ=1` adds each hazard's instruction.
- `ARCHDIFF_VODKA_AT=<from>:<to>` disassembles a byte range.
- `ARCHDIFF_VODKA_SKIPS=1` runs the skip census over the whole archive.

Results at `b04b761e` + this branch: all 175 mapped programs translate and validate at host wave 32.

## Rules (`by_hash/*.rs`)

| vodka rule | what theirs does | ours | status | evidence |
|---|---|---|---|---|
| `stripped_gone` (66 programs, e.g. `CS_Tree_BatchCull`) | keeps the title's `s_cbranch_execz` skips that their lowering would strip | Structurisation is per lane: a mask skip becomes a per-lane branch, and a lane outside EXEC still takes it (`structure/mod.rs` `mask_skip`). Skips are walked skip-free only under the exact plan, and only where that is the console's own semantics. | a | `vodka_census`: `CS_Tree_BatchCull` e72257eabafce4b8 and `_ImposterOnly` 2bca053e5ead6444 keep all their skips ("kept"). `vodka_skip_census` over the archive: 425 wave64 64-thread programs with a collective, 141 on the exact plan, 0 with a loop or a scalar store inside a skip-free region. |
| `idle_lds_reads` (46) | bounds LDS reads of lanes outside EXEC | General: the LDS index is bounded inside the declared array (`c12c7c07`), and with `VICTORY_LDS_EXACT` (default) a read past the allocation returns 0 | a | `c12c7c07`, `lds_size.rs` |
| `swizzle_exec` (table) | `ds_swizzle`/`ds_bpermute` read 0 from a source lane outside EXEC | General, `VICTORY_SWIZZLE_EXEC` (on by default) | a | `9123f6c0`, `archdiff/tests_swizzle.rs` |
| `unread` edges (table: `CS_RaytracingResolve` x7, `CS_PrescalarizeLightLoop`) | their structuriser refused join edges whose values nothing reads | Ours translates them unchanged | c | `vodka_census` rows: tr ok |
| `chosen_samplers` (47) | treats a sampler the branch picks from literal S#s as the S# itself | General: `VICTORY_SAMPLER_STATE=1` (host Set 1 sampler array + `sampler_pick.rs`). A hash list would not work because the host side has to change too. | b (ported, off) | `8dc0a389`; all 40 of their programs validate. **Default not proven without a GPU: needs a live A/B.** |
| `bounded_scalar_reads` (Gaussian decoration blur) | an `s_buffer_load` past a 16-byte raw view reads 0, as the console's range check does | General: `VICTORY_VIEW_BOUNDED_LOADS=1` reads 0 past a table view's stamped length, for every program. It is on branch `pagedir2` (`488d1eb8`, `fa95a564`, with an archdiff test of the blur's weight loads) and **not merged to main**. | b (ported on a branch, off) | `pagedir2` |
| `counted_views` (`CS_MinTimestepReduce` f85a2c1918c69d74) | dword 2 of a buffer view loaded from table `+0` is its record count, so `s_cmp_eq_u32 s2, 0` exits on an empty view | **General now**: `VICTORY_COUNTED_VIEWS` (on unless `0`, keyed). Any 4-dword scalar load from the start of a table slot carrying our view tag gets console `num_records` in dword 2: `+12 size / +24 stride` for a stride in 1..=2048, else the size. A null view stamps size 0. Before, dword 2 was the record's generation, never 0, so empty-view exits never fired and buffer `GetDimensions` returned a generation. | b (ported, default on) | `emitter/counted_views.rs`. `tests_counted_views.rs` runs on the interpreter: empty view takes the exit (old reading does not), structured view counts elements, raw/texel views count bytes or texels, untagged slot unchanged. 175 of 175 mapped programs still translate and validate. Not covered: this program also reads image width/height bits straight from a T# (`s9`/`s10`/`s11` at 0x7c-0xa8); our image record has no such fields (see "Open"). |
| `own_barriers` (`CS_CollectTriangles_Meshlets`, `BuildProjDecalTrail*`) | their per-program barrier placement for 1024-thread groups | Ours translates both. The append idiom (`s_ff1` + `mbcnt` + `ds_add_rtn` on dword 1) is correct per host half: each kept triangle still gets its own slot, in a different order among waves, which vodka's own comment allows. The other LDS traffic is atomics or behind the title's barriers. | a | `vodka_census` rows: tr ok (CollectTriangles 32 KiB LDS; BuildProjDecalTrail on the state machine) |
| `exchanged_adds` (`CS_BeginUpdate` b3bb432f8a0102ab) | rewrites an LDS `atomicrmw add` of a negated operand because NVIDIA's **D3D12** driver refused the pipeline (0x8007000E) | Ours emits a SPIR-V atomic (`lds_rmw.rs`, with a CAS fallback). That driver refusal is a DXIL/D3D12 matter, and no Vulkan run has logged it. | c | `vodka_census`: tr ok; no run log names b3bb |
| `half_wave_lds` (`CS_IrradianceCache_IntegrateIrradianceSH` 4aca98a22d97d995) | proves one LDS reduction needs no barrier because every lane of each round is below 32 | Ours emits the title's code per lane. Every reading and writing lane of each round (K = 32..2, then lane 0) is in host subgroup 0, so the order the console has is the order we have. The rule exists for vodka's "halves meet" lowering. | c | disassembly 0x1114-0x2760 (`ARCHDIFF_VODKA_AT`) |
| `batched_lane_reads` (same program) | 27 x `v_readlane_b32 s, v, 0` done in 2 barriers instead of 54 | A speed rule for their exchange form, so it is not ported (policy: no per-program speed rules). The general path is the exact lane plan (`lane_exact.rs`), which exchanges cross-half reads wherever its graph conditions hold. Under `VICTORY_LANE_EXACT=all` this program is "exact" (skip-free, no loop, no scalar store). | c (general alternative: `VICTORY_LANE_EXACT=all`) | `ARCHDIFF_VODKA_HZ=1`: 31 readlane (27 of lane 0 at 0x2878-0x2a3c, 4 after cross-row min reductions), 3 readfirstlane (addresses from the loop counter v45) |
| `alike` (IntegrateIrradianceSH, `CS_IrradianceCache_Shade`, `_ShadeSecondary`) | asserts that some `v_readfirstlane_b32` values are the same in every lane | The general form is our uniformity analysis (`split_hazard`'s `uniform`). It already clears the scalar-made ones. The 3 left read addresses built from a loop counter through a phi ("input or phi"), which the analysis cannot follow yet. | b (general extension pending) | census hazard lists. A loop-counter-through-phi uniformity rule would clear them for every program. |
| `ordered_views` (10 builds of `PS_PedTexturedCutOutTint_Zero`) | declares the three glc UAVs of the POPS section rasterizer-ordered | General rule: in a pixel program with `LOAD_COLLISION_WAVEID` (RSRC2 bit 25, these 10 alone), the glc image accesses between the ordered-section entry and `MSG_ORDERED_PS_DONE` go in a fragment-interlock critical section (`VK_EXT_fragment_shader_interlock`, available back to Pascal on NVIDIA). Not built: nothing in the codebase uses interlock yet. | b (pending) | `code_patch/pops.rs` notes the section is unordered today |
| `whole` (151 programs: `WaveWide`, `LanePairs`, `ConsoleBranches`, `WaveWideMade`, `LocalWaves`) | their per-program choice of a wave64-on-wave32 form | The general equivalent is the exact plan, chosen by program shape (`lane_exact::exact_wanted`). The default gives it to programs the old plan refuses or that have no loop. `VICTORY_LANE_EXACT=all` gives it to every 64-thread program with a collective. | a/b (general, wider coverage behind a switch) | `VICTORY_LANE_EXACT=all ARCHDIFF_VODKA=whole`: 34 of 34 rows; every 64-thread one is "exact" with 0 loops/scalar stores in skip-free regions (e.g. `CS_IrradianceCache_Shade`, `CS_Gather`, `TV_Tiled_LocalLights`, `CS_GenerateShaderBinOffsets` fc788bafe4e1a25e with only 2 lane-count hazards left). The tiled shadows (128/256 threads) keep their skips. `CS_ProjDecalResolve_Scalarized` 05f9df04655dd2d4 is refused under `=all` (a per-lane descriptor) but translates by default. **Live A/B wanted.** |

### Tiled-lighting chain and general rules (vodka HEAD 1891845, 2026-12-13; full notes in the session's `vodka-lighting.md`)

| vodka rule | what theirs does | ours | status | evidence |
|---|---|---|---|---|
| `replace:compute` `CS_GenerateMaterialMasks` f0c91b4d (ours 8a807bf7) | speed rewrite; writes the class twin `matClass/65535` (`+30/+60/+90` for wet/water/env when `cb5696+0x3c & 2`), sky store 1.0 when `depth == 0` or the tile flag image (read only if `cb+0x9d8 != 0`) is set | the title's own code, translated; same outputs | a | `mm-bits.md`: archdiff native == translated, alphas 0..0.99 |
| `replace:vertex` x4 `VS_TiledLighting` | zero-GS rectangle expansion; culled tile = `position.xy` NaN, `z = d * 0x37800080` | the title's VS translated, rect expansion in `rect_gs.rs`; same z and NaN cull | a | `class29.md` / `depth_class_tests.rs` |
| depth + stencil twin (`resource.rs` `Twin`, `host.rs` `record_plane_pass`, `PLANE_STEPS`) | the D16/S8 class resource the compute pass writes as UAV gets an R16 (depth) and an R8 (stencil) colour twin, copied at the UAV barrier; the depth plane is redrawn from the twin as `float(step) * asfloat(0x37800080)`; TL draws with depth EQUAL against it | `target/depth_twin.rs` + `victory-vulkan/depth_copy.rs` `Steps16`, same constant, same sync points | a | `twin-depth.md`: separate images, equal arithmetic |
| `formatviews.rs`, `resource::alias_of` (R32_UINT written, R9G9B9E5 read through a placed view) | the placed view is a view of the written texture (also multi-level, array and volume ones) | `hazard::written_alias` / `placed_owner` (needs the writer's Storage bind to have happened) | a | `lit-empty.md` (3 TL E5 inputs alias their writers); watch `hazard.placed_view_aliased` |
| `indirect.rs` `OVER`/`BOUNDED` ("indirect lighting dispatch limit to cover native 4K") | splits dispatches above D3D12's 65535 groups per dimension | not needed: our clamp keeps 2^31-1 x 65535 x 65535, 4M total (`indirect_clamp/tests.rs`) | c | |
| `lower.rs` `Lower::med3` | `v_med3_f32` with a NaN operand returns `v_min3_f32` (ISA pseudo-code) | **now ported** as `VICTORY_NAN_MINMAX` (default on, `=0` old; keyed; `emitter/trans.rs`; `victory-isa-ref` `VMed3F32`) | b (ported, default on; needs a re-warm) | `differential_vector_high_risk_opcodes` passes, fails with `=0`; `tests_float::float_median_of_three` |
| `shader.rs` `USER_ZERO` (LarpCity #2811, NVIDIA) | every user-data row read of a graphics stage adds a host zero so the driver cannot return a stale constant-bank value (black/flashing objects, mesh pipelines) | root constants come from the per-draw parameter slice (storage buffer, `root_constants.rs`), another mechanism; not ported | c (A/B idea: make the slice index non-constant if mesh pipelines still draw black) | |
| launcher: `Ray Tracing: Off` removed ("RT Off causes broken indoor lighting and blown-out bloom") | the title relies on RTGI/RT reflections | our runs b13..b28d used `VICTORY_RAYTRACING=off` (title-code patch + RT shaders skipped); default is `on`, but the BVH builder is off, so RT consumers miss | open | A/B RT on vs off and count the non-zero texels of the three E5 TL inputs |
| no `SignedZeroInfNanPreserve` in our SPIR-V (their `strict_fp_insts`, `v_mul_legacy` guards) | keep NaN/Inf/0*Inf as the console | not emitted; candidate keyed switch, not ported | open | `rg SignedZeroInfNanPreserve crates` = 0 |

## Code patches (`CODE`, 28 entries)

Ported entries live in `crates/victory-shader/src/code_patch.rs` and its submodules
(`VICTORY_CODE_PATCH`: `0` off, `all` adds the opt-in ones). `crates/victory-shaders/tests/code_patch.rs`
checks every `was` word against the archive and validates the patched translation.

| vodka entry | program | ours | status | why it is not a general rule |
|---|---|---|---|---|
| `0x89a2_528d_b866_59d0` | `meshlet_tessellation:CS_CalcChunkOffsets` 9881dad7309f821a: stores the mesh record `(x, 0, 0)` | ported (`630ae2b3`), default | b | A console mesh dispatch has one dimension, so `(x, 0, 0)` means x groups there; on the host it means 0. **A general rule exists:** treat every indirect mesh record as `(x, 1, 1)` in the indirect pass (`victory-vulkan/src/indirect_clamp`, a precompiled GLSL shader whose 64-byte push block is full). Not done here (needs the shader rebuilt plus a mesh-vs-dispatch flag; every other writer the patch's comment names already stores `(x, 1, 1)`). Until then the patch stays and is a correctness fix. **Follow-up:** move it into the clamp pass and drop the patch. |
| `0xbb0a_7864_d480_5479`, `0xd18d_1f34_9527_02ae` | `CS_DefragHeap_ComputeRelocations` (two builds): a scan that needs one 64-lane wave | ported (`e91e6bf1`), 32-lane hosts only | b | The scan walks blocks with wave 0's 64 lanes as one unit, through LDS, inside a loop. The exact plan cannot exchange inside a loop, and without the rule the program is refused at wave 32 (`v_readlane_b32 of lane 63`, test `the_defrag_scan_is_refused_at_wave_32_without_its_rule`). A general form would be a loop-capable cross-half exchange (the rendezvous form, `VICTORY_LANE_XCHG=rendezvous`), which is not proven safe. |
| `0xdd96_..`, `0x8ea4_..` (x2), `0x19f9_..` (x2), `0x3167_..` (x2) | water `CS_TransmissionVolumetrics*`: thread 0 alone writes the tile's LDS min/max identities, even when it is a dry pixel outside EXEC | ported (`a532a575`), default | b | This is the title's own latent bug. When thread 0 is dry, nobody writes the identities: the console reads stale LDS left by an earlier group, and we read zero, which is the wrong identity for the min. The visible result is black 16x16 blocks along the waterline. No general rule can reproduce stale LDS contents. The patch makes every lane store the same constants (valid console code, same result where thread 0 is water). |
| `0x377a_8d97_4fb8_631f` (x2) | `TV_GenerateTiles` 1104342644cb7aa0: the tile-list allocation's elected lane | ported, **opt-in**, not recommended | c | Fixes vodka's split-wave lowering. Ours runs the election and the `v_readfirstlane` over the whole console wave in general (the program is exact under `=all`). Kept only as `VICTORY_CODE_PATCH=all`; a candidate for removal. |
| `0x8ea4_..` (third entry) | `TV_Tiled_LocalLights` 75e5d4a9ba704312: a light-bit loop that carries its bits through `v_readfirstlane` | ported, **opt-in**, not recommended | c | Same as above: a fault of vodka's lowering that ours does not have. |
| `0xc0b5_..` .. `0x3865_..` (10) | `PS_PedTexturedCutOutTint_Zero` x10: the POPS wait (collision wave id in s18, `src_pops_exiting_wave_id`) | ported (`85d211bc`), default | b | The host has neither hardware value. Without the patch the wait loop runs to the loop bound. A general rule would be: "`LOAD_COLLISION_WAVEID` → s18 = the no-overlap id, operand 239 = 1", which is exactly what the patch's words encode. These 10 builds are the only programs with that RSRC2 bit, so a general emitter rule and the patch cover the same set. The proper general fix is fragment interlock (`ordered_views` above), which would replace this patch. |
| `0x38bf_6bf8_a176_2414` | `VS_WaterResolveTiled_Variant` 3310e46021bf3bd7: `v_cmp_lt_u32 vcc, 2, v3` at 0x1cc then `v_cndmask_b32 v0, v0, v7, vcc` at 0x1d8 | not ported | c | Their translation rebuilt vcc at 0x1cc from earlier mask tests (a chain of i1 selects), and the host ran it as false. Ours keeps the compare's own per-lane bit (a `Lane` atom in the structured form, read by `v_cndmask`). The title's code needs no change. |
| `0xa936_ffd2_ae90_59be` | `PS_VoxelizeVisiblity` (3 builds): `v56` lanes used as a park for scalars | not ported | c | It was their refusal ("an opaque lane mask" at a join). Ours translates all three (`vodka_census`). |
| `0x40c3_10aa_bce1_82f4` (x2), `0x342a_9848_c7dc_1377` (x2) | `CS_TraceShadowRays_ScreenSpaceOnlyFullRes` eb9a057a81d18c42 / `_Checkerboard` e6ac855a4cddb16d: shift a stored value for their shadow atlas layout | not ported | c | These encode their own atlas layout, matching their hand-written HLSL replacements of the atlas readers. We keep the console's layout. |

## Open, found on the way

- **T# fields read as numbers.** `CS_MinTimestepReduce` computes its image size from the T# words
  (`(s9 >> 30 | s10 << 2) & 0x3fff` + 1, `bfe(s10, 14, 16)` + 1, base level `bfe(s11, 12, 4)`).
  Our image record holds no such fields. The general fix is the same idea as `counted_views` for
  `s_load_dwordx8` at a slot start: synthesise the T# width/height/levels words from the image's
  shape. That needs the shape in the slot (the stamp has it at `+24`'s dimension tag only).
- **Mesh records as one dimension**: see `CS_CalcChunkOffsets` above.

## G-buffer and surface programs (`PS_DeferredTextured*`, `PS_TexturedDeferred*`, `PS_TexturedLit*`, ped PS, `MS_VS_PedTransformPreSkinD`, hair)

Source: vodka `shaders/replace/{43e24028d4a1faef,43fc2af1f70920f1,2d0cace65bc05bb2}.pixel.hlsl` (headers + bodies, read as a
spec of the console program), `ped_mesh_common.hlsli`, `prop_foliage_gbuffer.hlsli`, `larp-shader/src/emit/interphigh.rs`.
Census: `ARCHDIFF_STAGE=ps ARCHDIFF_SURF=<name,...> scripts/shell cargo nextest run -p victory-spirv-emit surfaces_census --no-capture`
(`archdiff/tests_surfaces.rs`: translation + spirv-val at host wave 32, instruction classes per program; `ARCHDIFF_SURF_DIS=1` lists the
code, `ARCHDIFF_SURF_SPV=<dir>` writes the SPIR-V).

| claim (vodka) | ours | status |
|---|---|---|
| `v_interp_p2_f16` result is a half: low half of the dword (high with `op_sel[3]`), clamp and output modifier honoured (`interphigh.rs`) | **was wrong**: the f32 bit pattern was stored, so `v_fma_mix_f32 sel_lo` / `v_cvt_f32_f16` read mantissa noise (PS_DeferredTextured's TBN normal ~0 before the `v_rsq`, ped cut-out and `PS_DeferredPedTexturedNC_Packed` the same). Fixed: `VICTORY_INTERP_F16` (default on, `=0` old, keyed), `tests_interp_f16.rs` (4 tests; all fail with `=0`) | b (fixed, re-warm) |
| discard = clear the lane's EXEC bit, helper lanes keep deriving ("sample LOD before the discard so derivatives stay valid across quads"; vodka drops two 13-op WQM quad-ballot kill emulations for native `discard`) | the kill sits at the `exp ... vm` of the lanes EXEC lost (`guard.rs` `Shape::Kill`); image samples and cross-lane ops run for every lane of the guard (`Shape::Select`), so a dead lane still feeds its quad | a |
| `ddx_coarse` / `ddy_coarse` replace `QuadReadLaneAt` (DPP `quad_perm`, `ds_swizzle` quad mode) | same operation by quad swaps (`dpp.rs`, swizzle tests `archdiff/tests_swizzle.rs`); a coarse derivative is `quad[1] - quad[0]` for all four lanes | a |
| `CalculateLevelOfDetail` = `image_get_lod` (`lodLeZero` picks dither vs alpha-ref cut-out in `PS_DeferredTexturedAlphaClipNC`) | `OpImageQueryLod` x (`image_lod.rs`) | a |
| `v_cvt_u32_f32` of a float constant buffer value (matId) saturates, NaN -> 0 | `OpConvertFToU` (out of range undefined in SPIR-V; NVIDIA/RADV saturate in hardware, the CPU fuzzer reads the ISA model) | a (hardware-dependent) |
| 9 x `v_cvt_pkrtz_f16_f32` export `compr` to RGBA8 / R16G16 targets | RTZ f16 pair (`half.rs`), then unpacked into the float output | a |
| 67 x `v_mul_legacy_f32` (0 * Inf = 0) | `finite.rs` lift / legacy product | a |
| 32-bit offset carry `(sum < base) ? off : sum` and 2^31-64 clamp of the raw views | `register_address.rs` carry fix + `VICTORY_VIEW_BOUNDED_LOADS` family | a |
| `chosen_samplers` for `PS_TexturedDeferred`, `_MirrorReflection*`, `_TexturedLit_8/ReflectionMap`, `PS_PuddleDetect` | `VICTORY_SAMPLER_STATE=1` is still **off by default** (needs a live A/B); every program of this family translates with it (census) | b (off) |
| `ordered_views` for the ten `PS_PedTexturedCutOutTint_Zero` (glc UAVs in a POPS section) | POPS wait patched (`code_patch/pops.rs`); no fragment interlock yet: overlapping ped fragments race on the three UAVs | b (pending) |
| `PS_HairStrandVBuffer`: early discard on the 2x2 mask word, `raw_off = min(max(off,sum),..)` | same dataflow in our translation of the title's code | a |
| `MS_VS_PedTransformPreSkinD`: exact `SetMeshOutputCounts(vert, prim)`, out-of-range triangle indices -> (0,0,0), pre-skinned vertex `0xffffffff` = killed | counts from `s_sendmsg GS_ALLOC_REQ` (`mesh_alloc.rs`); a killed vertex is a NaN position (console culls the primitive, hardware dependent on NVIDIA) | a / not checkable on the CPU |

## Semantics compared against vodka HEAD 1891845 (2026-12-13)

Source: vodka (D3D12 port of the same title, GPL-3.0), `crates/larp-shader/src/emit/`. Ported behaviour
carries their attribution in the file headers. Full notes: the session's `vodka-semantics.md`.

| topic | vodka | ours | status |
|---|---|---|---|
| `v_mad_f32`, `v_madak/madmk`, `v_mad_legacy` | two roundings (`lower.rs` mad arms; CHANGELOG "Release Polish": EQUAL-depth z-fighting) | was `Fma` (one rounding), contradicting `victory-isa-ref` `VMadF32`. **Now unfused** (`emitter/mad_unfused.rs`, `VICTORY_MAD_UNFUSED`, keyed, `=0` old). Census: 893 CS/4920 PS/169 VS programs hold `v_mad_f32`, 4149 PS `v_mad_legacy_f32`. | a (CPU-proved vs isa-ref) |
| MODE round bits 3:2 = 3 (f16/f64 toward zero), 390 pixel programs | `round16` dataflow over `s_setreg MODE`, f16 narrowing truncates | ignored. **Now tracked** (`emitter/round16.rs`, `VICTORY_MODE_ROUND`, keyed, `=0` old); `v_cvt_f16_f32`/`pk` paths truncate where the site's mode is 3. | a for the cvt paths, b for `fma_mix` lo/hi and interp results (not covered) |
| `v_interp_p2_f16` op_sel[3] / clamp / omod (`interphigh.rs`, default live) | omod then clamp before the one f16 rounding; op_sel[3] picks the written half, the other is kept | `interp.rs` stores a plain f32 and ignores these (4776 PS programs hold `v_interp_p2_f16`) | **not ported, open**: check on a GPU frame whether any program uses op_sel[3] or clamp |
| per-stage loop limit (128 PS / 256 VS+MS / 4096 CS; counted loops exempt) | a shortcut, not console behaviour | `VICTORY_LOOP_LIMIT` 65535 bound, total factor 4 | not ported (not console-correct); no per-hash rule for lightAtlas, `PS_Textured_Eight`, `CS_Primary_Shade`, `CS_IrradianceCache_ShadeVerify` exists in vodka: they rely on null views reading 0 (= our `VICTORY_UNTAGGED=zero`) and the limits above |
| `helper_reads_own`, reflection `TemporalResolve`/`SpatialFilter` quality patches, `LDS_BYTES` | their lowering faults and quality choices | | c (not applicable) |

Re-warm: yes. Both switches change the SPIR-V of every program with a `v_mad*` or a MODE write, and any
emitter edit changes the translator fingerprint anyway.

## Family: indirect_diffuse_lighting / indirect_light_probes (CPU, static; 2026-12-13)

Vodka has **no entry of any kind** for `CS_ScreenProbe_RayMiss` (edd83d08), `CS_ScreenProbes_Inject` (ffdf73bd),
`CS_ScreenProbes_ActivateProbes` (80bde45d), `CS_Primary_Shade`, `CS_Primary_ShadeVerify`,
`CS_IrradianceCache_ShadeVerify`: no replacement, no rule, no code patch (`rg` over `shaders/replace`, `by_hash*`, `code.rs`, `lower.rs`).
They run as plain translations there, so vodka is no spec for them. What vodka does say about the rest of the chain:

| program (ours) | vodka | claim | verdict |
|---|---|---|---|
| `CS_GenerateRayBinOffsets` c92ddcce890b0838 (`2809db6c31de483d`, `stripped_gone`) | 13 `s_cbranch_execz` skips kept (console takes them when no lane is left, in front of scalar code) | the console runs none of the scalar code behind a skip; a form that strips skips walks it with stale scalars | **fixed upstream of this note**: the real defect is the half-wave scan (ray-chain.md: `VICTORY_LANE_EXACT_LOOPS=1`, opt-in). Skips themselves: c92d is wave64, so a host half with no lane takes the skip alone: part of the same hazard. |
| `CS_ScreenProbes_GenerateRayBins` 6397c5b9f3ba17cf (`dd411d22d78b3625`, `stripped_gone` + `idle_lds_reads`) | 4 skips kept; LDS reads by lanes outside EXEC must not run | native wave32, 32 threads: no split. Read statically: the two `ds_read_b32` (0x1dc, 0x26c) sit under `exec = vcc (lane < 8)` / `exec = s8 (bin valid)`, the skips at 0x1cc / 0x230 are plain `s_and_saveexec` + `s_cbranch_execz` | already right (general `mask_skip`, LDS index bound + `VICTORY_LDS_EXACT` zero). No barrier is emitted between the lane<8 `ds_write` zeroing and the `ds_add_rtn_u32` (single wave): relies on in-order shared memory within a warp; not checkable on the CPU. |
| `CS_ScreenProbes_TraceRays_*` x8 (`replace:compute`) | their rewrite uses host ray queries, caps the walk with `T5+0x1c0` byte `0x78` (title sets 0xFFFF); `+0x140` store is written only where the hit shader id is not 0xffff | a no-hit ray writes nothing; hit id starts at 0xffff | already right (ray-chain.md `bvh::miss` returns the console's no-child answer); no per-program action. |
| `CS_ScreenProbes_FinalGather_0/1` (`replace:compute`) | probe-grid reservoir loops, L2 SH, RGB9E5 pack: a speed rewrite | no semantic difference named | already right (fg-chain.md: native E5 output is 0 / dust on the same inputs). |
| `CS_IrradianceCache_Shade` / `_ShadeSecondary` (`WHOLE` WaveWide + `ALIKE`) | wave OR over 64 lanes (volume loops, 2 or 8 rounds, bit walks of 33 rounds at most) | both host halves must walk the regions together | covered by the exact plan (wave64); not re-run here. |
| `CS_Primary_Shade`, `ShadeVerify`, `IrradianceCache_ShadeVerify` | none | n/a | cause of the loop limit is `VICTORY_UNTAGGED` table reads (primary-shade-limit.md), not a vodka rule. |
## Misc families vs vodka HEAD 1891845 (sr_tracing, scattering, water, decals, lens flares, ...; 2026-12-13)

Method: `vodka_census` for the 44 mapped programs of these families, then `ARCHDIFF_WG=<hashes>` (whole
workgroup, native wave64 reference vs our host-32 SPIR-V) at host 32, host 32 + `VICTORY_LANE_EXACT_LOOPS=narrow`
and host 64, seeds 7-10, and the same without `ARCHDIFF_NO_UB` to read the `ub:race` notes (a host-32-only
race is a cross-half LDS exchange with no barrier: the console runs it in one wave, so no `s_barrier`).
Values at default seeds: all programs that can be run match at host 32 except those that also differ at host 64
(so not split-wave: `CS_GatherDensityAreaForReadBack` 6128837e, `CS_ProjDecalReduceClassification_Vectorized`
679f9d1b seeds 7/10, the two `CS_DefragHeap_ComputeRelocations`, which need their code patch).

| program(s) | vodka claim | ours | status |
|---|---|---|---|
| lens_flares `CS_GeneratePowerOfTwoMips` d66b15a0, `CS_GenerateNonPowerOfTwoAlongYMips` dd820b6c (and the same shape in `CS_ScanMip*`/`MergeQuads`: no race) | `idle_lds_reads`: the mip chain writes LDS and reads it back across lanes 0-63 in one wave | **Was a real race**: `ds_write` by lane 32, `ds_read` by lane 0 with no barrier (host 32 `ub:race %1896[160]`, none at host 64). `lds_barrier.rs` only placed barriers at blocks post-dominating the entry, and the program's early `s_cbranch_scc1` to `s_endpgm` (uniform: s16 from the constants) made every later block "not uniform". **Fixed**: blocks that are not control dependent on a workgroup-uniform-divergent branch (`barrier_flow::workgroup_uniform_blocks`, the taint analysis `classify` already uses) and sit behind no guarded exit are uniform points too. `VICTORY_LDS_BARRIER_UNIFORM=0` = old (keyed). Race gone at host 32 in both programs; 602 `victory-spirv-emit` tests pass, new test `a_uniform_scalar_early_exit_does_not_lose_the_lds_barrier`. | b (fixed, default on, re-warm) |
| vfx_proj_decal_vbuffer `CS_ProjDecalReduceClassification_Vectorized` 679f9d1b | one real inter-thread dependence: LDS word 4 zeroed, each in-target lane `ds_add`s its hit, thread 0 reads the sum (0x16a0-0x16b8) and stores -1 to the tile word when 0; one barrier | **Still a race at host 32** (`ub:race %863[4] written by invocation 63, read by 0`, `ds_write; ds_add; ds_read` back to back with no barrier). The blocks stay "not uniform": the group-level early exits are tests on a `v_readfirstlane` of lane-derived values (tile word, "lane 0 outside"), which the taint analysis must treat as per-subgroup (host half 2's first lane is lane 32). Proof needed to clear them: the readfirstlane source is a buffer load at a workgroup-uniform address (the tile word) or a function of group ids only. | open (the exact plan / a readfirstlane-of-uniform-load rule would do it) |
| vfx_proj_decal_vbuffer `ProjDecalReduceClassification_Scalarized` 8d6cc102, `Resolve_*` 05f9df04/4a83c5f4, `Classify` 0ec65b01 | waterfall loops = one descriptor per pass; wave sums as a pairwise tree (DPP8, row_mirror, permlanex16, readlane 32); barriers only for the hit mask | Match at host 32 (seeds 7-10); `Scalarized` has readlane/readfirstlane hazards but its sums matched at default seeds. `Resolve_Scalarized` is refused only under `VICTORY_LANE_EXACT_LOOPS=narrow` ("a per-lane descriptor written where some lanes may not run") and translates by default. | a (default); narrow refuses one |
| scattering `CS_Gather*`, `GatherDiffusion` d7ad61fc, `GatherDensityAreaForReadBack` 6128837e, `SortRayTiles` bece2cf6, `DensityShadowMapMips` | wave ORs of the lights' masks (`meet[pass%3]`), 64-thread LDS radix sort with console LDS bounds | `GatherDiffusion`, `SortRayTiles` (seeds 7-9), `DensityShadowMapMips` match; `CS_Gather*` (29-30 KB) and `TV_Tiled*` are over archdiff's 16,000-byte bound (census only: hazards readlane 150/128, loops, not exact). `GatherDensityAreaForReadBack` differs by value at host 64 as well as 32 (model limit: the native loop does not stop on the fake inputs), so not a split result. `SortRayTiles` LDS reads past 2560 B return 0 via `VICTORY_LDS_EXACT` (default). | a / not checkable (size, model) |
| sr_tracing `GenerateRayBins`, `RayPrePass_*`, `RayBudgeting_Cull_RayBinning`, `Tiling_Generate_Opaque`, `CS_GenerateRayBinOffsets` d523a49e | rules `stripped_gone`, `idle_lds_reads`; `Tiling_Generate_Opaque` quality patch for the reflection filters | all match at host 32 except `GenerateRayBinOffsets` (native does not stop at default seeds): its half-wave scan/readlane bug is the ray-chain finding (`VICTORY_LANE_EXACT_LOOPS`). The `CODE` entries for the reflection filters are their quality choice (c). The RT trace/shadow replacements (`RaytraceVBuffer_*`, `RaytraceShadows_*`) are host ray-query rewrites of walks we do not build (BVH builder off). | a / c |
| water `CS_TransmissionVolumetrics*`, `GenerateTiles`, `CS_Transmission`, `ClassifyTiles*`, `CombineFacingCount*` | per-wave slot reservation, thread-0 LDS identities (patched), T# size reads | `GenerateTiles`, `Tiled`, `CS_Transmission` match at host 32; the big `TransmissionVolumetrics`/`VolumePortalsOnly`/`Tiled_LocalLights` are over the size bound (census: readlane 62-182, loops). The T# numeric reads are already served (`VICTORY_TSHARP_FIELDS`). `ClassifyTiles*`, `CombineFacingCount*`, `WindNew:CS_ProjectionIteration`, `CS_CloudDensityField`, `CS_Gather_Classified_4`: replacement-only in vodka (speed/DXIL), not in the rule census. | a / not checkable |
| ambient_map, DepthOfField, GpuParticleUpdate, InstanceCulling `CS_Tree_BatchCull*`, vfx_triangleClip `CollectTriangles` | `idle_lds_reads`, `stripped_gone`, `own_barriers` | `AmbientMap*`, `DepthOfField:*`, `Tree_BatchCull_ImposterOnly`, `GpuParticleUpdate:Visibility` match at host 32 (seeds 7-10); `Tree_BatchCull` (34 KB), `DrawBatch`, 1024/512-thread `CollectTriangles`/`BuildProjDecalTrail*` are outside the archdiff bounds (census only). | a / not checkable |
## Shadows family (2026-12-13: shadowmask, cascadeshadows_rendering/classify, rtdirectionalshadows)

Source: vodka `by_hash/whole.rs` (`LanePairs`: `CS_ShadowRenderTiled*`; `WaveWide`: `CS_GenerateShadowMasks*`), CHANGELOG
0.7.0 "allocation of local ray-traced shadow samples and shadow masks on 32-lane GPUs" and 0.2.2 "dark square sun/hair
shadows / 16x16 staircase local-light shadows on 32-lane NVIDIA GPUs".

| program(s) | vodka claim | ours | status |
|---|---|---|---|
| 19 `CS_ShadowRenderTiled*` (8x16 / 16x16 threads = 2 / 4 console waves) | `s_bcnt1_i32_b64 vcc` ("some lane of the wave is on a shadow edge", `s_cbranch_scc0`), the first lane's tile word and the flag-word epilogue are the whole console wave's | **Was wrong**: the exact plan covered only a workgroup of exactly 64 threads, so these programs kept half-wave counts (hazards `lane-count` 364-4516 per program) and the two halves of a console wave took different paths. **Fixed**: `VICTORY_LANE_EXACT_WAVES` (default on, keyed) extends the plan to whole numbers of console waves (slots by `index & !63`, partner `index ^ 32`; no per-wave region skips, `exact_regions.rs`). The 8 loop-free ones are exact (Cascades, CascadesAlpha, Misc, MiscAlpha, MiscCB, MiscHair, MiscHairAlpha, ClearRaster); the 12 with loops need `VICTORY_LANE_EXACT_LOOPS=1` (then 6 of 12 hazard-free, the 6 Alpha/Cascades PPPC/CB variants still have mask exchanges outside uniform points). | b (fixed) |
| `CS_GenerateShadowMasks{,_HairOnly,_Raytraced}` (7e89f4ad, 0c9f3d9e, 48f5bc83) | wave-wide: six reductions, lane-per-list-entry loop, `s_bcnt1` tile paths, first-lane atomics | 8x8 = one console wave, looped, so the default plan keeps half-wave counts (hazards 524-531 `lane-count`). `VICTORY_LANE_EXACT_LOOPS=narrow` is the general answer (candidate default, needs the live A/B). archdiff: fake memory never leaves the early bounds exit (0 registers, 0 stores compared), so this is **not proved either way on the CPU**. | a/b open |
| `CS_DenoiseShadowMaskPoissonDisc{,Packed}` (7110fafa, 77dce52a) | readlane/readfirstlane of 8 lanes at dx,dy = +-2 (v_readfirstlane/v_cmpx/v_readlane waterfall) | 64 threads, hazards 8 readfirstlane + 8 readlane, kept half-wave plan (loops). Same status as above. | open |
| `CS_TraceShadowRays_*` (9) and `rtdirectionalshadows:*` (25) | replaced by HLSL with a host ray query | RT consumers; skipped with `VICTORY_RAYTRACING=off`, no Vulkan RT walk here | c |
| shadow-mask atlas byte layout (issue #2806, `code.rs` `0x40c3_10aa_bce1_82f4`, `0x342a_9848_c7dc_1377`) | their layer stores `round(63 sqrt v) << 2 \| min(class,3)` because TL reads `byte/255` | their own layout choice; we keep the console's (TL here is the title's own code). Not ported. | c |
| `CS_CalcRasterClassificationListCounts` / `CS_WriteRasterClassificationResults` / `CS_ShadowUnifiedClearRaster` | stripped, LDS reads, 1024-thread console waves exchange counts | classify: 1024 threads, "machine" form, hazards `lane-count` 13-14, not covered by the plan (state machine); ClearRaster: exact now. | open (classify) |

Evidence: `archdiff/tests_exact_waves.rs` (hand-assembled `v_cmp; s_bcnt1_i32_b64; s_cbranch_scc0` and `v_readlane_b32 .., 40` in 128 / 256-thread
workgroups: match the console with the plan, `=0` differs from it in lanes 0-31).

## Lowering audit part 2: image ops, typed formats, exports (CPU, 2026-12-13)

Source vodka `larp-shader/src/emit/lower.rs` (`image`, `read_bias`, `cube_direction`, `format_load`), GPL-3.0. Report: scratchpad `vodka-images.md`.

| vodka claim | ours | verdict |
|---|---|---|
| `image_gather4_l[_o]`: four texel reads at the named level | OpImageGather read level 0 (culling depth pyramid) | **fixed** `VICTORY_GATHER_LEVEL` (`gather_level.rs`), 232 insts / 16 CS, re-warm |
| `image_sample_c*`: comparison | skipped without `VICTORY_SAMPLER_STATE` (raw depth) | **fixed** `VICTORY_SAMPLE_C_PCF` (`pcf.rs`: gather + per-texel compare + bilinear weights), 15.2k insts / 3.7k programs |
| CS implicit sample: gradients from quad lanes | level 0 | **fixed** `VICTORY_CS_SAMPLE_GRAD` (`image_cs_grad.rs`), 1.8k insts / 761 CS |
| a16 `_b` bias is an f16 in a whole dword | read as f32 | **fixed** `VICTORY_A16_BIAS`, 112 insts |
| cube s,t in [1,2] (+1.5) | passed to the 2D-array alias unchanged | **fixed** `VICTORY_CUBE_FACE_COORD`, 19.6k insts |
| `format_load` all GFX10 formats | title uses tbuffer 24/50/56/60/69 only; `typed.rs` has them | already right; scaled/float/565 formats not served and not used |
| compr / null / mrtz exports | no compr in the archive, mrtz depth-only, null stores nothing | already right |
| rcp/rsq/sqrt/log/exp edges | `rcp_round.rs`, isa-ref fuzzer | already right |

Open: `_cl` min-LOD clamp; sample_c on heap descriptors.
