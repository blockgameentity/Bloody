# vodka -> victory shader hash map

Every program that [skuza-oss/vodka](https://github.com/skuza-oss/vodka) (a GPL-3.0 fork of larp, a
D3D12-hosted compatibility layer for the same title) replaces with hand-written HLSL
(`shaders/replace/<hash>.<stage>.hlsl`) or names in a per-program rule
(`crates/larp-shader/src/emit/by_hash/*.rs`), with our hash and the title's name.

- **theirs**: first 8 bytes of BLAKE3 over the raw container, big-endian (`by_hash::hash`); for
  `table(dxil)` rows, BLAKE3 over the container's `DXIL` part (`by_hash::key`, the lowering `TABLE`).
- **ours**: `victory_shaders::names::hash16` (XXH3-128 of the container).
- **what**: `replace:<stage>` = a full HLSL replacement; `rule:<list>` = a `by_hash` list
  (`whole` = the form chosen for the program, e.g. `LanePairs`, `WaveWide`); `table(...)` = a lowering
  rule (`swizzle_exec`, `unread` edges); `code(named)` = a program a `CODE` (GFX10 code patch) comment
  names (the `CODE` key itself is length + FNV-1a of the GFX10 code, not mapped here).
- Built from `shaders.rpf` by
  `VODKA_ARCHIVE=<shaders.rpf> VODKA_OUT=<file> scripts/shell cargo nextest run -p victory-shaders --test vodka_map --run-ignored only`
  (`crates/victory-shaders/tests/vodka_map.rs`, 25,896 distinct containers), joined against the hashes
  in vodka's tree as cloned on 2026-12-12. Every one of their hashes was found in our archive.
- Rows of interest for our blockers: `CS_GenerateMaterialMasks` (ours `8a807bf7cf216f60`, replaced),
  all four `VS_TiledLighting` (replaced: zero-GS rectangle expansion), `TL_PS_PBR_MATERIAL_STANDARD`
  (ours `70b2acafa6820847`, only named by a shadow-atlas `CODE` comment: not replaced),
  `CS_MaterialTilesInitial` (`idle_lds_reads`), `InstanceCulling:CS_Tree_BatchCull*` (`idle_lds_reads`,
  `stripped_gone`), `CS_Gather_Classified_4` and six `CS_ScreenProbes_TraceRays*` (replaced).

| theirs | what | ours | name |
|---|---|---|---|
| 5c6224a6bc3a4066 | rule:stripped_gone | a9d5a42c85342f64 | alphaResolve:CS_AlphaTransmissionDepthTileGenerationMip1_5ad8129c_Wrapped |
| 9bdd33d77fb8ca0f | rule:stripped_gone | 6c9ee2c8148c7956 | alphaResolve:CS_AlphaTransmissionDepthTileGenerationMip25_a1268fba_Wrapped |
| 2da4beb386509b77 | table(container) | a0666de906a95ca4 | alphaResolve:CS_AlphTransmissionPrefilterMip_610a2fad_Wrapped |
| cdbef7a4c5a6bfb2 | table(dxil) | a0666de906a95ca4 | alphaResolve:CS_AlphTransmissionPrefilterMip_610a2fad_Wrapped |
| e24dff38794241ab | rule:idle_lds_reads, rule:stripped_gone | 77df670caec399a3 | ambient_map:CS_AmbientMapSkyClassified16_5f10d278_Wrapped |
| 78c04f8d197a2904 | rule:idle_lds_reads, rule:stripped_gone | 44ec8c54ba711a81 | ambient_map:CS_AmbientMapSkyClassified32_5f10d278_Wrapped |
| e798cc38df9dabc0 | rule:idle_lds_reads, rule:stripped_gone | c70af95209cac5b5 | ambient_map:CS_LightMapPropagate_e1d93478_Wrapped |
| eae3498e6553afa8 | replace:compute, rule:idle_lds_reads, rule:stripped_gone | 44fce9e4fd8826ba | cascadeshadows_classify:CS_CalcRasterClassificationListCounts_71bbdf9d_Wrapped |
| 0c028454b58543f0 | rule:stripped_gone | a60e8c0a2508343b | cascadeshadows_classify:CS_ShadowUnifiedClearRaster_6bcdd348_Wrapped |
| b8f3f7979d6bbc50 | replace:compute, rule:stripped_gone | a346d217e25412cc | cascadeshadows_classify:CS_WriteRasterClassificationResults_71bbdf9d_Wrapped |
| 191ecaed66eea3b1 | replace:compute, rule:stripped_gone | 59e9e5842cdc9c28 | cascadeshadows_rendering:CS_ShadowRenderTiledCascades_9945271c_Wrapped |
| ab5455fc6abb804f | rule:stripped_gone, rule:whole | f1a46ba9a565a9fb | cascadeshadows_rendering:CS_ShadowRenderTiledCascadesAlpha_9945271c_Wrapped |
| 922e1d0ee1e19a85 | rule:stripped_gone | e532da7903e15833 | cascadeshadows_rendering:CS_ShadowRenderTiledCascadesAlphaCB_9945271c_Wrapped |
| f133e35efed2a48a | rule:stripped_gone | 02765e480405d562 | cascadeshadows_rendering:CS_ShadowRenderTiledCascadesAlphaCBPPPC_9945271c_Wrapped |
| d7db57731ada919b | rule:stripped_gone, rule:whole | d21cd8b8c7a188df | cascadeshadows_rendering:CS_ShadowRenderTiledCascadesAlphaPPPC_9945271c_Wrapped |
| be6ce5d849d51127 | rule:stripped_gone | b1d22af099700d48 | cascadeshadows_rendering:CS_ShadowRenderTiledCascadesCB_9945271c_Wrapped |
| 20b78ee12ecdb57d | rule:stripped_gone | 761c7957143f6f0b | cascadeshadows_rendering:CS_ShadowRenderTiledCascadesCBPPPC_9945271c_Wrapped |
| ce79e9eba7ae0348 | rule:stripped_gone | c6e685fa0f08644c | cascadeshadows_rendering:CS_ShadowRenderTiledCascadesPPPC_9945271c_Wrapped |
| 65de113e23fa4fdd | rule:stripped_gone, rule:whole | 993f7702c123a6ce | cascadeshadows_rendering:CS_ShadowRenderTiledMisc_9945271c_Wrapped |
| 31d703207b51549a | rule:stripped_gone, rule:whole | 577b3d993e91105d | cascadeshadows_rendering:CS_ShadowRenderTiledMiscAlpha_9945271c_Wrapped |
| fa0bd10a35bfef3c | rule:stripped_gone | 39268f2c05c0fc38 | cascadeshadows_rendering:CS_ShadowRenderTiledMiscAlphaPPPC_9945271c_Wrapped |
| 804b342cb4b9d1e9 | rule:stripped_gone, rule:whole | 9dbdd04dfa002147 | cascadeshadows_rendering:CS_ShadowRenderTiledMiscCB_9945271c_Wrapped |
| 56f3bf2d9388e5a7 | rule:stripped_gone, rule:whole | 2253b5f5cee24236 | cascadeshadows_rendering:CS_ShadowRenderTiledMiscCBPPPC_9945271c_Wrapped |
| 240cb516c1af0bc3 | rule:stripped_gone, rule:whole | 382f0d088c9a8ab3 | cascadeshadows_rendering:CS_ShadowRenderTiledMiscHair_9945271c_Wrapped |
| 1d44a723bdebbf27 | rule:stripped_gone, rule:whole | c0f6ddfdce67d0b9 | cascadeshadows_rendering:CS_ShadowRenderTiledMiscHairAlpha_9945271c_Wrapped |
| abd7a22106898c66 | rule:stripped_gone, rule:whole | d67494b58aea37e7 | cascadeshadows_rendering:CS_ShadowRenderTiledMiscHairAlphaPPPC_9945271c_Wrapped |
| b4b0427232707598 | rule:stripped_gone, rule:whole | 8a3ad56780cd08c8 | cascadeshadows_rendering:CS_ShadowRenderTiledMiscHairPPPC_9945271c_Wrapped |
| 466ec41d3f9d24c0 | rule:stripped_gone, rule:whole | 76e333423e531b6f | cascadeshadows_rendering:CS_ShadowRenderTiledMiscPPPC_9945271c_Wrapped |
| b22a16a178976e1b | rule:stripped_gone | 37c171075348a693 | compute_graph_ops:CS_TransposeVecMatMulAlignedOperation_81003b08_Wrapped |
| 02737aba304c298a | replace:compute | c21b9d6bfe41673e | deferred_tiled:CS_ComputeClosestDepth_b7f77d55_Wrapped |
| 32ed072b9f845048 | replace:compute | de0eb52020a91f2c | deferred_tiled:CS_LaserLightShadowRaytracing_c3ab3042_Wrapped |
| 2b17036bf3a1d615 | rule:stripped_gone | 3ae8718a13806677 | DepthOfField:CS_TileClassificationNeighborhood3x3_f310e022_Wrapped |
| f8a6133bfedc5759 | rule:stripped_gone | ac4497d1b092fcb4 | DepthOfField:CS_TileClassificationNeighborhoodBoundary_38d976c4_Wrapped |
| a1f6cdf8874960a9 | rule:stripped_gone | a638b58339fb45a4 | DistantObjects:CS_DistanceWindowEmissivesCulling_8ff56a6e_Wrapped |
| caf96a3229145fa6 | replace:compute | 7428c92024b0f938 | GpuParticleCollision:CS_CollisionRaytraced_2776e795_Wrapped |
| df3cf10a274e26ca | rule:idle_lds_reads, rule:stripped_gone | 23423dfba4ef8885 | GpuParticleEmit:CS_Emit_Static_Cylinder_76708c80_Wrapped |
| f8f50ab85e7b10bb | rule:idle_lds_reads, rule:stripped_gone | 88fdebeea29ef943 | GpuParticleUpdate:CS_DrawBatch_678d221c_Wrapped |
| 369cbe906ea72764 | rule:stripped_gone | 9239231235d269b1 | GpuParticleUpdate:CS_Visibility_7226f52c_Wrapped |
| 92c12c7a7d607a9a | rule:stripped_gone | 53295aef463113c1 | hair_resolve:CS_GenBlurArgs_4abedeb5_Wrapped |
| bfad8c6743ac5977 | rule:stripped_gone | f8e9acf412157003 | hair_resolve:CS_HairTileClassify_0dd75da1_Wrapped |
| f8f712930c606707 | rule:whole | 0173be070dd901d4 | indirect_diffuse_lighting:CS_DeferredFallback_BVH_20b5550e_Wrapped |
| 40bc5fd052acfdf4 | rule:whole | a4802c28ffc91f40 | indirect_diffuse_lighting:CS_DeferredFallback_Fallback_20b5550e_Wrapped |
| 294e7cdd91ebd1f1 | rule:whole | 57f246c88ce19c21 | indirect_diffuse_lighting:CS_DeferredFallback_Voxels_20b5550e_Wrapped |
| c44697c4f620d86e | replace:compute | e3d916972ca8df18 | indirect_diffuse_lighting:CS_DeferredGather_Mixed_21653e30_Wrapped |
| 645f920002a6a43f | replace:compute | 85ee1ebe7d661c9c | indirect_diffuse_lighting:CS_DeferredGather_Mixed_Wave32_668928d8_Wrapped |
| be1e7049f0bd75d0 | replace:compute | 3e54d9b3c89aef72 | indirect_diffuse_lighting:CS_DeferredGather_Shared_21653e30_Wrapped |
| 47c46db387f30d7e | replace:compute | b47b61cb1b4c8e68 | indirect_diffuse_lighting:CS_DeferredGather_Shared_Wave32_93b27ba0_Wrapped |
| 2dc364df5d3278b8 | replace:compute | 5f4a8014ca7c61c7 | indirect_diffuse_lighting:CS_FinalGather_0_1_1_0_a1d0fa7d_Wrapped |
| 940c2635dc1312f4 | replace:compute | b95d0de43a86dfa3 | indirect_diffuse_lighting:CS_FinalGather_1_1_1_0_a1d0fa7d_Wrapped |
| 2809db6c31de483d | rule:stripped_gone | c92ddcce890b0838 | indirect_diffuse_lighting:CS_GenerateRayBinOffsets_d9de1a55_Wrapped |
| be59cd593738e557 | replace:compute | f5af2ebda10653e9 | indirect_diffuse_lighting:CS_PPR_Raytrace_20903719_Wrapped |
| a893b565f10994b2 | rule:whole | 9a0dda22a8d8d6ef | indirect_diffuse_lighting:CS_ResolveVBuffer_Voxels_07b1ef79_Wrapped |
| 34fb51b8a0312e82 | replace:compute | 8c496945ebc9d5fe | indirect_diffuse_lighting:CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c_Wrapped |
| f76abe011ea678b3 | replace:compute | b68b1bac3d480403 | indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_1b4df702_Wrapped |
| d5f6125b52723fc9 | replace:compute | 7767aa7d17415862 | indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_WithFar_1b4df702_Wrapped |
| 0f9382de73901605 | replace:compute | 89590f78dc0951e7 | indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_1b4df702_Wrapped |
| ca91c1392fd098a4 | replace:compute | f0a713eea3d09ecc | indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_WithFar_1b4df702_Wrapped |
| 9ac4b1d124bf5473 | replace:compute | 255698e5040c2a83 | indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_43a82a92_Wrapped |
| f22a76fcb967ee59 | replace:compute | 7de70a3e90f83bf1 | indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar_43a82a92_Wrapped |
| 3adb6fc86da11a5b | replace:compute | 49fe682073c5f3fb | indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning_ff46f98f_Wrapped |
| 306e8053bb5c7b83 | replace:compute | 0b4dbf76873df60a | indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning_WithFar_ff46f98f_Wrapped |
| 3d121c93c7f9a057 | replace:compute | 00b3ee0fa98c633d | indirect_light_probes:CS_GatherAlphaVBuffer_e491b82f_Wrapped |
| 36f04a4ed0ad1d9b | replace:compute | 7a724c7f8a44d26b | indirect_light_probes:CS_GatherAlphaVBuffer_WithFar_e491b82f_Wrapped |
| a74a0746279f960d | replace:compute | c11626a61b410465 | indirect_light_probes:CS_IrradianceCache_GatherVBuffer_cc76bb5a_Wrapped |
| b58eb3ca6ee46427 | replace:compute | 3e239f114a2f73bf | indirect_light_probes:CS_IrradianceCache_GatherVBuffer_WithFar_cc76bb5a_Wrapped |
| 0a5d4f9047b3dce4 | rule:alike, rule:batched_lane_reads, rule:half_wave_lds | 4aca98a22d97d995 | indirect_light_probes:CS_IrradianceCache_IntegrateIrradianceSH_cb05754f_Wrapped |
| e07a678d3f79d4cd | rule:stripped_gone | f154ff533f1f3b6c | indirect_light_probes:CS_IrradianceCache_RegisterAllocationRequests_9e4846f6_Wrapped |
| a53a7977fe762268 | rule:alike, rule:whole | c586043076766ad1 | indirect_light_probes:CS_IrradianceCache_Shade_823aad37_Wrapped |
| be14e72d86362031 | rule:alike, rule:whole | 3ca9c4b0cad54e1a | indirect_light_probes:CS_IrradianceCache_ShadeSecondary_185f8341_Wrapped |
| 5f13c9550dc4ab39 | replace:compute | b758a019905d347c | indirect_light_probes:CS_IrradianceCache_ShadowTrace_ad5ad774_Wrapped |
| f607780aa8e502d0 | replace:compute | 09db0e75428b19ee | indirect_light_probes:CS_IrradianceCache_ShadowTrace_WithFar_ad5ad774_Wrapped |
| aeb93e0888250bd3 | replace:compute | f3a1c3c9830e2787 | indirect_light_probes:CS_Primary_GatherVBuffer_cc76bb5a_Wrapped |
| 3592426e3e9142d8 | replace:compute | f5ee6f5f09a0dc08 | indirect_light_probes:CS_Primary_GatherVBuffer_WithFar_cc76bb5a_Wrapped |
| 14264103296aa43a | rule:stripped_gone | 52ca6a87d5b59d67 | indirect_light_probes:CS_Primary_RegisterAllocationRequests_98f31ccb_Wrapped |
| b1317a69b11072be | replace:compute | b8997b665ce3962f | indirect_light_probes:CS_VirtualTable_SortJobs_4b56d26d_Wrapped |
| 55679a0547649d0b | rule:idle_lds_reads, rule:stripped_gone | e72257eabafce4b8 | InstanceCulling:CS_Tree_BatchCull_c47eb2b0_Wrapped |
| 89d08e561897d4e5 | rule:idle_lds_reads, rule:stripped_gone | 2bca053e5ead6444 | InstanceCulling:CS_Tree_BatchCull_ImposterOnly_c47eb2b0_Wrapped |
| 7c4002c5baa28f33 | rule:idle_lds_reads, rule:stripped_gone | dd820b6c6003f087 | lens_flares:CS_GenerateNonPowerOfTwoAlongYMips_fc908f05_Wrapped |
| 647443e8b7b68415 | rule:idle_lds_reads, rule:stripped_gone | d66b15a0ff058e8e | lens_flares:CS_GeneratePowerOfTwoMips_fc908f05_Wrapped |
| 119ee96f602f1668 | rule:idle_lds_reads, rule:stripped_gone | 5c96e78cf0a30e09 | lens_flares:CS_MergeQuads_152b6c40_Wrapped |
| 3c196d81eca7ff15 | rule:idle_lds_reads | ebd0f308941f69cd | lens_flares:CS_ScanMip0_bc5bc6d8_Wrapped |
| acf14a70f37fb012 | rule:idle_lds_reads | 3f37ec3d5a292366 | lens_flares:CS_ScanMip1_8da49b1b_Wrapped |
| f79824724d8e2daf | rule:idle_lds_reads | 81f80da32213f46e | lens_flares:CS_ScanMip2_4d199c44_Wrapped |
| f0aa2b1e79275592 | rule:idle_lds_reads | caf49d50a32a01d1 | lens_flares:CS_ScanMip3_eb67b668_Wrapped |
| 792af18f4ca4c474 | code(named) | 9881dad7309f821a | meshlet_tessellation:CS_CalcChunkOffsets_bef0f0d3_Wrapped |
| 925d917ce78662eb | rule:chosen_samplers | 49317b5b837f4583 | MST_DS_CascadeShadows_PNTriTexture_f20f9e0d_Wrapped |
| efce39ec51c443c0 | rule:chosen_samplers | 452e24112a39ea0d | MST_DS_TerrainTransform_bf04fd13_Wrapped |
| f4fd42dc10ebd74d | rule:chosen_samplers | 683a55b851956748 | MST_DS_TerrainTransform_e4f169e0_Wrapped |
| 5bd95fdec765c0d6 | replace:mesh | 11bde1439fd98505 | MS_VS_PedTransformPreSkinD_b1a27fc2_Wrapped |
| f841ad74ec6e7367 | replace:mesh | df82680aff070967 | MS_VS_PedTransformPreSkinD_b1a27fc2_Wrapped |
| 21f414fca24daada | table(dxil) | c31c6f8290f82936 | ped_standard_animal:CS_RaytracingResolve_b1139868_Wrapped |
| 3d10c5ac254b9a3d | table(container) | c31c6f8290f82936 | ped_standard_animal:CS_RaytracingResolve_b1139868_Wrapped |
| 3e8378347ebfd6ef | table(dxil) | 667a9978daa04f04 | ped_standard_head:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| a73284b60aa303ed | table(container) | 667a9978daa04f04 | ped_standard_head:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| a1266cc7391ae0d6 | table(container) | 00b945fe59a53bb4 | ped_standard_head:CS_RaytracingResolve_b1139868_Wrapped |
| a9b16f07d49b0865 | table(dxil) | 00b945fe59a53bb4 | ped_standard_head:CS_RaytracingResolve_b1139868_Wrapped |
| 4e69dc8770bf27fc | table(container) | 8e92f01eb478bd7c | ped_standard_lod_head:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| c0252be536973bb0 | table(dxil) | 8e92f01eb478bd7c | ped_standard_lod_head:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| 203f78efece5bbdf | table(container) | 78ae602abf213a44 | ped_standard_lod_head:CS_RaytracingResolve_b1139868_Wrapped |
| f2e4d715aed9aaa5 | table(dxil) | 78ae602abf213a44 | ped_standard_lod_head:CS_RaytracingResolve_b1139868_Wrapped |
| 2888ef2125613a27 | table(dxil) | 43de10a0607c9cf2 | ped_standard_lod_skin:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| f018c205b5199d39 | table(container) | 43de10a0607c9cf2 | ped_standard_lod_skin:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| 3c892f752a0ec7b1 | table(dxil) | 35895d20f789fe9a | ped_standard_lod_skin:CS_RaytracingResolve_b1139868_Wrapped |
| 52ab310c43b9f99c | table(container) | 35895d20f789fe9a | ped_standard_lod_skin:CS_RaytracingResolve_b1139868_Wrapped |
| 0ae69044bfd15035 | table(container) | 41002d58b74a5983 | ped_standard_skin:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| 1009d1166a927375 | table(dxil) | 41002d58b74a5983 | ped_standard_skin:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| 49d42693dffe5a15 | table(dxil) | cf0ad94b4b6b8246 | ped_standard_skin_tattoo_bake:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| be85f65a58656cec | table(container) | cf0ad94b4b6b8246 | ped_standard_skin_tattoo_bake:CS_RaytracingResolve_ae7b7f3c_Wrapped |
| 7c649c422f6208e4 | replace:pixel | b06a3781400d0eee | PS_Composite_97148495_Wrapped |
| 456f02b52910aabc | replace:pixel | 578bbabb082e0d39 | PS_CompositeIndirectDrawBlend_b2bfd10d_Wrapped |
| 43e24028d4a1faef | replace:pixel | 9e93b8cb9fa4a3a8 | PS_DeferredTextured_c5fd36bb_Wrapped |
| 43fc2af1f70920f1 | replace:pixel | 1780be54fd79d43e | PS_DeferredTexturedStdNC_48fb7423_Wrapped |
| c3f65a5eb6b8cbb3 | replace:pixel | c71b04bcf98f351f | PS_FogVolumeProxy_6bcdb433_Wrapped |
| fd67a8f1ed9dbd52 | rule:bounded_scalar_reads | fdf8e3c65718362c | PS_GaussianSeparableHorizontalRGBA_ef012854_Wrapped |
| 99c77b686a2d332c | rule:bounded_scalar_reads | 8abddb04204f3383 | PS_GaussianSeparableVerticalRGBA_ef012854_Wrapped |
| 2d0cace65bc05bb2 | replace:pixel | 4b0649022be16fe3 | PS_HairStrandVBuffer_8e7634e5_Wrapped |
| 028198219db43888 | rule:chosen_samplers | 429fdb1ad9f8b117 | PS_MirrorReflectionTexturedDeferred_b939d3e0_Wrapped |
| 386771306a526f9e | rule:chosen_samplers | d2d44dba3b148f4d | PS_MirrorReflectionTexturedDeferred_b939d3e0_Wrapped |
| 433fb2aeec8a63f2 | rule:chosen_samplers | d5494636d349a779 | PS_MirrorReflectionTexturedDeferred_b939d3e0_Wrapped |
| 4909ccd69ef29ded | rule:chosen_samplers | 07fd0859ad759311 | PS_MirrorReflectionTexturedDeferred_b939d3e0_Wrapped |
| 6c3a24ab3406c760 | rule:chosen_samplers | 29a4b6c660b75e94 | PS_MirrorReflectionTexturedDeferred_b939d3e0_Wrapped |
| 95d14fac2a5b5840 | rule:chosen_samplers | fd5430e613fc5b14 | PS_MirrorReflectionTexturedDeferred_b939d3e0_Wrapped |
| cbfeba8fce1dd1ae | rule:chosen_samplers | 1eba50ee32d52393 | PS_MirrorReflectionTexturedDeferred_b939d3e0_Wrapped |
| 09cee52e3ebbdf51 | code(named), rule:ordered_views | cc64cd0b29f11c50 | PS_PedTexturedCutOutTint_Zero_8aeae56d_Wrapped |
| 1b1bee1ab00a82b5 | code(named), rule:ordered_views | 0a8b418e72417075 | PS_PedTexturedCutOutTint_Zero_8aeae56d_Wrapped |
| aafcf40b30b9df18 | code(named), rule:ordered_views | 1c49953fe8baf154 | PS_PedTexturedCutOutTint_Zero_8aeae56d_Wrapped |
| c94ff21793ffd81e | code(named), rule:ordered_views | 5d532a547213fa29 | PS_PedTexturedCutOutTint_Zero_8aeae56d_Wrapped |
| f0296ce9fbe481cb | code(named), rule:ordered_views | 85414eaacc4b1d70 | PS_PedTexturedCutOutTint_Zero_8aeae56d_Wrapped |
| 5ac9e7769a54e90c | code(named), rule:ordered_views | de10152e73390351 | PS_PedTexturedCutOutTint_Zero_af24a1cd_Wrapped |
| 8c5ae9ea0f2158eb | code(named), rule:ordered_views | 4ad64e654bd3a441 | PS_PedTexturedCutOutTint_Zero_af24a1cd_Wrapped |
| c1dacd75698a5db8 | code(named), rule:ordered_views | 39d6f81c5f2912b5 | PS_PedTexturedCutOutTint_Zero_af24a1cd_Wrapped |
| a76619e2dcb45652 | code(named), rule:ordered_views | 3d74a2d0e73f745e | PS_PedTexturedCutOutTint_Zero_d215f36c_Wrapped |
| bb3f113d13bd2788 | code(named), rule:ordered_views | 360223a4d4227e3c | PS_PedTexturedCutOutTint_Zero_d215f36c_Wrapped |
| 6539386abadf88c7 | replace:pixel | 91a94a8293772cfa | PS_PropFoliageDeferredTo_GBuffer_33e09f97_Wrapped |
| 64ea0f3428db6a24 | replace:pixel | 6962456be98f6e75 | PS_PropFoliageDeferredTo_GBuffer_490a951c_Wrapped |
| 023e53b08ce01357 | rule:chosen_samplers | f890fbb74d341e00 | PS_PuddleDetect_1af1d70b_Wrapped |
| 5a94c88f2ee40bc8 | rule:chosen_samplers | 4270e97de4ee9084 | PS_PuddleDetect_1af1d70b_Wrapped |
| a7dc32bf2185e215 | rule:chosen_samplers | 094ea39670ebd4d3 | PS_PuddleDetect_1af1d70b_Wrapped |
| bc78a82ba2382a71 | rule:chosen_samplers | 5e52a537b2632aae | PS_PuddleDetect_1af1d70b_Wrapped |
| d54ba0ff001dabdd | rule:chosen_samplers | 3c33eaa89b5b335e | PS_PuddleDetect_1af1d70b_Wrapped |
| 86c214405bf22736 | rule:chosen_samplers | d11e81794a2dd99c | PS_PuddleDetect_bf04fd13_Wrapped |
| 103ee468bb36e9f7 | rule:chosen_samplers | b0757ff7c8356519 | PS_TexturedDeferred_b939d3e0_Wrapped |
| 45fa76191e66c3ce | rule:chosen_samplers | 317dcba0d1829e4a | PS_TexturedDeferred_b939d3e0_Wrapped |
| 481ab63a1473061d | rule:chosen_samplers | 9120fc05b7a2dc3b | PS_TexturedDeferred_b939d3e0_Wrapped |
| 54fac5d3e86f9aa3 | rule:chosen_samplers | 145086d5aefb8fde | PS_TexturedDeferred_b939d3e0_Wrapped |
| 7da1402abc1d4af4 | rule:chosen_samplers | 9c4884bee8be288c | PS_TexturedDeferred_b939d3e0_Wrapped |
| 91321f9948435001 | rule:chosen_samplers | 9226394c17e4402d | PS_TexturedDeferred_b939d3e0_Wrapped |
| ce86cdeea9f1b2c7 | rule:chosen_samplers | 2ffb11ebe5d755fe | PS_TexturedDeferred_b939d3e0_Wrapped |
| 006267451f43e7de | rule:chosen_samplers | 6f4109367bea6476 | PS_TexturedDeferred_e4f169e0_Wrapped |
| 70b1e733c912c8e9 | rule:chosen_samplers | 4a18f31a106bb3c0 | PS_TexturedDeferred_e4f169e0_Wrapped |
| f70d4e2a8eb354a6 | rule:chosen_samplers | 5d0042a8a7d5fbca | PS_TexturedDeferred_e4f169e0_Wrapped |
| 17cb5f1075a00ef9 | rule:chosen_samplers | 9114b4b7fd1d3418 | PS_TexturedLit_8_72e4d142_Wrapped |
| 5ff5fd0611b044d1 | rule:chosen_samplers | c32c6451a78c0e62 | PS_TexturedLit_8_72e4d142_Wrapped |
| 70cb520ef8275799 | rule:chosen_samplers | e7d5b2b4f10d2c2a | PS_TexturedLit_8_72e4d142_Wrapped |
| 71f318decc1233b0 | rule:chosen_samplers | 1dfb28cde9412844 | PS_TexturedLit_8_72e4d142_Wrapped |
| bb23eaac564f1d86 | rule:chosen_samplers | 167da182d20460bd | PS_TexturedLit_8_72e4d142_Wrapped |
| c8bf259e98736faf | rule:chosen_samplers | 0f87b56bbf8a80e3 | PS_TexturedLit_8_72e4d142_Wrapped |
| d7f87775f42fab9f | rule:chosen_samplers | d61601cefd171e03 | PS_TexturedLit_8_72e4d142_Wrapped |
| 36fcfa1f850bdcf1 | rule:chosen_samplers | aeab7195d028f1ce | PS_TexturedLit_ReflectionMap_7c954400_Wrapped |
| 4336a35992d1fa4b | rule:chosen_samplers | 62b4c0c8cd7d6be2 | PS_TexturedLit_ReflectionMap_7c954400_Wrapped |
| 58899977d59e95c9 | rule:chosen_samplers | fde5d51202e3acce | PS_TexturedLit_ReflectionMap_7c954400_Wrapped |
| 676c77fe81c73ce6 | rule:chosen_samplers | d5da444cf6ecc9a1 | PS_TexturedLit_ReflectionMap_7c954400_Wrapped |
| 8f0871129b4f3061 | rule:chosen_samplers | a8a3cbbdc536fd74 | PS_TexturedLit_ReflectionMap_7c954400_Wrapped |
| cbf2f85a3c0e5043 | rule:chosen_samplers | 0222c9ce7a2fecc5 | PS_TexturedLit_ReflectionMap_7c954400_Wrapped |
| e2f95452ecaeb5e6 | rule:chosen_samplers | 6d5bf0a0ba917ba3 | PS_TexturedLit_ReflectionMap_7c954400_Wrapped |
| 405bfb31f54125ae | code(named) | f5e300521fa863e2 | PS_VoxelizeVisiblity_f406ea93_Wrapped |
| 2561af9577c47289 | replace:compute, rule:whole | 5b5e531f1b3cf0ab | ptx_prerender:ptfx_CS_lightAtlas_Sprite_7939318e_Wrapped |
| c9da71da40af2e28 | rule:stripped_gone | 8301c3dac2f4a732 | ptx_prerender:ptfx_CS_PreRenderSprite_851f6c83_Wrapped |
| b0f711280e298008 | replace:compute | aa8bbaf3bbadef71 | rtdirectionalshadows:CS_RTDistantLODLightShadow_1f264f64_Wrapped |
| a1b20bc47e3c9597 | replace:compute | 65ca5bc408217923 | rtdirectionalshadows:CS_RTDistantShadowTrace32_Tiled_d6296256_Wrapped |
| e8c962358d862e3f | replace:compute | 566e9b8f34ad74f1 | rtdirectionalshadows:CS_RTDistantShadowTraceLeakPlug32_Tiled_d6296256_Wrapped |
| afeea48bbb9913ad | replace:compute | 29aac2725f76f42f | rtdirectionalshadows:CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled_d6296256_Wrapped |
| 17829ac71aab4e8d | replace:compute | 13274efdae3e081d | rtdirectionalshadows:CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled_d6296256_Wrapped |
| e9c39e7efe3c508d | replace:compute | 9d43a87ef778f4ab | rtdirectionalshadows:CS_RTShadowTrace32HQ_0c84ea88_Wrapped |
| 881646f629ed5b13 | replace:compute | 928ff18128a724a2 | rtdirectionalshadows:CS_RTShadowTrace32HQFarOnly_e7bb4f6b_Wrapped |
| fb515ca95d694c18 | replace:compute | 9165341cb537f107 | rtdirectionalshadows:CS_RTShadowTrace32HQ_Tiled_bfd3b062_Wrapped |
| 534b3645dd344ab2 | replace:compute | 01fbb3f4b811bd5a | rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly_878e50eb_Wrapped |
| 43ce3255529b200a | replace:compute | 74912d4c756c6bf6 | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_0c84ea88_Wrapped |
| b1e1f8b58b12a8bb | replace:compute | 6fbfdf36830952e8 | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQFarOnly_e7bb4f6b_Wrapped |
| c2d3fdeffa839418 | replace:compute | dc8040db023c5ff2 | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver2RPP_0c84ea88_Wrapped |
| a96bb7e19625fc8d | replace:compute | 8eb89f54a49fcbf8 | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver2RPPFarOnly_e7bb4f6b_Wrapped |
| ffd9788ba9fec033 | replace:compute | f9d436d77e220f3f | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled_bfd3b062_Wrapped |
| a41f0b553a07e79d | replace:compute | 8475309fd8526dfe | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver2RPP_TiledFarOnly_878e50eb_Wrapped |
| 9ad3577822ed8af2 | replace:compute | c3049e4208042e7f | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver4RPP_0c84ea88_Wrapped |
| 9701445db7a7e2f9 | replace:compute | c88cf77dfef1bfe2 | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver4RPPFarOnly_e7bb4f6b_Wrapped |
| 693d1d787d4a22eb | replace:compute | e11d3e414f4b6a6b | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver4RPP_Tiled_bfd3b062_Wrapped |
| 22f3f0f74693bff9 | replace:compute | 9817ee107f9a8cbe | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver4RPP_TiledFarOnly_878e50eb_Wrapped |
| d50c03da6d935d87 | replace:compute | abb338675d7bca31 | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver8RPP_0c84ea88_Wrapped |
| f656e96a62bb116b | replace:compute | 88fc84fe3643dec6 | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver8RPPFarOnly_e7bb4f6b_Wrapped |
| 7ec122fc9eedf367 | replace:compute | 9a3f5047a15d35db | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver8RPP_Tiled_bfd3b062_Wrapped |
| 221925bf9ed4e06e | replace:compute | 0a3d56b2a250ff0c | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_OneOver8RPP_TiledFarOnly_878e50eb_Wrapped |
| 1250dc0656b3c091 | replace:compute | 829515e749b6503e | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_Tiled_bfd3b062_Wrapped |
| 813783478ebb80e6 | replace:compute | 99cd92ef58f6455d | rtdirectionalshadows:CS_RTShadowTrace32TemporalHQ_TiledFarOnly_878e50eb_Wrapped |
| 0908c3a85098c08c | replace:compute | 70db422d899bf968 | scattering_transmittance_system:CS_CloudDensityField_3821bb39_Wrapped |
| 5b2ce592c3a5dd09 | rule:idle_lds_reads, rule:stripped_gone | 96bfdd096f583422 | scattering_transmittance_system:CS_DensityShadowMapMips_794dc819_Wrapped |
| b2711644ca5566cc | rule:whole | 10e43d15328f56e6 | scattering_transmittance_system:CS_Gather_77d4e34b_Wrapped |
| 7c1419b5888b6d38 | replace:compute | 8e59d132120c4db0 | scattering_transmittance_system:CS_Gather_Classified_4_255b235d_Wrapped |
| 136986812880cead | replace:compute, rule:whole | 6128837e61a40bbb | scattering_transmittance_system:CS_GatherDensityAreaForReadBack_a706e555_Wrapped |
| ce2378e5e8711aad | rule:whole | d7ad61fc1f613a64 | scattering_transmittance_system:CS_GatherDiffusion_1c21c47a_Wrapped |
| 6697dff15287e544 | replace:compute | e93df6716fe499af | scattering_transmittance_system:CS_GatherRaymarchedLocalLightsClassified16_0f05597d_Wrapped |
| 0903802745985664 | rule:whole | 8d545874cae734e4 | scattering_transmittance_system:CS_Gather_Reference_77d4e34b_Wrapped |
| a1bf269d5b19f025 | replace:compute, rule:stripped_gone | bece2cf66a55ad9d | scattering_transmittance_system:CS_SortRayTiles_663796eb_Wrapped |
| 8dd8d739047fe557 | rule:whole | fc788bafe4e1a25e | shader_binning_utils:CS_GenerateShaderBinOffsets_84edd24c_Wrapped |
| b1eb5db361c10621 | code(named), replace:compute | 7110fafa56190a0e | shadowmask:CS_DenoiseShadowMaskPoissonDisc_e4fc30f2_Wrapped |
| c07823591d4c66c0 | code(named), replace:compute | 77dce52af36c55b6 | shadowmask:CS_DenoiseShadowMaskPoissonDiscPacked_e4fc30f2_Wrapped |
| bc76c37f9fa3672b | rule:idle_lds_reads, rule:whole | 7e89f4add3601622 | shadowmask:CS_GenerateShadowMasks_13d14336_Wrapped |
| 0a5ecfee6b79e13b | rule:idle_lds_reads, rule:whole | 0c9f3d9ebbfdbfb6 | shadowmask:CS_GenerateShadowMasks_HairOnly_13d14336_Wrapped |
| 12b0005a30bc18a9 | rule:idle_lds_reads, rule:whole | 48f5bc83236988ca | shadowmask:CS_GenerateShadowMasks_Raytraced_59d8d235_Wrapped |
| 559d9f0184e15fe3 | replace:compute | f2c83cc9e85b470b | shadowmask:CS_TraceShadowRays_Checkerboard_c568be8a_Wrapped |
| 96ccb14ef981fd85 | code(named), replace:compute | cbb04d0e27b7b74e | shadowmask:CS_TraceShadowRays_Eighth_db2f6be8_Wrapped |
| 07c93bfb77fecebb | code(named), replace:compute | 046790106e7a5370 | shadowmask:CS_TraceShadowRays_Full_457a0336_Wrapped |
| dbdbf36298727135 | code(named), replace:compute | 2c86629170c80449 | shadowmask:CS_TraceShadowRays_FullAdaptive_ae7b9cf0_Wrapped |
| 4e816e1ef600ddcf | replace:compute | 254c3dafb314c07a | shadowmask:CS_TraceShadowRays_Fullres_f554d195_Wrapped |
| 002e93a6cc2aa355 | code(named), replace:compute | b0465c9ed9a1a4ab | shadowmask:CS_TraceShadowRays_Half_8988d8a5_Wrapped |
| 0e64f14fae060d04 | code(named), replace:compute | 58f73c1c628c8fbe | shadowmask:CS_TraceShadowRays_Quarter_2d98e5c6_Wrapped |
| e6ac855a4cddb16d | code(named) | b58d2d02f8a750d7 | shadowmask:CS_TraceShadowRays_ScreenSpaceOnlyCheckerboard_14ad9ab8_Wrapped |
| eb9a057a81d18c42 | code(named) | f0cf4e05d1c0c69d | shadowmask:CS_TraceShadowRays_ScreenSpaceOnlyFullRes_d4c65d34_Wrapped |
| ceb5eb68cd99cb07 | rule:counted_views | f85a2c1918c69d74 | ShallowWaterSim:CS_MinTimestepReduce_5447091c_Wrapped |
| 71883e40620a567a | rule:idle_lds_reads | 3971f541ddae2d81 | sr_denoising:CS_TemporalResolve2_Opaque_FrameStatistics_357e0818_Wrapped |
| b7953a05b189dfc1 | rule:whole | d3d87b4f166d29dd | sr_tracing:CS_DeferredFallbacksAlpha_SkyProbe_99ec4412_Wrapped |
| 9d1d228b02e56a96 | rule:stripped_gone | d523a49e481cda23 | sr_tracing:CS_GenerateRayBinOffsets_895d2139_Wrapped |
| dd411d22d78b3625 | rule:idle_lds_reads, rule:stripped_gone | 01de77a885c013f1 | sr_tracing:CS_GenerateRayBins_377fda37_Wrapped |
| 03e3e26783a5799b | rule:idle_lds_reads, rule:stripped_gone | ce0eee49f9f8fd49 | sr_tracing:CS_RayBudgeting_Cull_RayBinning_7e56ad0f_Wrapped |
| d2b169b82f67ec5b | rule:idle_lds_reads, rule:stripped_gone | 12349d67396ef15e | sr_tracing:CS_RayPrePass_Alpha_a80bdf75_Wrapped |
| 7168dd781ca7efb9 | rule:idle_lds_reads, rule:stripped_gone | 92747d830615d9a4 | sr_tracing:CS_RayPrePass_Opaque_SSR_a80bdf75_Wrapped |
| 0873f80dd84a3c5c | replace:compute | b999ee057cd4a480 | sr_tracing:CS_RaytraceShadows_Mixed_22f3acbc_Wrapped |
| 51ada146938b49a2 | replace:compute | 5443919da57d24fd | sr_tracing:CS_RaytraceShadows_Shared_9fc54f22_Wrapped |
| 41d9434155880e8a | replace:compute | 3af674742c912c95 | sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_ca043b62_Wrapped |
| 6d7fe7745ab9c6d8 | replace:compute | 0f82c70098f4c4df | sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar_ca043b62_Wrapped |
| 08e50a381bf0a55d | replace:compute | dfead47ca98a2025 | sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_507353b4_Wrapped |
| 8e5d070d8d4793ea | replace:compute | 3bcd4237acc7f032 | sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar_507353b4_Wrapped |
| 0fa0a1fcb90a8d21 | replace:compute | fb9cb39dee4f4d33 | sr_tracing:CS_RaytraceVBuffer_ShaderBinning_cc9d9f89_Wrapped |
| 381ef16494cc782d | replace:compute | e68ea90fe4be3c5b | sr_tracing:CS_RaytraceVBuffer_ShaderBinning_WithFar_cc9d9f89_Wrapped |
| 2cc4c197ee29e291 | rule:idle_lds_reads, rule:whole | 8bc3d5166331ad65 | sr_tracing:CS_Tiling_Generate_Opaque_fe0149af_Wrapped |
| 058b0f6379a8e312 | rule:stripped_gone | d9653f9c0ac4cb1b | terrain_virtual_texture:CS_ComputeFeedbackList_cd8aa16e_Wrapped |
| d3e5b737ea7cc150 | rule:whole | 993228c80de75c41 | tiled_lighting:CS_ClusterLightsWorldSpace_07a2af12_Wrapped |
| 55d2bce91ec9abcc | rule:whole | e7f24940ba138801 | tiled_lighting:CS_ClusterLightsWorldSpaceIntensityBased_07a2af12_Wrapped |
| f0c91b4d2578f5bf | replace:compute | 8a807bf7cf216f60 | tiled_lighting:CS_GenerateMaterialMasks_5305082e_Wrapped |
| bad01f53f53248e5 | rule:idle_lds_reads | 9c6a0916b376a83f | tiled_lighting:CS_MaterialTilesInitial_62659891_Wrapped |
| 11eeb27c2d15980d | table(container) | 61cbb9dfe27b873b | tiled_lighting:CS_PrescalarizeLightLoop_68be7063_Wrapped |
| 7dbc0571bb32c1b7 | table(dxil) | 61cbb9dfe27b873b | tiled_lighting:CS_PrescalarizeLightLoop_68be7063_Wrapped |
| 1cd9bc634417a981 | code(named) | 70b2acafa6820847 | TL_PS_PBR_MATERIAL_STANDARD_42ad1e50_Wrapped |
| 3b02415f67c6b0d8 | rule:own_barriers | d084e74f27697def | vfx_proj_decal_trail:CS_BuildProjDecalTrailProjectionBoxInstances_2342df81_Wrapped |
| 1d434307d981352a | rule:own_barriers | 5c08342c85dca01c | vfx_proj_decal_trail:CS_BuildProjDecalTrailVertexBufferFromNodes_f859fb73_Wrapped |
| 22338086ea4c5364 | code(named) | 207f9f0000cfb4b0 | vfx_proj_decal_trail:CS_DefragHeap_ComputeRelocations_9e6def81_Wrapped |
| 0e90505eff274aa4 | rule:stripped_gone | 0ec65b016eedd94c | vfx_proj_decal_vbuffer:CS_ProjDecalClassify_29b8afa1_Wrapped |
| 1f1fbd86759b3da2 | replace:compute, rule:stripped_gone | 8d6cc102e8ab7926 | vfx_proj_decal_vbuffer:CS_ProjDecalReduceClassification_Scalarized_98508564_Wrapped |
| b96880482a17f632 | replace:compute, rule:stripped_gone | 679f9d1bb02f1622 | vfx_proj_decal_vbuffer:CS_ProjDecalReduceClassification_Vectorized_98508564_Wrapped |
| e4a9f58e3acfcf7b | replace:compute, rule:whole | 05f9df04655dd2d4 | vfx_proj_decal_vbuffer:CS_ProjDecalResolve_Scalarized_466256e5_Wrapped |
| c4183d3cbee28e8e | replace:compute, rule:whole | 4a83c5f40b2f7365 | vfx_proj_decal_vbuffer:CS_ProjDecalResolve_Vectorized_466256e5_Wrapped |
| 6832a9da15c2e584 | rule:own_barriers | 74dc0f105d1f2848 | vfx_triangleClip:CS_CollectTriangles_cb481f38_Wrapped |
| 6b82bc7d22016cb5 | rule:own_barriers | 3e7600ef850250df | vfx_triangleClip:CS_CollectTriangles_Meshlets_cb481f38_Wrapped |
| 02384a60fda6f2d0 | code(named) | ff50dc44dd404070 | vfx_triangleClip:CS_DefragHeap_ComputeRelocations_9e6def81_Wrapped |
| e75ab410050ae3e0 | rule:stripped_gone | 92ceac99514cd58f | vfx_vegetation:CSVegetationPtFxOBBGpuSpawn_99d00c7f_Wrapped |
| 72c739b61097456d | replace:vertex | f0b73fcedf6001bd | VS_TiledLighting_6ab2dd90_Wrapped |
| 23f70fe3863757dc | replace:vertex | 18791ec686ba5c0d | VS_TiledLighting_9f8dbb34_Wrapped |
| 1d7b30217b395cd8 | replace:vertex | 2b58e71fe2b3d179 | VS_TiledLighting_fbbe4c3c_Wrapped |
| 25ebc92075b62822 | replace:vertex | 606e9beec814e224 | VS_TiledLighting_fdbb4ddc_Wrapped |
| e732a8b4bea4c0dd | replace:vertex | f119d3b2f4556be9 | VS_TileGridDefaultPass_b2bfd10d_Wrapped |
| 24abbd85477b8da6 | code(named) | 3310e46021bf3bd7 | VS_WaterResolveTiled_Variant_1cb4ed87_Wrapped |
| cbf9b65f2249ba96 | rule:idle_lds_reads | 050657f8367fbfc2 | water_micro_geom_renderer:CS_CullWaterPatchesUsingCalmingInfo_225903e1_Wrapped |
| cad2edef5ecea3ba | code(named) | a12291610aa64a42 | water_shading:CS_Transmission_ce7846c1_Wrapped |
| 6871d6e4b3ac9a10 | code(named), replace:compute | eafaa1e48defad03 | water_shading:CS_TransmissionVolumetrics_bd25dcd5_Wrapped |
| 1aa247ed3653b616 | code(named), replace:compute, rule:whole | 1104342644cb7aa0 | water_shading:CS_TransmissionVolumetrics_GenerateTiles_e21fc394_Wrapped |
| 926c46bab3b86bd6 | replace:compute | 6e6934e4595cadf6 | water_shading:CS_TransmissionVolumetricsSubmerged_bbfb2953_Wrapped |
| 5dc3b25986622949 | code(named), rule:idle_lds_reads, rule:stripped_gone | 9c1b9eba2ed60a8d | water_shading:CS_TransmissionVolumetrics_Tiled_ff333313_Wrapped |
| 6f225b641c5b0708 | code(named), rule:idle_lds_reads, rule:whole | 75e5d4a9ba704312 | water_shading:CS_TransmissionVolumetrics_Tiled_LocalLights_ff333313_Wrapped |
| a10179ab7eda0dc3 | code(named), replace:compute | 78a1547e5327a659 | water_shading:CS_TransmissionVolumetrics_VolumePortalsOnly_bd25dcd5_Wrapped |
| ecbdc68c0c21db6f | replace:compute | 9e0ba3338762b712 | water_underwater_mask:CS_ClassifyTilesOptimised_BoundsCheck_v2_ea3c29aa_Wrapped |
| d3c330847c597f3c | replace:compute | 71ac4449b5720960 | water_underwater_mask:CS_ClassifyTilesOptimised_v2_ea3c29aa_Wrapped |
| 07fb4c723c4241ed | replace:compute | ae8ac77f64352a23 | water_underwater_mask:CS_CombineFacingCountWithNearPlaneContribution_neither_39516af1_Wrapped |
| d72397c79be4bd1a | replace:compute | 5b7de5be15c3d232 | water_underwater_mask:CS_CombineFacingCountWithNearPlaneContribution_neither_BoundsCheck_39516af1_Wrapped |
| 7f61193d2c0e5f22 | rule:exchanged_adds | b3bb432f8a0102ab | weatherParticle:CS_BeginUpdate_f7374ac1_Wrapped |
| a25ed0e3d4d521ba | replace:compute | 70b63c708db59054 | WindNew:CS_ProjectionIteration_51f8fc6e_Wrapped |
