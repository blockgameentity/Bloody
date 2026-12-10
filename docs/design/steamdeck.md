# Steam Deck (RDNA2 Van Gogh, RADV) and what it means for the design

Status 2026-12-10. Scope was cut by the coordinator: the user has no Deck, so the target stays 300+ fps on the RTX 4090;
this note records what a RADV/APU port needs so designs do not close that door. Nothing here was run on a Deck. The
wave-64 archive shader gate was **not** re-run (heavy, out of scope); the historical figure stands (580 of 26,503 refused
at wave 64, mostly `GFX10 code`: VoxelizeGeneric 195, TrailmapDeformData 95).

## 1. What RADV exposes (Mesa main source, `src/amd/vulkan/radv_physical_device.c`, mirror raw files read 2026-12-10)

Van Gogh is GFX10.3 (RDNA2). Everything below is read from the driver source, not from a Deck's vulkaninfo (gpuinfo.org
could not be fetched; confirm with `vulkaninfo` on real hardware before relying on a row).

| need | RADV answer | source line / condition |
|---|---|---|
| default wave size | **wave64 for CS, PS, GE (VS/mesh/task), RT = 32 unless `RADV_PERFTEST=rt_wave64`** | `pdev->cs/ps/ge_wave_size = 64`; `cswave32/pswave32/gewave32` perftest flags opt into 32 |
| `subgroupSize` / range | reports 64; `minSubgroupSize` 32 (GFX10+), `maxSubgroupSize` 64 | `.subgroupSize = RADV_SUBGROUP_SIZE`, `.minSubgroupSize = gfx>=GFX10 ? 32 : 64` |
| `requiredSubgroupSize` stages | compute, fragment, task, mesh (GFX10+); `subgroupSizeControl = true` | `requiredSubgroupSizeStages` |
| `VK_EXT_mesh_shader` | yes if NGG, ACO (not LLVM), >= GFX10.3, compute queue, no `has_taskmesh_indirect0_bug`; `RADV_DEBUG=nomeshshader` kills it | `radv_taskmesh_enabled`. Van Gogh passes the generation test; the bug flag for it is unchecked |
| sparse | `sparseBinding`, `sparseResidencyBuffer`, `sparseResidencyAliased`, `residencyNonResidentStrict` all = `radv_sparse_enabled` = `info.has_sparse` (GFX7+, not Stoney/Carrizo/Kabini/Kaveri) and sparse VA >= 2 GiB | `radv_sparse_enabled`, `ac_gpu_info.c` |
| `VK_EXT_descriptor_buffer` | yes, unconditional | `.EXT_descriptor_buffer = true` |
| `VK_EXT_descriptor_heap` | exposed unless `RADV_DEBUG=noheap`; Mesa 26.1 merged it behind `RADV_EXPERIMENTAL=heap`, **26.2 on by default** (Phoronix, Mesa 26.2 notes). SteamOS ships an older Mesa: check version. `sparseDescriptorHeaps = false` | `.EXT_descriptor_heap`, `.sparseDescriptorHeaps = false` |
| `VK_EXT_external_memory_host` | yes iff kernel userptr (`info.has_userptr`, true on amdgpu bare metal) | `.EXT_external_memory_host = pdev->info.has_userptr` |
| `bufferDeviceAddress` + `CaptureReplay` | yes (`bufferDeviceAddressCaptureReplay = true`; the EXT variant false) | |
| `VK_EXT_graphics_pipeline_library` | yes with ACO, not LLVM, unless `RADV_DEBUG=nogpl` | |
| `shaderInt64`, `shaderInt16` | true; `shaderFloat16` = `radv_shader_fp16_enabled` (true on GFX10.3 with ACO) | |
| `VK_EXT_image_drm_format_modifier` | yes (AMD modifiers) | |
| `VK_KHR_ray_query` / `acceleration_structure` | yes: `has_image_bvh_intersect_ray` (GFX10.3 has it, hardware box/tri intersect), ACO only | `radv_enable_rt` |
| `maxMemoryAllocationSize` | 0xFFFFFFFC = **4 GiB - 4** (`RADV_MAX_MEMORY_ALLOCATION_SIZE`); our 256 MiB chunks fit, a single big import must be cut | `radv_constants.h` |
| memory heaps on an APU | no dedicated VRAM: total = GTT + visible VRAM, reported **2/3 as one DEVICE_LOCAL heap (types DEVICE_LOCAL and DEVICE_LOCAL\|HOST_VISIBLE, same heap) and 1/3 as GTT (HOST_VISIBLE\|COHERENT, with a cached variant)**; with drirc `enable_unified_heap_on_apu` one heap | `radv_physical_device_init_mem_types` |

Consequences:
- Our NVIDIA-side requirement of "wave32 host" inverts. With no override RADV runs our shaders at wave64 = the console's
  native lane count, so the cross-lane ops that currently need splitting at host wave 32 (`v_readlane` lane 63,
  half-wave ops, the three `CS_DefragHeap_ComputeRelocations` refusals) are native. `requiredSubgroupSize = 64` is
  available for CS/PS/mesh but is only needed to *guarantee* 64 (and for `cswave32` perftest users). The only stage where
  RADV may differ is VS without mesh (GE is 64 too). RT stages default to 32.
- Sparse windows (branch sparsewin) are viable: `sparseResidencyBuffer` + `residencyNonResidentStrict` present. Not
  measured: bind latency on amdgpu (VM_BIND is kernel-side, usually cheap), and the 64 KiB bind granularity is the same
  as on NVIDIA.
- Descriptor heap (branch descheap) needs Mesa >= 26.1 (26.2 default). Fallback = descriptor buffer, which is
  unconditional on RADV.
- Zero-copy import is available (userptr). On UMA the "import" is the same RAM the title uses, no PCIe at all; the
  `HOST_VISIBLE|DEVICE_LOCAL` type *is* RAM at LPDDR5 speed.
- Texture aliasing (**unproven, speculative**): RADV exposes `image_drm_format_modifier` with AMD modifiers, but those
  describe dma-buf imports/exports, not userptr (`external_memory_host` buffers cannot back an image through a modifier).
  Aliasing the title's own swizzled texture memory would need (a) proof that the console's `256B_D` / `4KB_S` layouts
  equal a GFX10.3 swizzle mode with the same pipe/bank xor for this chip (the console configs differ from Van Gogh's
  GB_ADDR_CONFIG), (b) an image created over memory we control with a matching modifier, which Vulkan does not allow
  from host memory. Treat as a research item with a CPU proof first (detile reference vs `ac_surface` address function);
  do not plan on it.

## 2. NVIDIA / discrete / wave32 assumptions in the tree (audit)

| where | assumption | change on RADV/UMA |
|---|---|---|
| `crates/victory-gpu/src/record.rs:191-205` | host max wave = device `subgroupSize` unless `VICTORY_HOST_MAX_WAVE` | already right: RADV reports 64. No change. |
| `crates/victory-harness/src/hot_shaders.rs:248`, `warm_auto.rs:382`, `victory-shaders/examples/sassq.rs:111` | warm/translate children forced to `VICTORY_HOST_MAX_WAVE=32` (and `VICTORY_HOST_WAVE=32`) | **must come from the device/vendor**, or warms on a Deck build wave-32 SPIR-V that is wrong at wave 64 (shader caches are keyed on it, so it is a miss, not a miscompile, but the warm is wasted). Make the harness query the target wave (flag `--host-wave`), default 32 only for vendor 0x10de. |
| `xtask shaders` | runs wave 32 then 64 | keep; gate at 64 is the Deck's gate. |
| `crates/victory-vulkan/src/subgroup.rs` `wave32_info` | asks `requiredSubgroupSize = 32` when the range allows it; currently **not called** by any pipeline creation. If it is wired later it must be off whenever the translator targets 64 (RADV range is 32..64, so it would say yes). | gate on translator host wave == 32. |
| `VICTORY_GUARD_INLINE` default `mesh` (Inline helpers) | workaround for an NVIDIA bug (DontInline helper calls return junk to host subgroups 1-3 of mesh workgroups). At wave 64 on RADV there are no extra subgroups per workgroup. | Make the default vendor-keyed: NVIDIA = `mesh`, others = off (DontInline). Smaller SPIR-V and ACO compile time; unproven on RADV (ACO inlines small functions itself, large helper calls become real calls). Needs a RADV A/B. |
| `device_heap.rs`, replay devmem (`crawl` branch), `blocks.rs::homes_images/is_large_bar` | "VRAM placement" cuts replay GPU time 41% on a discrete card (PCIe reads) | on UMA it is RAM-to-RAM copy plus doubled footprint. New `blocks::is_uma()` (this branch, tested) detects it; consumers should skip devmem and stay on imports. Not wired (no UMA consumer exists yet). |
| `staging/memory.rs`, `staging/mod.rs`, `features.rs:509` (host-image-copy off) | BAR1 accounting (NVIDIA charges BAR1 2x; ~26k textures ran it out), ReBAR type avoided | no BAR1 on AMD; the avoid-ReBAR rule is harmless on UMA (DEVICE_LOCAL\|HOST_VISIBLE is plain RAM). `VK_EXT_host_image_copy` may be fine on RADV (no BAR); then host copy beats a staging submit. Unmeasured. |
| `vram.rs`, `vram_proc.rs`, `gpu_strikes.rs` | VRAM guard via `nvidia-smi`; "another vendor: nothing to guard" | on UMA the guard must count against the shared 16 GB. Add a `/proc` or `VK_EXT_memory_budget` based guard. |
| `victory-vulkan/src/budget.rs` (`vram budget 20897 MiB`) | budget from memory heaps | on UMA the DEVICE_LOCAL heap is 2/3 of RAM *shared with the title*; budget must subtract the title's own PSS. |
| `device/ngx.rs`, `victory-gpu/src/ngx/*`, `low_latency2` | DLSS/Reflex only when vendor 0x10de and `libnvidia-ngx` present | already skipped for 0x1002. Upscaling on the Deck would be FSR (compute, we would write it), not NGX. |
| `cache.rs:434` test string, `sparse_window` doc "NVIDIA 595 accepts it" | test fixtures / measured behaviour | none, but re-validate sparse windows on RADV (not measured). |
| Windows fault code, `fault.rs`, Xid parsing in harness | Xid / `nvidia-smi` | RADV reports faults via dmesg `amdgpu` lines and `VK_KHR_device_fault`; the harness card-level detector needs an amdgpu equivalent (`GPU reset`, `ring timeout`). |
| pointer guard (`VICTORY_PTR_CHECK`, default on) | invented for NVIDIA faulting on unmapped addresses (Xid 31); ~6 dependent loads per access, ~19% compile, 22% of SASS | RDNA2 page-faults on unmapped VA too (amdgpu can be configured to continue with `amdgpu.vm_fault_stop`/ no-retry, default kills the context); the guard-free sparse-window design is therefore the real fix for both, and RADV does support it (section 1). On a 4-core Deck the guard's ALU cost matters more than on a 4090. |
| `VICTORY_LANE_EXACT`, split plans for wave64 computes | exist only because the host is wave 32 | at host wave 64 these paths are bypassed by construction (`host_max_wave == 64`). |

## 3. Wave-64 translator state

Not re-run. Known: 580 of 26,503 containers refused at wave 64 before the `Operands` spill fix and the 2026-12-09/10
merges; 661 of 26,599 at the last `--strict` gate (host wave 64 refusals: computed barycentrics 207, no program 195,
address-from-SGPR 73+52, computed-VGPR descriptor 38, no DXIL 29, phi address 28, waterfall 15, partly-joined 8, LDS outside
compute 5, `s_setpc_b64` 5; see the "translator ops merge" row of AGENTS.md). At wave 64 the three
lane-63 `v_readlane` refusals disappear by construction. Command for the GPU/CPU runner when wanted:
`HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19 scripts/shell cargo xtask shaders --strict --wave 64 --jobs 8`
(only with >= 10 GB available).

## 4. Feasibility, with numbers

Hardware (public specs; arithmetic ours):

| | Xbox Series X | Steam Deck (Van Gogh) | ratio |
|---|---|---|---|
| GPU | 52 CU @ 1.825 GHz = 12.15 TFLOPS FP32 | 8 CU @ up to 1.6 GHz = 1.64 TFLOPS | 7.4x |
| memory BW | 560 GB/s (10 GB) / 336 GB/s (6 GB) | 88 GB/s LPDDR5-5500, shared with CPU | 6.4x (3.8x vs slow pool) |
| CPU | 8 Zen2 @ 3.6-3.8 GHz | 4 Zen2 (8 threads) @ 2.4-3.5 GHz | ~2.3x throughput, ~1.3x per thread |
| RAM | 16 GB (about 13.5 GB to games) | 16 GB total incl. OS and our process; 1 GB carve-out, rest GTT | |
| pixels | 4K 8.29 MP | 1280x800 = 1.02 MP (8.1x fewer), 720p 0.92 MP, 540p 0.49 MP | |

GPU: a 7.4x compute deficit is about the 8.1x pixel reduction of native 800p, so 800p at the console's 30 fps cost would
be roughly 30 fps at equal efficiency; **60 fps needs ~2x more**: internal 540p (0.49 MP, 16.9x fewer than 4K) plus an
FSR-class upscale (about 1 ms at 800p on this class) and the title's lowest settings (shadows, volumetrics, RT off:
our DXR path is already skipped). This presumes the console title runs 4K at 30; the real console frame cost is unknown to
us. Our own overhead is GPU-side too: translated shaders were ~1.6 fps at 340 ms GPU/frame on the 4090 before the recent
work, an RDNA-ISA-to-SPIR-V-to-ACO round trip should not be slower than the console's native RDNA code per instruction on
the same ISA family, so ACO on Van Gogh is the *best* case for us (same architecture, wave64), and the guard (up to
19% compile, 22% of SASS) is the largest avoidable tax. Bandwidth: all title buffers read through the guard from 88 GB/s
shared memory; no PCIe, no VRAM copy, no duplicate texture copies is mandatory (see RAM).

CPU: the title's own frame cost is the hard blocker. It was tuned for 8 cores at ~3.7 GHz and 4 of them (one reserved
for the OS) leave 2.3x less throughput. Our overhead on top, today on a 14700K: the record thread, stamping (7 ms per placed
texture in release), descriptor publishes (up to 2.4 s), pipeline compile on workers (ACO is fast, but 4 cores), the
HLE layer and the DirectStorage decode pool (zlib/GDeflate on CPU; the Deck has no GPU decompression path in our design).
Per-frame budget at 60 fps is 16.7 ms across at most 4 cores = 67 core-ms; our share must be < 15%, i.e. ~10 ms
core-time per frame including recording, the render thread, and stamps. Unmeasured: we have no per-thread CPU ms/frame
number for the world (the world is GPU-bound at 1.6 fps today). That measurement (`perf`/`--cpu` hotpath on a world frame
at 300 fps target) is the first thing to do for either target.

RAM: world load on this machine reaches **16.4 GB PSS** (litworld `lw-on/report.txt`, peak at stop; stopped by a ceiling,
not by completion; RSS 23.1 GB, VRAM 8.9 GB). Breakdown at t=40 s (PSS 15.3 GB): xmem memfd 4.3+1.2+0.4 = 6.0 GB (title's
XMemVirtualAlloc pages; ours to keep), title/other anon 2.4 GB + cached.anon 1.6 + wc.anon 1.4 (mostly title heaps and our
write-combined/cached mappings), mimalloc (our Rust heap) 2.5 GB, file-backed 1.0 GB (shaders.rpf containers, pipeline cache),
glibc heap 0.3 GB. Our share is mimalloc + part of anon/file: about 4-5 GB, the title's about 10-11 GB. On the Deck the
title alone would nearly fill the 16 GB budget minus the OS and the GPU's own use of the same RAM (textures are in the
same memory, VRAM 8.9 GB here moves *into* it). So **RAM is the second hard blocker**: 16 GB total with ~2 GB for
SteamOS, textures (8.9 GB VRAM today) and title heaps (10 GB) already exceed that. Required: texture pool reduced by the
title's own streaming settings (the title streams; our rule is not to cripple live pools, so the lever is the title's
texture quality setting, plus zram swap), no duplicate texture copies (UMA import, no staging copy), our mimalloc
2.5 GB cut (shader caches, SPIR-V, translation arenas, `.zst` caches) to < 1 GB.

Verdict: 60 fps on a Deck is **not feasible with the current design and unlikely with any**: the CPU (title's own cost on
4 cores) and RAM (16 GB shared vs ~19 GB of title + textures today) both fail by roughly 2x before any GPU work, and the
GPU needs about 540p plus upscale on top. 30 fps at 540-720p with low settings is the plausible ceiling to aim at if the
user ever has hardware. For the 4090 target, the design-level consequences that also help a future Deck port are:
guard-free sparse windows, vendor-neutral wave handling (device-derived host wave in warms), UMA-aware placement, and
measuring CPU ms/frame per thread.

## Switches / code in this branch
- `victory_vulkan::blocks::is_uma` (+ test `blocks_tests::uma_means_every_device_local_type_shares_a_heap_with_a_visible_one`):
  detection only, unwired.

## Commands for the GPU runner (nothing needed for this note)
- On a RADV host (when one exists): `vulkaninfo --summary`, then `vulkaninfo | rg -i
  "subgroup|meshShader|sparseResidency|descriptor_heap|external_memory_host|memoryHeap"`.
- CPU-only, any host: `HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19 scripts/shell cargo xtask shaders --strict --wave 64 --jobs 8`.

## Sources
- Mesa RADV source: `src/amd/vulkan/radv_physical_device.c`, `radv_constants.h`, `src/amd/common/ac_gpu_info.c`
  (https://github.com/chaotic-cx/mesa-mirror, a mirror of https://gitlab.freedesktop.org/mesa/mesa; read at main, 2026-12-10).
- https://docs.mesa3d.org/drivers/radv.html
- Descriptor heap in RADV: https://phoronix.com/news/radv-merges-descriptor-heap ,
  https://phoronix.com/news/RADV-Descriptor-Heap-Default , https://docs.mesa3d.org/relnotes/26.2.0
- Hardware figures (Series X 12.15 TF / 560-336 GB/s / 8x Zen2 3.8 GHz; Deck 8 CU 1.6 GHz, 88 GB/s LPDDR5, 4x Zen2) are
  public spec-sheet values from memory, not re-fetched here.
- Our numbers: `.claude/worktrees/litworld/target/loop/lw-on/report.txt`; AGENTS.md rows cited in the text.
