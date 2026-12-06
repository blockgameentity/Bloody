# PLAN: Unified Architecture, Bring-Up & Optimization Roadmap (Vulkan 1.4)

Status: **Revision 9, 2026-12-06** (100% `shaders.rpf` translation `26,503/26,503`, O16 Mesh GPL, O10 binary-search `ptr_check`, O17 `heap_roots`, P5(b) GPU detile, O9 post-dominator fix, O5 hugepages, O6 punch-hole/shader-byte drop, O11 barrier coalescing — all ON by default with opt-out switches).

This document is the single roadmap for **Bloody**:
- **Part I (Bring-Up & Core Architecture — P1–P12, R3–R8):** Remaining work to reach visually complete, stable 3D world gameplay on Vulkan 1.4 with bounded RAM/VRAM and full fallback parity.
- **Part II (Deep System Optimizations — O0–O15):** Next-order-of-magnitude optimizations across Host Memory/VMAs, VRAM/Bandwidth, Host CPU/Threading, Disk/Asset I/O, GPU/Shader IR, and Frame Pacing.

---

## 1. Completed Milestones (Summary)

The following foundation work is landed, tested, and verified on the RTX 4090 (driver 620.73.04, Vulkan 1.4, i7-14700K, 31 GiB RAM):

- **GPU Safety & Fault Tooling (P0, R0):** `VK_KHR_device_fault` (EXT fallback), per-boot `gpu-check` / `scripts/gpu` lock, counters in `report.json`, and device gates **G1** (placed ReBAR), **G2** (`memoryUnmapReserve`), **G4** (`VK_EXT_descriptor_heap`), **G5** (BC block-texel views), **G6** (shared-memfd imports) all **PASS**. (**G3** dma-buf alias of ReBAR is permanently refused — it faulted the card; aliased physical pages stay RAM-homed.)
- **BAR1 & Image Memory (P4, P5a, P5b-staging):** 256 MiB image-block suballocation, lazy texture creation with valid stamped addresses, and staging-ring uploads (`vkCmdCopyBufferToImage`, eliminating BAR1 exhaustion and `hostImageCopy`).
- **World-Load Stability & Descriptor/Submit Fixes:**
  - Dynamic command-buffer ring growth (initial 64, grows on demand — 0 dropped `>16`-list submissions).
  - Set 1 `SAMPLED_COUNT` raised to `262,144` (eliminating 32k ring wrap).
  - `VICTORY_PTR_CHECK` end-to-end with dirty-flush before submit (0 Xids, 0 refusals in loading).
  - Per-list `roots::Tables`, serialized `heap_roots` publish, TOCTOU descriptor re-checks, and removal of redundant `slot_readable()` in `stamp_slot_with` (eliminating the `+0x23cf683` hang watchdog — release soaks survive 120+ s with 0 crashes/Xids/VUIDs).
  - HLE fixes: `DStorageFile` vtable, `XMemMapPhysicalPagesScatter` zero-page cleanup, WinHTTP owned callbacks, fake online token, console MXCSR FP state, `parking_lot` sweep, `VICTORY_ARENA_MAX`.
- **Shader Translator & Vulkan Rendering:**
  - `Operands` spill fix, connected-component structurizer `Bools::meet`, `ptr_check` `DONT_INLINE` helpers (`CS_Tree_BatchCull` 2.12 MB → 1.13 MB, 0 `OpUDiv`, 2 `OpLoopMerge`), barycentrics, `StorageImageWriteWithoutFormat` + full `image_store` variants (`dmask`, `d16`, `_mip`/`_pck`, 1D/2D/3D).
  - Linux `ExecuteIndirect` (`Draw`, `DrawIndexed`, `Dispatch`, `DispatchSingle`, `DispatchMesh`, counted and uncounted).
  - `VK_EXT_mesh_shader` device/pipeline/command support + `Stage::Mesh` SPIR-V (`SPV_EXT_mesh_shader`) + `DispatchMesh` / `DispatchMeshX`, with deadlock-free uniform `mesh_sync_step` barriers/`OpSetMeshOutputsEXT`, `s_barrier`/`s_sendmsg` block splitting, `Stage::Mesh` Workgroup LDS, and `CommandBuffer::can_draw_mesh()` pipeline-type guard (0 Xids, 0 VUIDs in 150 s live 3D world soak `world-rel-15`).
  - Dynamic `s_setpc_b64` + runtime `REGISTER` descriptor fallback + loop-carried register-phi tracking: **100.000% of `shaders.rpf` (`26,503 / 26,503`, `0` refusals)** translate and pass `spirv-val`.
  - **O16 Mesh GPL** (`VK_EXT_graphics_pipeline_library` 3-part `[pre-raster mesh, fragment, output]` — cut compile time 6.5× `322.7 s → 49.7 s`, `< 45 µs` fast links).
  - **O10 branchless binary-search `ptr_check_admits`** (`MAX_ENTRIES=256`, ≤9 steps vs 256), `Stage::Mesh` `2048` step budget, and **O9 immediate post-dominator fix** (`size > best` in `structure.rs`, verified `26,503/26,503` `spirv-val`-clean).
  - **P5(b) GPU Texture Detile** (ON by default, `VICTORY_TEX_GPU_DETILE=0` off): `victory-spirv` compute shaders (`R32G32_UINT` / `R32G32B32A32_UINT`), `BLOCK_TEXEL_VIEW_COMPATIBLE | MUTABLE_FORMAT | EXTENDED_USAGE` images, BDA-covered P3 reads + cached pattern tables, async timeline-tracked compute dispatch in `victory-vulkan::detile`, automatic CPU fallback.
  - **O17 `heap_roots` throttled bounded scan** (ON by default, `VICTORY_HEAP_SCAN_FAST=0` off), **O11 adjacent barrier coalescing** in `Stream` (ON by default, `VICTORY_BARRIER_COALESCE=0` off), **O5 `MADV_HUGEPAGE`** on `>= 2 MiB` mappings (ON by default, `VICTORY_HUGEPAGES=0` off), **O6 `FALLOC_FL_PUNCH_HOLE`** on freed `memfd` pages + **`VICTORY_DROP_SHADER_BYTES`** on cached GPL `Part`s (both ON by default), and **P3 dynamic RAM-scaled import cap** (`16 GiB` on 32 GiB RAM).
  - **P1 Descriptor Heap Emitter** (`VICTORY_DESC_HEAP=1` opt-in until Vulkan heap bind side is wired).
- **Load-Time & Threading Fixes (2026-12-06, cut world entry ~120–174 s → ~55–90 s):**
  - `stamp_slot` settled empty/non-record slots as `Stamp::Done` (62.6× fewer calls: `231.8M → 3.70M`; `publish` p99 `851 µs → 131 µs`).
  - `Target.image` wrapped in `Arc<Image>`; CPU detile & `upload_levels` moved outside `TARGETS.lock()`.
  - DirectStorage thread-local `DST_SCRATCH` + `write_pages` (eliminating 200k+ per-read `mmap`/`munmap` TLB shootdowns: `read_ms 101.6 s → 25.1 s`, `decode_ms 39.3 s → 20.1 s`), plus **O7 batch `pread` coalescing** (`VICTORY_DSTORAGE_COALESCE=0` off switch).
  - **O5 scatter VMA coalescing** in `XMemMapPhysicalPagesScatter` and contiguous run coalescing in `write_physical`.
  - Dynamic `available_parallelism()` worker scaling for `tex-make` (`(cores/3).clamp(3, 8)`) and `Lane::Graphics` (`(cores/2).clamp(2, 12)`), plus `submit_front` for single-RT post/present passes.
- **Tooling & Conformance (R1, R2, R5-CPU, R6-CPU, P11.1):** Frame-exact virtual clock (`--frame-step`), `victory shader-names` (R2), R3/R4 CPU-side dump/range reductions, `victory-isa-ref` differential oracle (R5), BC6H 14-mode decoder + sampler/depth/format conformance tables (R6), `VK_KHR_pipeline_binary` export/publish (P11.1), and P1 Vulkan descriptor-heap device plumbing (`desc_heap/` + `heap_chain.rs`).

---

## 2. Architecture Principles & Older-GPU Fallback Contract (§2.1)

1. **Capabilities, never vendor names:** Every fast path checks `victory_vulkan::device::Caps`. ReBAR = `DEVICE_LOCAL | HOST_VISIBLE` heap ≥ 90% of largest device-local heap (a 256 MiB BAR on Pascal is never treated as ReBAR).
2. **Every fast path has a working fallback**, tested on this machine via `VICTORY_CAPS_MASK=<feature,...>` or `=pascal` (shown in `victory-soak`'s `overrides` banner).
3. **Every new path has an explicit env off-switch** shown in `overrides`.
4. **Zero-copy where console semantics allow; GPU-side copies everywhere else:**
   - Write-combined / uncached title memory (`0x400`/`0x200`) → ReBAR VRAM via `VK_EXT_map_memory_placed` (fallback: RAM + P3 imports).
   - Cached / aliased title memory → RAM `memfd` + P3 256 MiB chunk host-pointer imports.
   - Derived textures & render targets → suballocated VRAM (P4), detiled on GPU (P5).

| Phase | Fast Path Requires | Fallback (No Feature) |
|---|---|---|
| P1 Descriptor heap | `VK_EXT_descriptor_heap` | Descriptor buffer + stamping (or core 1.2 descriptor indexing) |
| P2 WC in VRAM | ReBAR + `VK_EXT_map_memory_placed` (`memoryUnmapReserve`) | RAM-homed + P3 chunk imports |
| P3 Chunk imports | `VK_EXT_external_memory_host` | Per-mapping imports / staging copies |
| P4 Image blocks | `maintenance4` (sizing) | Create-then-query; allocator is portable |
| P5 GPU detile | Compute + BDA + `BLOCK_TEXEL_VIEW_COMPATIBLE` | Compute into `R32G32B32A32_UINT` + `vkCmdCopyImage` → else CPU detile + staging |
| P6 Sparse textures | `sparseResidencyImage2D` | Dense image at lower mip within budget |
| P7 GPU decompress | `VK_EXT/NV_memory_decompression` (GDeflate) | GPU BCPack compute shader + CPU zlib |
| P11 Pipeline binaries | `VK_KHR_pipeline_binary` | Standard `VkPipelineCache` |
| P12 Mesh / Barycentrics | `VK_EXT_mesh_shader`, `fragmentShaderBarycentric` | Refuse unsupported pipelines cleanly |
| O11 Local read | `VK_KHR_dynamic_rendering_local_read` | Separate dynamic render passes |
| O12 Async queues | Dedicated compute / transfer queue families | Alias all logical queues to Graphics Family 0 |
| O14 Min-LOD clamp | `VK_EXT_image_view_min_lod` | Smaller tail `VkImage` + descriptor swap on promotion |

---

## 3. Master Dependency Graph

```
[Part I: Core Bring-Up & Memory Homes]
  P1 Translator (heap-indexed SPIR-V) ──────────┐
  P3 Physical-chunk imports (default + tuned) ──┼─► P5(b) GPU Detile & P5(c) Residency Feedback
  P2 WC title memory in VRAM (ReBAR placed) ────┘    ├─► P6 VRAM Budget & Sparse Huge Textures
                                                     ├─► P7 DirectStorage on GPU (BCPack compute)
                                                     ├─► P9 GPU Texture Write-Back (retile)
                                                     └─► P11.2 Native-Layout Texture Cache
  R3/R4 Device Readback Wiring · R5 Device Op Fuzzing · R7 Wave64/RT Device Verification · R8 Breadcrumbs

[Part II: Deep System Optimizations (O0–O15)]
  O0 Telemetry (GPU Timestamps, Perfetto Trace, PMU/VMA Counters)
   ├─► [CPU]  O1 Zero-Alloc Arena Recording & Lock-Free Hot Tables ──► O2 Direct MT Secondary CmdBufs
   ├─► [CPU]  O3 P-Core/E-Core Pinning & HLE Fast-Path Thunks · O4 AVX2 NT-Stores & PGO+BOLT
   ├─► [RAM]  O5 2 MiB Hugepages & Scatter VMA Coalescing ──► O6 Allocator Trim & memfd Punch-Hole
   ├─► [DISK] O7 io_uring O_DIRECT Coalescing & RPF Prefetch · O8 Single-File mmap'd Zstd Packfile
   ├─► [GPU]  O9 Irreducible CFG Structurizer & SSA mem2reg ──► O10 Uniformity & Ptr-Guard Elision
   ├─► [GPU]  O11 Barrier Coalescing & Local Read ──► O12 Dedicated Async Compute & DMA Queues
   ├─► [VRAM] O13 Transient RT Aliasing & DCC Preservation · O14 Mip-Clamped Residency & Block Defrag
   └─► [LAT]  O15 Low-Latency Frame Pacing (present_wait / present_id / low_latency2)
```

---

## Part I: Remaining Bring-Up & Core Architecture (P1–P12, R3–R8)

### P1. Descriptor Heap Translator (`VICTORY_DESC_HEAP`)
- **Done:** Vulkan mirror heap (32 MiB, 1,045,552 × 32 B slots — title high-water is 341,410, so 1:1 mirror with no remap table), per-pass binds (`11,574` verified on card), `VK_KHR_shader_untyped_pointers`, `victory-spirv` opcodes + `heap_chain.rs`.
- **Remaining:**
  - Wire `heap_chain.rs` into `victory-spirv-emit` for heap-indexed loads (`[s8:s9] + idx<<5`) so shaders index the Vulkan descriptor heap directly instead of reading stamped Set 1 slots.
  - Keep title heap bytes intact in title memory for shaders that read raw T#/V# fields as data; only the sampling/buffer-load path uses the Vulkan heap.
  - Add a `spirv-val` validating test for a builder-made heap module (modeled on `victory-spirv`'s `build_trivial_compute`).
  - Measure: publish time (ms → µs), 0 job threads in our frames, pixel-identical legal screen, 0 Xids over ≥ 8 runs.

### P2. Write-Combined Title Memory in VRAM (`VICTORY_WC_IN_VRAM`)
- **Prerequisite:** P1 + P5(b) must first eliminate our CPU reads of WC memory (BAR reads are 52 MB/s vs 5.8–10.7 GB/s writes, measured in G1).
- **Design:**
  - `XMemVirtualAlloc` / `XMemAllocatePhysicalPages` with `0x400`/`0x200`: reserve VA `< 2^40`, allocate type-4 ReBAR 256 MiB blocks (`VK_EXT_zero_initialize_device_memory`), map via `vkMapMemory2` + `VkMemoryMapPlacedInfoEXT` (`memoryUnmapReserve` on teardown).
  - Aliased WC physical pages (since G3 failed): migrate to RAM-home (`memfd` + P3 import) on second mapping.
  - High priority via `VK_EXT_memory_priority`; `VK_EXT_pageable_device_local_memory` prevents OOM hard failures.

### P3. Physical-Chunk Imports for Cached/Aliased Memory (`VICTORY_PHYS_IMPORT`)
- **Remaining:** Tune 256 MiB private-view `memfd` chunk imports to replace remaining per-mapping `import_at` calls (~8.4k → tens), keeping `maps.rs` only for non-XMem ranges.

### P5(b) & P5(c). GPU Detile & Residency Feedback (`VICTORY_TEX_GPU_DETILE`)
- **P5(b) GPU Detile:**
  - Batched compute shader reading tiled bytes directly from title device address (VRAM under P2, P3 chunk otherwise) and writing all mips directly into the final BC image via `R32G32B32A32_UINT` / `R32G32_UINT` block-texel storage views (G5), using `victory_formats::block_view`.
  - Byte-exact device test against CPU `linear_mip0` per tiling mode (`4KB_S`, `64KB_*`, `256B_D`) and format class.
- **P5(c) Residency Feedback:**
  - 152 KiB residency bitmap (1 bit per heap index): heap-indexed texture samples test the resident bit and `OpAtomicOr` into a per-frame "wanted" bitmap on miss.
  - Worker `tex-make-N` drains "wanted" after frame timeline completion, runs P5(b) GPU detile on the upload queue, and publishes the real descriptor into P1's heap.

### P6. VRAM Budget, Eviction & Sparse Huge Textures (`VICTORY_VRAM_BUDGET_MB`, `VICTORY_TEX_SPARSE`)
- Poll `VK_EXT_memory_budget` once per frame on a worker; evict least-recently-wanted textures back to stand-in when over budget (source bytes remain in title memory for re-detile).
- For huge atlases (`> 32 MiB`, e.g. `5808x5808` BC1), use `SPARSE_RESIDENCY` 64 KiB tiles + `OpImageSparseSample*` + `vkQueueBindSparse`.

### P7. DirectStorage on GPU (`VICTORY_DSTORAGE_GPU`)
- Port `victory_formats::bcpack` to a compute shader reading from a pinned staging ring and writing BC blocks straight into destination device addresses (byte-exact vs CPU decoder).
- Record `(file, offset, size, format) -> dest` provenance for P5 staleness and P11.2 native texture caching.

### P8. Drop Duplicate Tiled Bytes (Conditional — Only if VRAM Binds)
- If P6 shows VRAM pressure on 24 GiB, back provenance-tracked read-only texture ranges with sparse buffers and unbind pages after P5 detiles them.

### P9. GPU Texture Write-Back (Correctness)
- Wire block-texel view / GPU copy for compressor `R32G32B32A32_UINT` UAV → BC7 `CopyTextureRegion`, plus on-demand GPU retile back to title memory when the title reads a GPU-written texture by CPU address. Unblocks `VICTORY_COPY_MEMORY`.

### P11.2–P11.4. Native Texture Cache, GDeflate & Warm Lists
- **P11.2:** Cache driver-tiled texture bytes (`VK_HOST_IMAGE_COPY_MEMCPY` keyed by `optimalTilingLayoutUUID` + provenance) for zero-detile subsequent boots.
- **P11.3 (optional):** Offline zlib → GDeflate transcode cache if zlib CPU dominates (`VK_EXT_memory_decompression`).
- **P11.4:** Record first-N-seconds wanted texture list and pre-warm on next boot.

### R3–R8. Remaining Diagnostics & Conformance
- **R3/R4 Device Readback:** Wire `Texels` readback into `frame_dump::dump` for `--pass-dump <frame>` (per-pass PNG/EXR + `index.html`) and `VICTORY_RANGE_PROBE=1` (per-pass GPU min/max/NaN/Inf compute reduction).
- **R5 Device Op Fuzzing & Whole-Shader Replay:** Run `victory-isa-ref` edge corpus against emitted SPIR-V compute shaders on the 4090 (`scripts/gpu`) to verify bit-exact / ULP-bounded accuracy for lighting/post ops (`v_cubema*`, `v_*_f16`, `v_pk_*`, `v_mad_mix*`, `v_cvt_pk*`, `v_frexp`/`ldexp`).
- **R7 Wave64 & Ray Tracing:** Verify 64-lane LDS atomics and wave64 cross-lane ops on 32-wide NVIDIA subgroups; verify `image_bvh(64)_intersect_ray` operand map and remaining RT shader refusals (`buffer_load_format_x`, `s_and_saveexec_*`, `v_bfrev_b32`, `v_add_lshl_u32`, `s_mulk_i32`), then wire `VICTORY_BVH_RAY_QUERY` to `VK_KHR_ray_query`.
- **R8 GPU-AV & Breadcrumbs:** Add `--gpu-av` soak flag and `VK_AMD_buffer_marker` / `VK_NV_device_diagnostic_checkpoints` per-pass breadcrumbs so any `GPU TIMELINE FROZEN` names the exact hung dispatch.

---

## Part II: Deep System Optimizations (O0–O15)

Targets the **next order of magnitude** across all five bottlenecks once Part I is stable:

| Subsystem | Early Baseline (`world-rel-3..6`) | Current (`world-rel-15`, 2026-12-06) | Expected After Part I (P1–P12) | Expected After Part I + Part II (O0–O17) |
|---|---|---|---|---|
| **Load Time (→ 3D World)** | ~120–174 s (plus `stamp_slot` / `TARGETS` stalls) | **~55–92 s** (cold mesh compile adds ~60–120 s) | **~20–30 s** (P1 heap + P5 GPU detile + P7 GPU BCPack) | **~8–14 s** (O7 `io_uring` `O_DIRECT` + O8 mmap packfile + O16 Mesh GPL) |
| **RAM / VMAs** | 21–27 GiB RSS, **26.5k–28k VMAs**, `other.anon` 5.5 GiB | 27.1 GiB peak RSS, 24.2k VMAs | ~16–19 GiB RSS (P2 WC in VRAM, fewer CPU copies) | **~10–13 GiB RSS** (`< 1.0 GiB` host overhead; `< 2,000` VMAs; 2 MiB hugepages) |
| **VRAM** | 15–16 GiB peak; 46.8k images (`10.2 GiB` mip 0); unaliased RTs | 15.4 GiB peak; 36.1k images (`11.6 GiB` mip 0) | ~11–13 GiB (P6 budget + sparse huge atlases, P8) | **~6–9 GiB** (`-40–60%` RT VRAM via O13 aliasing; `-40–65%` tex VRAM via O14 mip residency; DCC active) |
| **Host CPU / Publish** | 638–835 s CPU; `publish` max 12 s (`231.8M` `stamp_slot`); `texture` 348 s | `publish` p99 **122 µs** (`4.3M` `stamp_slot`), `heap_scan` **11.7 GiB** (`73.9 s`), `texture` **304 s** | `< 3` host cores (`publish` ~0 via P1; `detile` ~0 via P5) | **`< 1.5` host cores** (O1 arena + O2 direct 5-core secondary cmdbufs + O3 E-core pinning/fast thunks + O17) |
| **Disk / I/O** | **102,400 reads** (~30 KiB avg), `read_ms` 101.6 s, `write_ms` 108.6 s | `read_ms` **25.1 s**, `decode_ms` **20.1 s** (coalesced `pread` + `DST_SCRATCH`) | `read_ms` ~15 s, `decode_ms` **< 2 s** (P7 GPU BCPack + P11.2 native tex cache) | **`< 8,000` reads**, `read_ms` **< 4 s**, zero page-cache bloat (O7 `io_uring` `O_DIRECT` + O8 packfile) |
| **Pipeline Compile** | Cold full-world ~5+ min; mesh pipelines refused | **322.7 s** total (slowest **43.0 s**; `Stage::Mesh` skips GPL) | ~120 s cold / **< 2 s** warm (P11.1 `VK_KHR_pipeline_binary`) | **< 15 s cold / < 0.5 s warm** (O16 Mesh GPL `< 100 µs` fast-link + O9 structurizer removes `OpSwitch`) |
| **GPU / Frame Time** | `CS_Tree_BatchCull` 1.13 MB (`658`-case `OpSwitch`); 525 barriers/frame; 1 queue | 4.1–270 pass opens, 4.1–1073 barriers/frame; 0 Xids/VUIDs | ~15–25 ms (all 3D geometry + shadows + post via P1/P5/P12) | **`< 8–12 ms` p99** at 4K/1440p (`dt` p99/p50 `< 1.15`; O9/O10 clean SPIR-V + O11 local read + O12 async queues + O15 pacing) |

### O0. Deep Telemetry & Profiling Foundation
- **O0.1 GPU Timestamps (`VICTORY_GPU_TIMESTAMPS=1`):** Per-submission `VkQueryPool` ring (`QUERY_TYPE_TIMESTAMP`, 2048 slots) at pass/dispatch/detile/submit boundaries → top-20 GPU passes by total/p99 ms in `report.json`.
- **O0.2 Perfetto Trace Export (`VICTORY_TRACE_EXPORT=<path>`):** Lock-free thread-local ring flushed to `<out>/trace.json.gz` covering guest submit, Vulkan record/submit, async compile, GPU detile, DirectStorage, and virtual GPU pass tracks.
- **O0.3 Kernel Memory & PMU Counters:** Sample `/proc/<pid>/status` (`VmPTE`, `VmPMD`, `VmSwap`, context switches), VMA count, `AnonHugePages`, and optional `perf_event_open` (dTLB/LLC misses) in `victory-soak --diff`.

### O1. Zero-Alloc Arena Recording & Lock-Free Hot Tables (`VICTORY_LIST_ARENA`, `VICTORY_LOCKFREE_TABLES`)
- Replace per-list `Vec<Command>` + sub-slices with a resettable 256 KiB slab bump arena per `CommandList` (`Reset` in O(1), zero `malloc`/`free` during recording).
- Replace mutex-locked `HashMap`s on hot read paths (`pipeline::lookup`, `target::view`, `resource::buffer_at`) with `arc-swap` RCU snapshots or 64-shard cache-line-aligned `RwLock<FxHashMap>`, plus a 4-entry direct-mapped thread-local cache per `List`.
- Compact `stream::Command` to `<= 32–48` bytes (arena-box bulky rare variants).

### O2. Direct Multi-Threaded Vulkan Secondary Command Buffers (`VICTORY_DIRECT_RECORD`)
- Give each `ID3D12GraphicsCommandList` a `VK_COMMAND_BUFFER_LEVEL_SECONDARY` buffer from a `VkCommandPool` owned by its `ID3D12CommandAllocator`.
- Record draws, binds, push data, and dispatches **directly on the 5 guest Subrender threads** when pass/pipeline state is known; fall back to `Stream` replay only for deferred/unbuilt pipelines.
- Submit thread shrinks to cross-list barriers + `vkCmdExecuteCommands` — O(N lists) instead of O(10,000 draws).

### O3. Core-Topology Pinning (P-Core / E-Core) & HLE Fast-Path Thunks (`VICTORY_PIN_CORES`, `VICTORY_FAST_THUNKS`)
- Parse `/sys/devices/system/cpu/cpu*/topology` + `cpu_capacity`: pin background workers (`async_make`, `tex-make`, `dstorage`, `precompile`) to **E-cores** (`SCHED_BATCH`, `nice +5`); prefer **P-cores** for guest render/main/job threads and report exact console P-core topology.
- Inline guest assembly fast-path thunks for top hot Win32 imports: `GetCurrentThreadId`/`GetCurrentProcessorNumber` (`gs:[0x48]`), `TlsGetValue`/`TlsSetValue` (`gs:[0x1480 + idx*8]`), `QueryPerformanceCounter` (direct `rdtsc` + affine scale when `SPEED==1`), and uncontended `EnterCriticalSection`/`AcquireSRWLock*` (`lock cmpxchg`, trapping to Rust `futex` only on contention).

### O4. AVX2 / Non-Temporal Memory Ops & PGO + BOLT (`VICTORY_NT_STORES`)
- Use AVX2 non-temporal streaming stores (`_mm256_stream_si256` + `_mm_sfence`) for `> 64 KiB` DirectStorage and staging-ring writes so asset streams never evict simulation/render working sets from L1/L2/L3.
- Vectorize `mapped_compare` with AVX2 `vpcmpeqb`/`vpmovmskb` (or `userfaultfd` write-protect dirty tracking); use hardware `xxh3`/`gxhash` for hot keys.
- Add `cargo xtask build-pgo` (instrumented 45 s `--frame-step` soak → `-C profile-use -C lto=thin -C codegen-units=1` + optional `llvm-bolt`).

### O5. 2 MiB Hugepages & VMA Coalescing (`VICTORY_HUGEPAGES`, `VICTORY_SCATTER_COALESCE`)
- **Done:** Coalesced consecutive physical-page runs in `XMemMapPhysicalPagesScatter` (single `mmap(MAP_FIXED)` per contiguous run) and `write_physical` (single `pwrite` per run).
- **Remaining:**
  - Apply `madvise(..., MADV_HUGEPAGE)` on 2 MiB-aligned `XMem` / `VirtualAlloc` regions and opt-in `MFD_HUGETLB | MFD_HUGE_2MB` physical pools.
  - Align P3 256 MiB chunk imports to 2 MiB boundaries so the GPU maps 2 MiB GMMU large pages.

### O6. Host Allocator Trim & Cold Guest Memory Reclamation (`VICTORY_DROP_SHADER_BYTES`, `VICTORY_MEMFD_PUNCH`)
- Configure `MI_PURGE_DELAY=100`, `MI_ARENA_EAGER_COMMIT=0`, and destroy transient `mi_heap_t` arenas after boot/compile bursts.
- Evict raw DXBC/GCN containers and translated SPIR-V `Vec<u32>` from RAM once `VkPipeline` + P11.1 binary exist; destroy temporary `VkShaderModule`s immediately after pipeline creation.
- Issue `madvise(MADV_DONTNEED)` / `FALLOC_FL_PUNCH_HOLE` on `memfd` physical pages when their alias refcount hits 0 on `XMemFree` / `XMemUnmapPhysicalPages`.

### O7. `io_uring` `O_DIRECT` Coalescing, Registered Buffers & Predictive RPF Prefetch (`VICTORY_DSTORAGE_COALESCE`, `VICTORY_DSTORAGE_ODIRECT`, `VICTORY_DSTORAGE_PREFETCH`)
- **Done:** Eliminated per-read `page_window` `mmap`/`munmap` TLB shootdowns via thread-local `DST_SCRATCH`; added batch `pread` coalescing (`prefetch_coalesced`, `VICTORY_DSTORAGE_COALESCE=0` off switch).
- **Remaining:**
  - Upgrade coalesced reads to `io_uring` `IORING_OP_READ_FIXED` into a pre-registered 64 MiB pinned buffer ring (`IORING_REGISTER_BUFFERS` + `IORING_REGISTER_FILES`), with `O_DIRECT` + `IORING_SETUP_COOP_TASKRUN | IORING_SETUP_SINGLE_ISSUER` so multi-GB streaming never pollutes Linux's page cache.
  - Add a 32 MiB speculative `IOSQE_ASYNC` readahead ring for sequential/strided RPF streams.

### O8. Single-File `mmap`'d Content-Addressed Zstd Cache Packfile (`VICTORY_PACK_CACHE`)
- Replace loose per-hash shader/pipeline/texture cache files with `index.bin` (mmap'd open-addressed hash table, `< 500 ns` lookup, 0 syscalls) + `data.pack` (append-only zstd-3 with pre-trained 64 KiB SPIR-V dictionary, 4x–6x compression).
- Background writer flushes batches asynchronously with a hard disk budget (`VICTORY_CACHE_MAX_MIB`, default 4096 MiB).

### O9. Irreducible CFG Structurizer & SSA `mem2reg` (`VICTORY_STRUCTURIZE_IRREDUCIBLE`, `VICTORY_SSA_MEM2REG`)
- Add bounded node-splitting for irreducible 2-entry loops and multi-exit regions so giant world shaders (`BatchCull`, `ComputeSkinning`, `LightMixOutput`) stop falling back to `machine.rs`'s 658-case `OpSwitch` (which causes massive SASS VGPR spills and 10–30 s compiles).
- Promote single-block and dominator-scoped VGPR/SGPR `OpVariable`s to SSA `Id`s + `OpPhi` (`mem2reg`) plus post-emit peephole (redundant bitcast folding, constant address offset folding, `v4uint` load vectorization).
- Verify 100% pass against R5 `victory-isa-ref` and `cargo xtask shaders --strict`.

### O10. Uniformity Analysis, Wave32/64 Specialization & Ptr-Guard Elision (`VICTORY_UNIFORM_ANALYSIS`, `VICTORY_PTR_CHECK=full|once|off`)
- Propagate SGPR wave-uniformity so provably uniform heap indices omit `NonUniformEXT` (eliminating 32-lane NVIDIA waterfall loops).
- Pass `requiredSubgroupSize = 32` (`VK_EXT_subgroup_size_control`, core 1.3) for wave32 shaders; reserve 2x-lane wave64 emulation strictly for shaders using wave64 cross-lane ops.
- Elide redundant `ptr_check_admits` calls on known-valid root CBVs and static offsets within an already-checked base; switch `MAX_ENTRIES > 16` to branchless binary search; support `full` / `once` / `off` graduation tiers.

### O11. Barrier Coalescing, `VK_KHR_dynamic_rendering_local_read` & Pass Merging (`VICTORY_BARRIER_COALESCE`, `VICTORY_LOCAL_READ`)
- Track per-resource `(last_stage, last_access, last_layout, written_since_barrier)`: coalesce back-to-back `ResourceBarrier` calls into one `vkCmdPipelineBarrier2`, elide `READ -> READ` barriers, and narrow `ALL_COMMANDS` to exact stage masks.
- Keep dynamic rendering passes open across consecutive same-attachment `LOAD_OP_LOAD` passes, and use `VK_KHR_dynamic_rendering_local_read` for same-pixel deferred lighting/post attachment reads.

### O12. Dedicated Async Compute & Dedicated DMA Transfer Queues (`VICTORY_ASYNC_QUEUES`)
- Split work across 3 hardware queue families synchronized via `VK_KHR_timeline_semaphore`:
  - **Graphics (Family 0):** Rasterization and presentation.
  - **Async Compute (Dedicated `COMPUTE` family):** Independent D3D12 compute queues, P5 GPU detile, P7 GPU BCPack, R4 range probes.
  - **Async Transfer (Dedicated `TRANSFER` DMA engine):** Staging-ring `vkCmdCopyBufferToImage`, O14 block defrag copies, P11.2 cache copies — zero SM overhead.

### O13. Render-Graph Transient RT Aliasing & Hardware DCC Preservation (`VICTORY_RT_ALIAS`, `VICTORY_DCC_FORMAT_LIST`)
- Always pass `VkImageFormatListCreateInfo` whenever `MUTABLE_FORMAT_BIT` is set and use `VkImageViewUsageCreateInfo` so sampled views never inherit `STORAGE_BIT` (preserving NVIDIA lossless DCC compression, 1.5x–2x bandwidth win).
- Request `VK_IMAGE_COMPRESSION_DEFAULT_EXT` where `VK_EXT_image_compression_control` is present, and align RT clears to `LOAD_OP_CLEAR` canonical values for HiZ/ZCull/CMASK.
- Over a 4-frame learning window, pack non-overlapping cleared transient RTs into a shared `VK_IMAGE_CREATE_ALIAS_BIT` pool (cutting RT VRAM 40–60% and keeping G-buffers hot in the RTX 4090's 72 MiB L2).

### O14. Mip-Clamped Virtual Residency & Async P4 Block Defragmentation (`VICTORY_MIP_STREAMING`, `VICTORY_BLOCK_DEFRAG`)
- Initially allocate/detile only mip tail `base_mip = max(first_mip, 2)` (1/16th VRAM) for `>= 512x512` textures, clamped via `VK_EXT_image_view_min_lod`; promote to mip 0 only when P5(c) LOD feedback reports sampling at LOD `< 1.5`; gracefully demote to mip 2 under P6 VRAM pressure instead of popping to white.
- Incrementally compact `< 30%`-occupied P4 256 MiB blocks on the async DMA queue (`<= 32 MiB/frame`), atomically updating P1 descriptors and freeing empty blocks after timeline retirement.

### O15. Low-Latency Frame Pacing & Micro-Stutter Elimination (`VICTORY_LOW_LATENCY`)
- Use `VK_KHR_present_wait` + `VK_KHR_present_id` to bound frames-in-flight to 1–2, plus `VK_NV_low_latency2` markers/sleep where supported.
- Adaptive per-frame compile budget so background `Lane::Graphics`/`Compute` workers throttle when frame time exceeds 14 ms. Target: `dt` p99/p50 `< 1.15`.

### O16. GPL Fast-Link for Mesh Shaders & SPIR-V 1.6 / `ptr_check` 128-Range Upgrade (Measured Bottleneck in `world-rel-15`)
- **Mesh GPL (`linked::make` for `Stage::Mesh`):** In `world-rel-15`, `compile` took **322.7 s** (slowest 43.0 s; only 131/493 pipelines finished in 150 s) because `linked::make` skips `Stage::Mesh`, forcing NVIDIA to recompile the same 4 giant 120 KB `MS_VS_Transform*` SPIR-V modules once per pixel shader (~49×). Supporting `VK_EXT_graphics_pipeline_library` pre-raster libraries for `Stage::Mesh` compiles each mesh shader **once** and fast-links every `(MS, PS, pass_shape)` pair in `< 100 µs` (**~25× faster world-entry pipeline build**).
- **SPIR-V 1.6 default (`0x0001_0600`) & `VICTORY_PTR_CHECK` `MAX_ENTRIES = 128`:** Pascal (GTX 1060) supports Vulkan 1.4 / SPIR-V 1.6; bumping `MAX_ENTRIES` from 64 → 128 eliminates the `dropped=11` imported-range truncation observed in the live 3D world (9,987 `ptr_check` refusals in `world-rel-15`).

### O17. Dirty-Page Heap Scan Skipping (`heap_scan` 11.7 GiB → < 100 MiB)
- Even after the 62.6× `stamp_slot` fix, `world-rel-15` still scanned **11.7 GiB** (`1.02B` reads, `73.9 s` total `publish`, `27.2 s` max) of cached descriptor-heap memory.
- Track dirty 4 KiB pages (or `mincore`/generation/SIMD chunk-skip) in `heap_roots` so unchanged descriptor pages are skipped in O(1) until P1 eliminates heap stamping entirely.

---

## 4. Verification & Measurement Protocol (Every Phase)

1. **Unit & Differential Tests:** `scripts/shell cargo nextest run` green; shader changes pass `victory-isa-ref` (R5) and `cargo xtask shaders --strict`.
2. **GPU Safety:** Always run through `scripts/gpu` (single GPU run at a time, `gpu-check` first). Never rerun a faulting run unchanged.
3. **Determinism & Visual Parity:** `scripts/gpu` soak with `--frame-step 16.667 --screenshot f<N> --diff <baseline/report.json>` shows 0 unexpected pixel diff, 0 VUIDs, 0 Xids.
4. **Fallback Parity (§2.1):** Re-run with `VICTORY_CAPS_MASK=pascal` (or phase off-switch) and verify clean pass.
5. **Quantified Delta:** Record median & p99 across `>= 4` release runs (`>= 8` for Xid claims) in commit messages and `AGENTS.md`.
