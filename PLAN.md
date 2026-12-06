# PLAN: Remaining Work (Vulkan 1.4)

Updated: **2026-12-06** (only open items; completed milestones live in git history).

## Principles
- **Capabilities, never vendor names:** gate fast paths on `victory_vulkan::device::Caps` with automatic fallback (`VICTORY_CAPS_MASK=pascal`).
- **Sane defaults ON:** proven paths are enabled by default with `=0` opt-out switches.
- **Dynamic scaling:** size worker pools and caps from `available_parallelism()` and `/proc/meminfo`.

---

## Part I: Remaining Bring-Up & On-Card Verification

### P1. Descriptor Heap Live Switch (`VICTORY_DESC_HEAP`)
- Switch live `victory-spirv-emit/src/emitter/memory.rs` heap-indexed loads onto `HeapChain::load_buffer` / `descriptor_at` once the Vulkan pipeline layout + `BindHeaps` bind path is verified on card.
- Measure on card: publish time (ms → µs), pixel-identical frames, 0 Xids.

### P2. Write-Combined Title Memory in VRAM (`VICTORY_WC_IN_VRAM`)
- Prerequisite: verify P1 + P5(b) on card so CPU reads of WC memory are eliminated.
- Allocate type-4 ReBAR 256 MiB blocks for `0x400`/`0x200` `XMem` allocations via `vkMapMemory2` + `VkMemoryMapPlacedInfoEXT` (`memoryUnmapReserve` on teardown); migrate aliased WC pages to RAM-home (`memfd` + P3) on second mapping.

### P5(b)/(c). GPU Detile & Residency On-Card Wiring
- Add a byte-exact device test comparing P5(b) GPU detile against CPU `linear_mip0` per tiling mode (`4KB_S`, `64KB_*`, `256B_D`).
- Wire shader-side `OpAtomicOr` into P5(c)'s `WANTED` bitmap (`target/residency.rs`) once P1 is active on card.

### P6 / P8. Sparse Huge Atlases (Conditional — Only if VRAM Binds)
- Use `SPARSE_RESIDENCY` 64 KiB tiles + `vkQueueBindSparse` for huge atlases (`> 32 MiB`) if needed on `< 16 GiB` GPUs.
- If VRAM still binds, back provenance-tracked read-only texture ranges with sparse buffers and unbind pages after P5 detiles them.

### P7 / P11.2–P11.4. GPU BCPack & Native Texture Cache
- Port `victory_formats::bcpack` to a GPU compute shader if CPU `decode_ms` remains a bottleneck.
- **P11.2:** Cache driver-tiled texture bytes (`VK_HOST_IMAGE_COPY_MEMCPY` keyed by `optimalTilingLayoutUUID` + P7 provenance) for zero-detile subsequent boots.
- **P11.4:** Record first-N-seconds wanted texture list and pre-warm on next boot.

### P9. GPU Texture Write-Back (Retile)
- Add on-demand GPU retile back to title memory if the title reads a GPU-written texture by CPU address.

### R3–R8. On-Card Diagnostics & Conformance
- **R3/R4:** Wire `Texels` readback into `frame_dump::dump` for `--pass-dump <frame>` and `VICTORY_RANGE_PROBE=1` (GPU min/max/NaN/Inf).
- **R5:** Run `victory-isa-ref` edge corpus against emitted SPIR-V compute shaders on card.
- **R7:** Verify 64-lane LDS atomics / wave64 ops on 32-wide NVIDIA subgroups; wire `VICTORY_BVH_RAY_QUERY` to `VK_KHR_ray_query`.
- **R8:** Optional `VK_NV_device_diagnostic_checkpoints` per-pass breadcrumbs.

---

## Part II: Remaining Deep Optimizations

### O0. GPU Timestamps & Perfetto Trace
- **O0.1:** Per-submission `VkQueryPool` GPU timestamps (`VICTORY_GPU_TIMESTAMPS=1`) → top-20 GPU passes in `report.json`.
- **O0.2:** Lock-free thread-local Perfetto trace export (`VICTORY_TRACE_EXPORT=<path>`).

### O1 / O2. Arena Recording & Direct Secondary Command Buffers
- Per-list 256 KiB slab bump arena (`O(1)` reset) and `arc-swap` hot table snapshots if recording CPU stays above budget.
- `VK_COMMAND_BUFFER_LEVEL_SECONDARY` per `ID3D12GraphicsCommandList` so draws record directly on guest Subrender threads (`vkCmdExecuteCommands` on submit).

### O3 / O4. HLE Fast-Path Thunks & PGO/BOLT
- Inline guest assembly fast-path thunks for hot Win32 imports (`GetCurrentThreadId`, `TlsGetValue`, `QueryPerformanceCounter`, uncontended SRWLock).
- `cargo xtask build-pgo` automated PGO + optional `llvm-bolt` build pipeline.

### O7. `io_uring` `O_DIRECT` Upgrade
- Upgrade coalesced DirectStorage `pread`s to `io_uring` `IORING_OP_READ_FIXED` + `O_DIRECT` + speculative readahead if disk I/O or page-cache bloat remains a bottleneck.

### O9 / O10. Deep Shader IR Passes
- Bounded node-splitting for irreducible 2-entry loops and SSA `mem2reg` if giant world shaders still hit `machine.rs`.
- SGPR wave-uniformity analysis (`NonUniformEXT` elision) and `requiredSubgroupSize = 32` specialization.

### O11 / O12. Local Read & Multi-Queue Submission
- `VK_KHR_dynamic_rendering_local_read` same-pixel pass merging for deferred lighting/post.
- Wire `Device::async_queue_families()` dedicated compute/DMA queues into P5(b) detile and staging uploads with timeline semaphore sync.

### O13 / O14 / O15. Transient RT Aliasing, Mip Streaming & Present Wait
- Multi-frame transient RT `VK_IMAGE_CREATE_ALIAS_BIT` pooling if RT VRAM binds.
- Wire `ImageView::with_min_lod` mip-tail initial load + LOD promotion and async P4 block compaction if VRAM binds on `< 16 GiB` GPUs.
- `VK_KHR_present_wait` / `VK_KHR_present_id` / `VK_NV_low_latency2` swapchain pacing for windowed runs.

---

## Verification Protocol
1. `scripts/shell cargo nextest run` green; shader changes pass `cargo xtask shaders --strict` (`26,503 / 26,503`, `0` refusals).
2. Always run GPU soaks through `scripts/gpu`.
3. Verify fallback parity with `VICTORY_CAPS_MASK=pascal` or phase `=0` off-switches.
