# PLAN: Remaining On-Card Verification & Deep Integration (Vulkan 1.4)

Updated: **2026-12-06** — all Part I & Part II core modules, shaders, allocators, caches, and telemetry are implemented and CPU-verified. Only live on-card verification and deep multi-system wiring remain.

## Principles
- **Capabilities, never vendor names:** gate fast paths on `victory_vulkan::device::Caps` with automatic fallback (`VICTORY_CAPS_MASK=pascal`).
- **Sane defaults ON:** proven paths are enabled by default with `=0` opt-out switches.
- **Dynamic scaling:** size worker pools and caps from `available_parallelism()` and `/proc/meminfo`.

---

## Remaining On-Card & Live-Integration Items

1. **P1 Live Switch:** Switch `victory-spirv-emit/src/emitter/memory.rs` heap-indexed loads onto `HeapChain::load_buffer` / `descriptor_at` once Vulkan pipeline layout + `BindHeaps` are verified on card; connect shader-side `OpAtomicOr` into P5(c) `target/residency.rs`.
2. **P2 WC in VRAM:** Once P1 + P5(b) eliminate CPU reads of WC memory on card, allocate type-4 ReBAR 256 MiB blocks for `0x400`/`0x200` `XMem` allocations via `vkMapMemory2` + `VkMemoryMapPlacedInfoEXT` (`memoryUnmapReserve`).
3. **P5(b) / R5 / R7 On-Card Tests:**
   - Byte-exact device test comparing P5(b) GPU detile against CPU `linear_mip0` per tiling mode (`4KB_S`, `64KB_*`, `256B_D`).
   - Run `victory-isa-ref` edge corpus against emitted SPIR-V compute shaders on card (R5).
   - Verify 64-lane LDS atomics / wave64 ops on 32-wide NVIDIA subgroups; wire `VICTORY_BVH_RAY_QUERY` to `VK_KHR_ray_query` (R7).
4. **Conditional Bottleneck Follow-Ups (Only If Measured Necessary After `world-rel-20`):**
   - **P6 / P8:** `SPARSE_RESIDENCY` 64 KiB tiles for `> 32 MiB` atlases if VRAM binds on `< 16 GiB` GPUs.
   - **P7 / O7:** GPU `bcpack` compute shader or `io_uring` `O_DIRECT` if DirectStorage `decode_ms` / `read_ms` still dominates.
   - **O1 / O2 / O3:** Per-list 256 KiB bump arena, `VK_COMMAND_BUFFER_LEVEL_SECONDARY` direct recording, and inline guest Win32 fast-path thunks if host recording CPU dominates.
   - **O9 / O10 / O12:** Irreducible loop node-splitting + SSA `mem2reg`, SGPR wave-uniformity (`NonUniformEXT` elision), and multi-queue submission on `Device::async_queue_families()`.

---

## Verification Protocol
1. `scripts/shell cargo nextest run` green; shader changes pass `cargo xtask shaders --strict` (`26,503 / 26,503`, `0` refusals).
2. Always run GPU soaks through `scripts/gpu`.
3. Verify fallback parity with `VICTORY_CAPS_MASK=pascal` or phase `=0` off-switches.
