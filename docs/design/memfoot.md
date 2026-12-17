# Memory footprint ledger and plan (host RAM + VRAM)

Goal (user, 2026-12-10): host RAM + VRAM together under the Series X's ~13.5 GB title budget, and VRAM
under 6 GB (GTX 1060). The title's live pools are never shrunk; we cut our overhead and every byte held
twice. Everything below is from existing reports unless marked **EST** (estimate) or **UNMEASURED**.

Sources: `litworld/target/loop/lw-on` (world load, 58 s, `--capture auto` at the end), and
`replay/target/loop/{crawl-3,wcap-10}` (smaps at 20/40/60/90 s), `memgrow/target/loop/mg-4` (heap sampler).
PSS is the honest number (memfd views count twice in RSS).

## 1. Ledger (PSS, MiB; crawl-3 at 90 s unless noted; lw-on at 40 s in brackets)

| Class (smaps `class.backing`) | MiB | Owner | Notes |
|---|---|---|---|
| `*.memfd_xmem` (wc 428 + cached 1200 + other 5495) | 7123 [6009] | title | Title physical pages (`XMemAllocatePhysicalPages`): 6.54 GB + 0.94 GB allocations (`phys.alloc.380/280`), 7.5 GB total in lw-on. `other.` = chunk views we map of the same memfd (PSS counted once). |
| `*.anon` in XMem classes (cached 1775 + wc 1471) | 3246 [3013] | title | Title `VirtualAlloc`/commit heaps. Not ours. |
| `other.anon` | 2693 [2445] | mixed | Title heaps (0.14 GB exe `.data`) + glibc arenas (~0.6 GB, mg-4: 592 MiB, 63 MiB VMAs at `0x7a8a...`) + NVIDIA driver host allocations (not separable; **UNMEASURED**). |
| `other.mimalloc` | 2902 [2536] | **ours** | Rust heap. mg-4 (same allocator) `mi_rss` 4637 MiB vs live sampled ~1.1-1.5 GB Vec/Box + 0.4 GB title `ApuAlloc` (zeroed, untouched) + 95 MiB `XMemAllocDefault`: **~2-3 GB of mimalloc RSS is retained free memory, not live data.** |
| `other.file` | 923 [1030] | ours/driver | `shaders.rpf.containers` 185 MiB, the NVIDIA/Vulkan libraries, pipeline cache file (845 MB `vulkan-pipelines/pipeline.cache` is read and handed to the driver: its copy lives in driver anon, **EST** up to 0.8 GB inside `other.anon`). |
| `other.heap` | 50 | ours | glibc main heap. |
| **PSS total** | 16942 [15314] | | |

Of the 16.9 GB host PSS, title-owned is ~12.5-13 GB (memfd 7.1 + anon 3.2 + most of other.anon) and ours is
~4-4.5 GB (mimalloc 2.9 + glibc 0.6 + file 0.9, plus driver host copies).

### mimalloc contents (who allocates it)
`heap_sample` (memgrow `1eee4830`, cherry-picked here, `VICTORY_HEAP_SAMPLE=256`): top live sites at 30-40 s
were generic `Vec/Box` (`alloc_impl`, 700-1500 MiB, frames below the allocator not resolved further), title
`ApuAlloc` 403 MiB (guest audio heap, zero pages, mostly never touched), `XMemAllocDefault` 95 MiB, `Vec` growth
80 MiB, decoded `CachedSpirv` ~5 MiB (zstd cache decode is *not* a footprint problem), thread stacks 33 MiB.
Static reading of the big tables (`TARGETS`/`DESCRIPTIONS`/`UPLOADED`/`MADE_FROM`, 35-100k images,
`IMPORTS`, `REGISTRY`, `PHYSICAL`, `SHAPES`, per-slot rings): ~100-300 bytes each, **EST 50-150 MiB total**.
Shader modules: `ShaderModule` holds its `Vec<u32>` words (inline maintenance5 path) for as long as the pipeline
or GPL library part object lives (369 pre-raster + 580 fragment libraries + 726 pipelines in lw-on): **UNMEASURED**,
the sampler's deeper frames will say. Staging: ring 128 MiB high-water 95; `texcopy`/`ahead` pools bounded.

### VRAM (lw-on 8.9 GB at 51.8 s; budget sample 8075 MiB usage)
| Class | MiB | Duplicate of host bytes? |
|---|---|---|
| Sampled texture images made from title memory | ~4.4-4.7 GB `image.live_bytes` 4447 MiB (35,145 live of 44,096 made; 57.7 % of made bytes are 677 wc textures = 2071 MiB, 42,816 cached textures = 1516 MiB) | **YES: the same texels stay in the title's pinned memfd pages** (`phys.pinned_bytes` 6.94 GB of the 7.5 GB). |
| Render targets / depth / UAV (4K pass targets, many 3840x2160 FP16) | **EST 2-2.5 GB** (not separately counted until `footprint.vram.*`, below) | no |
| Staging ring + descriptor heap (38 MiB) + slice ring (32 MiB) + capture staging (2041 MiB only while `--capture` runs) | 0.2-0.3 GB (+2 GB capture) | transient |
| Driver pipelines, swapchain, context | **EST 0.5-1 GB** | no |
Imports (`imports 107 live, 10444 MiB`) are host-memory imports read over PCIe: they cost **no VRAM** and no
extra RAM (same pages as the title's memfd; the driver pins the whole imported range, so imported-but-untouched
reservation pages become resident: 10.4 GB of imports over 6.9 GB shown pages is aliased views).

## 2. Duplicates (held twice)
1. **Texture bytes: title memfd (host, pinned) + VRAM image: ~4.4 GB.** The only large duplicate. The image is
   needed for sampling, the host copy only for re-detile after eviction and because the title owns the pages.
2. Mip chains: images hold the title's levels only (`from`/first-mip views, `Target::firsts`), no duplicate.
3. Textures aliasing one physical range share one image (`phys_cache`, counters `phys_cache.saved_*`).
4. Staging/capture copies: transient (capture 2 GB is a diagnostic cost: `lw-on` RSS 23.1 GB includes it).
5. Mirror heaps: 8 allocations / 1.1 MiB (earlier row): none.
6. Pipeline cache: 845 MB file + driver copy (**EST**).

## 3. Why 13.5 GB total is not reachable by overhead cuts alone
The title's own host footprint on this stack is already ~12.5-13 GB (memfd 7.1 + anon 3.2 + part of 2.7); that
*is* the console's 13.5 GB (its textures live in the same pool). Everything we add comes on top:
VRAM textures 4.5 + targets ~2.3 + other ~1 + ours ~4.2 => ~20-21 GB with eviction off, **even if the host
texture copies were dropped** (-4.4 host => ~16-17 GB). Beating 13.5 therefore needs the title-side texture pages
*released* (not merely images evicted), i.e. R5 below, **and** our overhead near 1.5 GB. State this to the user:
the 6 GB VRAM goal is reachable (R1); the 13.5 GB host+VRAM goal is not, on the current design, without R5.

## 4. Reductions, ranked (GB saved, risk)

| # | Change | Saves | Risk | Status |
|---|---|---|---|---|
| R1 | VRAM texture eviction at an absolute target: `VICTORY_EVICT_TARGET_MB=<MiB>` (and `VICTORY_EVICT_PCT`); existing P6 LRU (`target/residency.rs`, read-only uploaded textures idle >=16 frames, re-detiled from title memory on next bind) had a fixed 55 %-of-budget trigger: never fires on a 4090 (20.9 GB budget -> 11.5 GB), and on a 6 GB card (~5.3 GB budget -> 2.9 GB) it would thrash below the render targets. | up to ~3 GB VRAM (textures 4.5 -> ~2); host 0 | medium: re-detile cost on thrash (`HEAP_TEXTURES_REUPLOADED_FULL`, `evicted` counters); eviction of images still in descriptors is the existing, untested-at-scale path | **implemented, default off** (unset = old behaviour), unit-tested |
| R2 | mimalloc retained-free: `MIMALLOC_PURGE_DELAY=0` (soak now passes your own `MIMALLOC_*` through instead of forcing 10), `MIMALLOC_ARENA_PURGE_MULT=1`; heap sampler for live vs RSS | **EST 1-1.5 GB** | low (CPU cost of purging) | env-only A/B; soak passthrough committed |
| R3 | glibc: `VICTORY_ARENA_MAX=2` (default already 4 + 64 KiB mmap/trim thresholds from `c33da91e`) | **EST 0.2-0.3 GB** | low | env-only A/B |
| R4 | Drop the pipeline-cache copy after warm / use a trimmed cache (845 MB file; driver holds a copy): load only the entries a run needs | **EST up to 0.8 GB** | medium (cold compile times) | not done: needs the driver-side measurement first (compare `other.anon` with an empty `VICTORY_PIPELINE_CACHE_DIR`) |
| R5 | Release title texture pages after the image exists: split the 256 MiB pinned chunk imports so texture-only ranges are never imported (no buffer ever reads them), then `MADV_PAGEOUT` (swap/zram; reads fault back in, so the title's view is never broken) for ranges whose images are resident. Never `fallocate(PUNCH_HOLE)`/`DONTNEED`: the title may re-read. | **EST up to ~4 GB host** (the duplicate) | high: needs per-range "ever read by a buffer" proof (ptr guard table + vertex/root binds), conflicts with R1 (eviction needs the host bytes: pageout, not drop), useless on a swapless Deck | **not implemented**: research item |
| R6 | Never run capture for footprint numbers (2 GB VRAM staging + RSS) | measurement hygiene | none | note |

### What is implemented on branch `memfoot`
- `VICTORY_EVICT_TARGET_MB`, `VICTORY_EVICT_PCT` (`target/residency.rs`, `evict_limit`, test `evict_limit_defaults_pct_and_target_wins`).
- `footprint.vram.{textures,writable,other}_{n,bytes}` and `big_bytes` counters (`target/footprint.rs`, test
  `classes_are_exclusive_and_writable_wins`): the VRAM ledger by class in every `counters-*.json`.
- `VICTORY_HEAP_SAMPLE` cherry-picked from `memgrow` (`1eee4830`).
- Soak passes `MIMALLOC_PURGE_DELAY` / `MIMALLOC_ARENA_EAGER_COMMIT` through when set (defaults 10 / 0 as before).

## 5. GPU runner A/B commands (one load at a time, `scripts/gpu`, world-rel-74 seed, warmed pipelines)
Build first from `.claude/worktrees/memfoot`: `CARGO_BUILD_JOBS=8 scripts/shell cargo build --release -p victory -p victory-harness`.
Common tail: `taskset -c 0-15 scripts/gpu ./target/release/victory-soak --window --seed-data /home/desu/gta6/agent-data/world-rel-74 --warm-auto --for 90 --max-rss 16384 --out target/loop/<name> -- ./target/release/victory run /home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/game_scarlett_master.exe --execute` (no `--capture`). Check `free -g` >= 14 first; any Xid = stop.
- **A0 baseline + ledger**: as above with `VICTORY_HEAP_SAMPLE=256` prefixed (`env VICTORY_HEAP_SAMPLE=256 ...`); read `footprint.vram.*` in `counters-*.json`, the `smaps t=` lines and `heap-sample totals/sample` log lines (mi_rss vs live).
- **R1**: `env VICTORY_EVICT_TARGET_MB=5000` (6 GB card proxy), repeat with `3500`; compare fps (`window` section), `evicted`/`HEAP_TEXTURES_REUPLOADED_FULL`, VRAM peak, picture (`--screenshot last`, `compare -metric AE` vs A0 at the same time).
- **R2**: `env MIMALLOC_PURGE_DELAY=0 MIMALLOC_ARENA_PURGE_MULT=1 ...`; compare `other.mimalloc` PSS at t=40/60/90 and CPU time.
- **R3**: `env VICTORY_ARENA_MAX=2 ...`; compare `other.anon` and `cpu`.
- **R4 probe**: `env VICTORY_PIPELINE_CACHE_DIR=<empty dir outside repo> --cold-cache ...` just to read `other.anon`; do not use for speed.
Judge by PSS (report `smaps` lines), VRAM peak, fps, and a pixel diff; one switch per run, 2 runs each (spread was ~50 % in frames).

## 6. Update 2026-12-12 (`target/loop/b8..b11`, world loads, PSS 16.5-17.2 GiB at 20-40 s, peak 19.6 GiB)

Footprint rows (b11 at 40 s): title memfd 5.73, title anon 3.16, other anon 5.28, mimalloc 2.04, files 0.85 GiB;
VRAM 6.64 GiB (3.10 textures duplicated in host memfd, 3.54 GPU-written). Ours, ranked by bytes:

| # | Item | GB | Evidence | Status |
|---|---|---|---|---|
| 1 | Driver copy of the two `VkPipelineCache` files, held all run (in `other anon`) | **EST 3-4.9** | files 2.13 + 2.77 GB loaded at boot (b11 log); `other.anon` 2.7 GB with the 0.85 GB file (crawl-3) -> 5.3-5.8 GB with 4.9 GB (b8-b11). The files only grow (merge-on-save keeps every old translator generation's entries). | not cut: needs per-pipeline storage (`VK_KHR_pipeline_binary`) or a pruned cache; size it with the R4 probe |
| 2 | Cache I/O transients: boot Vecs 4.9 GB; each save a 2.1 / 2.8 GB Vec (x3 on a merge) + as much dirty page cache | **2.1-8.4 per save, 4.9 at boot** | b11 `cache_saves` 2 in 57 s; PSS 17.96 GB at 40 s -> 19.63 GB peak at the stop's flush | **cut** (`facd442f`, `VICTORY_CACHE_IO=vec` = old): mapped I/O, 0 anon, page cache dropped (CPU test, 256 MiB) |
| 3 | mimalloc retained free memory | EST 0.5-1.5 | mg-4 `mi_rss` vs sampled live (section 1) | R2 env A/B still open |
| 4 | Texture images duplicating title memfd bytes (VRAM) | 3.1-3.5 | `footprint.vram.textures_bytes` | R1 (`VICTORY_EVICT_TARGET_MB`) off by default |
| 5 | glibc arenas | now its own row | `smaps.tN.other.arena`, `arena_heaps` (`c49f88ea`) | capped at 4 arenas since `c33da91e` |

**Row 1, built (CPU-proved only): `VICTORY_PIPELINE_STORE=binary`** (default `cache`; `VICTORY_PIPELINE_BINARIES=1` is the
old spelling). With `VK_KHR_pipeline_binary` no `VkPipelineCache` is created or loaded: each pipeline is one file
`<cache dir>/binaries/<driver id>/<xx>/<driver pipeline key>.bin` (the driver's own `vkGetPipelineKeyKHR` key, which
covers SPIR-V, state, layout and flags; XXH3-128 checksum, atomic rename). A create looks its key up: a hit is made from
the binary (bytes freed after the call), a miss compiles with `CAPTURE_DATA`, exports, stores, releases. Compute, GPL
pre-raster/fragment parts and LTO relinks go through it; vertex-input/output parts (no shader) and fast links do not.
The driver id hashes driver UUID, `pipelineCacheUUID`, vendor/device/driver version and the enabled extensions; a new
driver sweeps the old directory. Not on NVIDIA: the extension's global key (`vkGetPipelineKeyKHR(NULL)`) corrupts the
heap on 620.73.04 (device test, 3/3 crashes, `VICTORY_PIPELINE_BINARY_GLOBAL_KEY=1` asks anyway). The harness checks
`warm-built.binary.idx` against `binaries/store.id`. Each device configuration keeps its own `warm-spirv.binary.idx`
beside its binaries and `driver.id`, so switching sparse binding preserves both sets of compiled pipelines.
A private cache dir gets the shared store hard-linked. Counters `pipeline_binary.*` (hits, misses, published, corrupt, import/capture/export failures,
bytes, us) and a `footprint` line. Expected: row 1's 3-4.9 GB of driver-held cache gone; resident cost is only the
live pipelines. **Fallback** (no extension, e.g. older Pascal drivers): the cache path; an opaque cache cannot be
pruned entry by entry, so `VICTORY_PIPELINE_CACHE_ROTATE_MIB=<n>` (off) retires a file past n MiB at the next open
(`*.cache.retired`), which also invalidates the warm index, so the next warm rebuilds only the hot set.
