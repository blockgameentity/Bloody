# Host memory: owner breakdown and safe overhead cuts (2026-12-25)

Measured from `/home/desu/proj/Bloody/target/loop/{w254-wave30-quiet,w256-paired,w258-defer-record}/` (GiB PSS unless marked).
All runs hit `cgroup.max = 24 GiB` on a 31 GB host shared with a desktop holding 18-20 GiB of swap.

## 1. Host memory by owner over time (GiB PSS)

| run | t | total | memfd | t_anon | o_anon | arena (heaps) | heap | mimalloc (mi_com) | file | hblkhd (n) | clean_fc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w254 | t20 | 15.02 | 8.89 | 0.07 | 3.78 | 0.15 (5) | 0.08 | 1.62 (3641M) | 0.43 | 3.72G (4046) | 3.19 |
| w254 | t40 | 18.37 | 10.38 | 0.61 | 4.76 | 0.20 (8) | 0.11 | 1.83 (3866M) | 0.48 | 4.69G (5907) | 0.22 |
| w254 | t60 | 19.26 | 10.39 | 0.84 | 5.30 | 0.22 (8) | 0.12 | 1.87 (4036M) | 0.51 | 5.23G (6731) | 0.61 |
| w254 | t90 | 16.24 | 8.89 | 0.82 | 3.90 | 0.20 (9) | 0.10 | 1.63 (4279M) | 0.71 | 5.64G (7353) | 0.65 |
| w256 | t20 | 17.48 | 10.01 | 0.06 | 4.70 | 0.18 (10) | 0.11 | 1.83 (3578M) | 0.59 | 4.53G (5536) | 1.24 |
| w256 | t40 | 19.00 | 10.48 | 0.46 | 5.31 | 0.22 (12) | 0.12 | 1.92 (3805M) | 0.48 | 5.14G (6512) | 0.36 |
| w256 | t60 | 18.15 | 10.11 | 0.99 | 4.53 | 0.24 (12) | 0.12 | 1.67 (4083M) | 0.49 | 5.58G (7092) | 0.47 |
| w256 | t90 | 13.57 | 7.51 | 0.98 | 2.76 | 0.20 (13) | 0.10 | 1.58 (4207M) | 0.44 | 5.83G (7488) | 0.40 |
| w258 | t20 | 17.18 | 9.90 | 0.03 | 4.65 | 0.17 (7) | 0.11 | 1.76 (3898M) | 0.57 | 4.54G (5502) | 3.08 |
| w258 | t40 | 18.88 | 10.42 | 0.43 | 5.20 | 0.20 (9) | 0.12 | 1.94 (4192M) | 0.56 | 5.05G (6415) | 0.98 |
| w258 | t60 | 18.78 | 10.42 | 0.85 | 4.99 | 0.20 (8) | 0.12 | 1.65 (4410M) | 0.54 | 5.37G (6915) | 0.66 |
| w258 | t90 | 19.05 | 10.27 | 1.00 | 5.29 | 0.22 (7) | 0.12 | 1.71 (4507M) | 0.44 | 5.67G (7354) | 0.32 |

Swap: `w256` 4049 MiB max (24,339 maj faults; 29,825 reclaim / 1,678 compaction stalls); `w258` 1335 MiB (11,361 maj faults;
17,503 reclaim / 361 compaction stalls); `w254` dropped 3.02 GiB PSS t60->t90. `clean_fc` = `cgroup.file_kb - cgroup.shmem_kb`.
End: `cgroup.kernel_kb` 3.23/1.13/0.57 GiB, `pagecache.pressed_skips` 43,931/46,197/36,984, `critpath-1-1.bin` 1.2/1.5/1.3 GiB.

## 2. Owner audit and code sizing (no live title pools shrunk)

- **Driver (`other.anon`, 3.78-5.31 GiB):** matches `malloc.hblkhd` (5.64-5.83G, 7,353-7,488 blocks). `pipelines.live.total` = 3,803-4,069
  (`binary_bytes` 5.16-5.48 GiB); `cold_evict.rs` evicted 1,234 / reloaded 624 (w258). **Largest unverified cut:** `VICTORY_BINARY_SHARE=1`
  (`pipeline_binary/share.rs`, default OFF, `shared_held = 0` in all 3 runs) shares the 2 MiB `..._NVDICT_...` blob (2 distinct contents):
  **up to ~4.2-4.8 GiB** if driver shares, or **0** if it copies.
- **Title memfd (8.89-10.27 GiB) + VRAM tiles (2.20-2.36 GiB slab):** `phys.pinned_bytes = 10.11 GiB` (`chunk_forced_commit_bytes`
  7.39-7.56 GiB). `vram_tiles.punch_calls = 0`: `vram_tiles_punch.rs:41-53` disables hole punching under `VICTORY_PHYS_IMPORT` (imports pin
  pages, so punching frees 0 RAM and risks coherence). `cached.anon` (0.03-1.00 GiB) & `other.file` (0.43-0.71 GiB) stay whole.
- **mimalloc (1.58-1.94 GiB PSS; `mi_rss == mi_com` = 3578-4507 MiB):** `mi_process_info` reports commit in `cur_rss` on Linux.
  `XMemAllocDefault` routes all title `XMemAlloc` calls through mimalloc, so most of it is unprofiled title objects + Rust. Purge runs
  (`MIMALLOC_PURGE_DELAY=10`, `ARENA_EAGER_COMMIT=0`, `trim_thread_soon` every 2000 ms). Fixed Rust tables: `table_store` 96 MiB
  (2.68-3.82M evictions — do NOT shrink), `critpath` rings 1 MiB/thread (~105 MiB for 105 threads in w258), `stamp_index` ~12-20 MiB
  (91k slots), `stamp_memo_shared` 13 MiB, `orphan` 4 MiB (lazy), `dirty` 2.125 MiB, others <= 1 MiB each.
- **Already clean / non-host:** SPIR-V dropped after compile (`linked/parts.rs:56-62`); `pipeline_cache.loaded_bytes = 0`;
  `detile_buffer.scratch_bytes` = 48 MiB VRAM; `staging` ring default 128 MiB host-visible coherent RAM (`VICTORY_STAGING_MIB`, overflow 512 MiB).
- **glibc arenas (`other.arena`, 0.15-0.24 GiB, `fordblks` 6-40 MiB):** already capped by `victory_core::limit_arenas()`
  (`arena.rs:33,98-100`: `M_ARENA_MAX=4`, `M_MMAP_THRESHOLD`/`M_TRIM_THRESHOLD=64 KiB`).
- **Write-once / archive page cache (`clean_fc` 1.24-3.19 GiB at t20):** (1) `critpath-1-1.bin` writes 1.2-1.5 GiB with no writeback/drop;
  (2) `pagecache::drop_range_pressed` skipped 37k-46k DirectStorage reads while cgroup headroom >= 6 GiB, ignoring host `MemAvailable`.

## 3. Changes made (CPU-only, tested)

1. `crates/victory-core/src/pagecache.rs`: added `start_writeback_range` (`sync_file_range(SYNC_FILE_RANGE_WRITE)`, non-blocking;
   gated by `VICTORY_DROP_READ_CACHE=0`), `VICTORY_DROP_HOST_AVAIL_MIB` (default `0` = exact old cgroup-only path),
   `parse_meminfo_available_bytes`, `host_avail_cached` (100 ms), and pure `should_drop_pressed`.
2. `crates/victory-core/src/critpath/dump.rs`: pipelined async writeback + `POSIX_FADV_DONTNEED` after `DROP_AFTER = 1 s` on page-aligned
   `critpath-*.bin` chunks (gated by `VICTORY_DROP_READ_CACHE=0`), bounding cache to ~1 s (~15-20 MiB) instead of 1.2-1.5 GiB.
3. `crates/victory-hle/src/modules/dstorage/portable_reads.rs` (cross-area, 1 line): `pagecache::drop_range_pressed` in `bounce_read`.

## 4. Before -> expected after (with derivation)

| item | before | expected after | derivation |
|---|---:|---:|---|
| `critpath-*.bin` page cache | up to 1.2-1.5 GiB | ~0.02 GiB | ~1.35 GiB / 90 s = ~15 MiB/s × 1 s `DROP_AFTER` window |
| DirectStorage `clean_fc` at t20 | 1.24-3.19 GiB | ~0.2-0.5 GiB (`VICTORY_DROP_HOST_AVAIL_MIB=12288`) | removes 37k-46k `pressed_skips` while host < 12 GiB free |
| `other.anon` (`VICTORY_BINARY_SHARE=1`, unchanged) | 5.29 GiB | 0.5-1.1 or 5.29 GiB | **unproved**: up to ~2,165 × 2 MiB (4.2-4.8 GiB) if shared; 0 if copied |
| `vram_tiles` punch under `PHYS_IMPORT` | 2.20-2.36 GiB dup | 0 saved | imports pin all 42 chunks (`vram_tiles_punch.rs:41-53`) |

## 5. `MemorySwapMax=0` recommendation

**Keep `scripts/heavy`'s default `HEAVY_SWAP=4G` for now.** While the game peaks at ~19-21 GiB PSS + 1-3 GiB cache on a 31 GB desktop host,
`MemorySwapMax=0` only prevents swapping the *game*: global reclaim will push desktop/browser/T3 pages into swap harder and OOM-kill loads
at `MemoryMax=24G`. `scripts/load` already marks `> 1024 MiB` swapped as `SPEED VOID`. Use `HEAVY_SWAP=0` only as an opt-in benchmark flag;
revisit the default only if `VICTORY_BINARY_SHARE=1` brings peak PSS below ~15 GiB.

## 6. Not proved & next GPU checks

- Unit-tested on CPU only; `VICTORY_DROP_HOST_AVAIL_MIB` defaults to `0` (off). mimalloc (`XMemAlloc` vs Rust) needs a heap profile run:
  `VICTORY_HEAP_SAMPLE=256 VICTORY_MI_STATS=1`.
- GPU checks:
  1. `scripts/load mem-bshare VICTORY_BINARY_SHARE=1` — check `other.anon`, `malloc.hblkhd`, `pipeline_binary.shared_reused_bytes`.
  2. `scripts/load mem-cache VICTORY_DROP_HOST_AVAIL_MIB=12288` — check `t20` `clean_fc`, `pagecache.pressed_skips`, `perf memory`.
