# Host memory owners at the 20 GiB PSS ceiling (w103..w112, read 2026-12-19, CPU only)

Source: `counters-1-1.json` `smaps.t20/t40/t60[/t90]`, `phys.*`, `cgroup.*`, `w109-prof/profile-maps.txt`.

## Breakdown (PSS GiB; w108 at 60 s = 19.51; plain runs w105/w110 are within 1 GiB)

| owner | t20 | t40 | t60 | what it is |
|---|---|---|---|---|
| memfd (title XMem pages) | 8.9 | 10.6 | 10.4 | = the imported phys chunks: `phys.pinned_bytes` 11.125 GB = 10.36 GiB, `cgroup.shmem_kb` 11.13 GB. 43 chunks, identical in all six runs |
| other.anon | 3.6 | 4.9 | 5.0 | 700-1000 unnamed host-range mappings of 1-32 MiB (241 of 8-32 MiB = 2.85 GiB, 506 of 1-8 MiB = 1.6 GiB), fully resident |
| mimalloc | 1.8 | 2.4 | 2.5 | our Rust heap (plain runs 1.6-1.75; `-pic`/`-face` runs carry dump buffers) |
| title anon | 0.2 | 0.6 | 0.8 | title VirtualAlloc heaps |
| files / glibc heaps | 0.6 | 0.9 | 0.7 | |

## Findings
1. **memfd is not "title working set growing", it is the chunk import.** Every run ends with 43 chunks, 11.125 GB pinned, 7.5-7.9 GB of it
   `chunk_forced_commit` (not resident when imported; the driver faults the whole range in, G6). Plateau 10.6 GiB from 40 s on in every run
   that reached the world early. Differences between runs are timing only: w103 (world at 69 s, CPU-bound, pre `ddf24f6d`) imported later
   (4.4/5.8/8.1 GiB) and then *fell* to 5.7 GiB at 90 s while the title freed loading-phase pages; w105/w108/w110/w112 hit the plateau at 40 s.
2. A chunk is the whole 256 MiB of the *backing*, mapped by the title or not (`phys::plan` uses `run.size`, not the run). Pages the title has
   allocated but never mapped, or mapped and never written, become resident anyway. How many is **not measurable from existing data**
   (resident-before-import is only a total). A smaller chunk is not a fix: a view crossing a chunk edge is cut to its first chunk
   (module doc, "Known limit"; the 174 MB instance buffer), the same failure class as the VRAM pool cut.
3. **other.anon is not pipeline count and not Rust.** mimalloc names its mappings and the global allocator is mimalloc, so the unnamed host-range
   mappings are glibc `malloc` / driver `mmap`. Pipelines made from binaries are 2065-2183 in every run, but other.anon is 1.6 GiB (w103 at
   90 s) vs 5.0-5.3 GiB (w105+); the 1-8 MiB / 8-32 MiB counts are ~350/172 at 20 s in all runs, before most pipelines exist, and grow only
   +65 and +150 by 60 s. `store_prefetch` imported 293-359 parts (driver memory ~0.6 MiB each = ~0.2 GiB) and our binary data is dropped after
   `vkCreatePipelineBinariesKHR` (`import.rs`, "none kept"). RETAIN_LTO is already off with the binary store.
4. The soak's 20 GiB PSS stop fires well before the cgroup (`cgroup.current_kb` 24.1 of 25.2 GB at the end of w108: 9.7 anon + 11.1 shmem +
   2.0 plain file cache + 0.7 kernel), so the file cache (pack reads, 2.8 GB dropped by `pagecache`) is the other side of the same budget.

## Not done, and why
No cut. memfd is the title's physical set (the console budget is 13.5 GB; it maps 12.3 GB) and shrinking live pools is excluded; the part that is
only import-forced is unmeasured; chunk shrinking is unsafe (2). The unnamed anon owner is unidentified, so a cut would be a guess.

## Added: a sample that names the owners (runtime, read only)
Each `smaps.t<N>` sample now also records:
- `malloc.*`: glibc `mallinfo2`. **hblks/hblkhd equal to the 1-32 MiB mappings (~750, ~4.5 GiB) means library `malloc`; hblks small means the
  driver's own mmap.** `fordblks` is free memory glibc keeps.
- `anon_sig.<class>.{n,pss_kb}` and `anon_top.<i>.{addr,mib,pss_kb,head}`: those mappings by first bytes (spirv/zstd/elf/zero/text/other).
- `own.*`: counters of our holders at the sample's moment (imports, chunks, tiles, textures, dstorage writes, pipelines, cgroup) for growth-vs-owner.
- `chunks.{count,bytes,resident,zero,zero_granules}`: residency of the live chunks by `mincore`; `VICTORY_PHYS_ZERO_CENSUS=1` also reads every resident
  page and counts all-zero 4 KiB pages and all-zero 64 KiB granules (1-2 s per sample, off by default). `zero` = resident pages nobody wrote since the
  import faulted them in = the most a lazier import could return.

## GPU check (one load, windowed, plain)
```
scripts/gpu env VICTORY_PHYS_ZERO_CENSUS=1 VICTORY_COUNTERS_AT=20,40,60 VICTORY_PIPELINE_STORE=binary VICTORY_RAYTRACING=off VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1 \
  VICTORY_STORE_PREFETCH_MAX_PSS_MIB=7680 ./target/release/victory-soak --window --for 75 --max-rss 20480 --out target/loop/w113-owners -- ./target/release/victory run <title.exe> --execute
```
(same switches as w110 plus the census; `--max-rss 20480` max.) Read `smaps.t*.malloc.hblks/hblkhd`, `anon_sig.*`, `chunks.zero*` in `counters-1-1.json`.
Decision table: `chunks.zero` large (>2 GiB) -> work on lazy/clipped chunk import; `malloc.hblkhd` ~ other.anon -> a library mallocs it, `anon_top.head`
names what; hblks small -> NVIDIA's own mmap, A/B `VICTORY_STORE_PREFETCH=0` and `VICTORY_GPL_RELINK=0` against `own.pipeline_binary.hits`.
