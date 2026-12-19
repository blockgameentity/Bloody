# Footprint at 60 s: who owns `other.anon` 5.2 GiB and mimalloc 1.9 GiB (2026-12-19, CPU-proved only)

Question: a plain load sits at 19-20.5 GiB PSS by 40-60 s, so the 20480 MiB ceiling ends every diagnostic
capture before the world is on screen. Footprint of w140 side 2 at 60 s: host_pss 20.58 GB = title_memfd 11.34
(keep) + other_anon 5.56 + mimalloc 1.86 + title_anon 0.82 + files 0.66 + arenas 0.26 + heap 0.09.

## Attribution (measured vs inferred)

| owner | GiB at 60 s | how |
|---|---|---|
| **NVIDIA driver, glibc mapped chunks** (`other.anon`) | 5.0-5.2 (of 5.2) | **measured**: `smaps.t<N>.malloc.hblkhd` 4.29 GB @20 s, 5.20 @40 s, 5.34 @60 s (5,722 blocks) vs other.anon 5.17 GiB (w123, w135, w140 within 10 %). Rust allocates through mimalloc (names its VMAs), so an unnamed 1-32 MiB anonymous mapping is a glibc `malloc` of the driver. |
| of that, library parts (pre_raster + fragment) | ~1.7 | **inferred**: least-squares fit, 183 samples of 67 runs (w122..w140): hblkhd = 47 MB + 1.507 MB x parts + 1.170 MB x links + 2.683 MB x (compute + whole) |
| of that, links (fast-linked GPL pipelines) | ~1.0 | inferred (same fit; 883 links at w140) |
| of that, compute + whole pipelines | ~2.3 | inferred (same fit; 940 at w140) |
| mimalloc | 1.8 resident (`mimalloc_rss_mib` 3.5 GB is commit, not resident) | **not attributed**: owners unknown; `VICTORY_HEAP_SAMPLE` + `VICTORY_MI_STATS` (below) split it on the next run |
| pipeline-store prefetch | ~0 waste | measured: 421 of 1,203 planned imported (stopped at the PSS cap), all 421 reused by a bind; container copies tens of MB |
| stamp memo L1 + witness tables | ~1 MiB/thread each | read from code, tiny |

The fit is a model (collinear inputs): it reproduces the w140 sample to 0.03 GB and the test
`footprint_driver::the_fit_reproduces_the_w140_sample` pins it. The sum, not the split, is the measurement.

## What does not cut it, and why (no default changed)

- **Part eviction (`VICTORY_GPL_PART_KEEP`, off).** Potential 1.5-1.8 GiB if destroying a part frees its
  host memory. w122 side 4 (`=400`) died with SIGSEGV at 31 s in `libnvidia-glcore+0xe8592f` (fault address
  0x200204b7) just after 68 fragment parts were destroyed under live links: a driver use-after-free is the
  likely class. Not made default. Now measurable: counters `pipelines.parts.evict_freed_kib_*` and
  `evict_grew_kib_*` (glibc bytes before/after each destroy), and gate G20 phase 3.
- **Trim priming of computes.** `prime_hot_compute` queues the whole persistent book (1,103 primed, 860 made by
  20 s); the w140 run bound 718 distinct computes against 1,140 in the book: >= 140 made-but-unbound, about
  0.4 GiB, up to 1 GiB. A cut risks dropped dispatches on the first bind (async compile): not done blind.
- **title_memfd (11.3 GB)** includes import-forced commit (`phys.chunk_forced_commit_bytes` 5.8 GB @20 s):
  other fronts (`phys/trim.rs`, `phys/clip.rs`, `vram_punch`); the brief keeps it.
- mimalloc purge is already `MIMALLOC_PURGE_DELAY=10` in the soak; `arena.rs` collects per thread.

Honest result: **no cut >= 1 GiB is both safe and provable on the CPU**, so the 3 GiB target is not met here.
What this branch adds is the attribution that makes the next decision a measurement.

## What is new (all diagnostic, no default behaviour changed)

- `report.txt` / `report.json` `.footprint.driver` (harness `footprint_driver.rs`): `driver host memory X GiB =
  glibc mapped chunks (N blocks, P % of other anon); model by live pipeline: parts / links / compute+whole /
  unexplained; stored binary behind N live pipelines`, from `smaps.t<N>.malloc.*` and `own.pipelines.live.*`.
- `pipelines.parts.evict_{freed,grew}_kib_{pre_raster,fragment}` (`pipeline/linked/evict.rs`, via
  `counters/driver_mem.rs`): what each destroy gave back, when `VICTORY_GPL_PART_KEEP` is on.
- `VICTORY_MI_STATS=1` (alone or beside `VICTORY_HEAP_SAMPLE=256`): every 10 s the `heap-sample` thread logs
  mimalloc's own statistics table as `mi-stats ...` lines (live vs committed vs reserved per size class).
  With `VICTORY_HEAP_SAMPLE=256` it also logs the top-14 allocation sites (`heap-sample ...`).
- Gate **G20** (`gates/g20_driver_host_mem.rs`, opt-in): measures driver host KiB per compute, per library part
  and per link with real translated modules (each made unique by an `OpModuleProcessed`), and what destroying
  each gives back; phase 3 (`VICTORY_G20_DESTROY_PARTS=1`) is the crash-class check.

## How to verify (GPU runner)

Gate first (one device, no title; `__GL_SHADER_DISK_CACHE=0` is required or the driver's disk cache answers):

```sh
scripts/gpu env VICTORY_GATES=G20 __GL_SHADER_DISK_CACHE=0 cargo nextest run -p victory-vulkan g20_driver_host_mem --no-capture
```

Read the `GATE G20 INFO` lines: KiB per object made and the malloc/RssAnon change when the object is destroyed.
If "links destroyed" and "parts destroyed" give back ~their made size, destroying frees (then eviction is worth an A/B);
if it gives back ~0 the driver keeps the memory (glibc `malloc_trim`/arena behaviour included: compare RssAnon).
Only after that, and only if phase 1-2 are clean, run `VICTORY_G20_DESTROY_PARTS=1` once (crash class; read first).

Footprint run (plain load, one run):

```sh
scripts/gpu env VICTORY_PIPELINE_STORE=binary VICTORY_RAYTRACING=off VICTORY_COUNTERS_AT=20,40,60 \
  VICTORY_HEAP_SAMPLE=256 VICTORY_MI_STATS=1 VICTORY_STORE_PREFETCH_MAX_PSS_MIB=7680 \
  ./target/release/victory-soak --window --for 75 --max-rss 20480 --out target/loop/<name> -- ./target/release/victory run <title.exe> --execute
```

Read the `footprint  driver host memory` line, `.footprint.driver` in `report.json`, and the `heap-sample` /
`mi-stats` lines in `run-*.log` (mimalloc live vs committed; the top sites name mimalloc's 1.8 GiB).
Zero-code A/Bs that may move the driver's number: `__GL_SHADER_DISK_CACHE=0` (disk-cache copy held in host
memory?), `VICTORY_CAPS_MASK=pageable_device_local_memory`.
