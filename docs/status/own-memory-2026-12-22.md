# Our own host memory (2026-12-22, CPU only)

Read from `w232-pcf-quarantine` and `w213`, `w226`, `w220..w231`, plus the binary store on disk.

## Where it is (w232 at 90 s, PSS; other runs within noise unless said)

| owner | GiB | whose |
|---|---|---|
| title memfd (XMem pages) | 7.16 (10.2 in w213/w226) | title; not touched |
| other anon, mostly NVIDIA's `malloc` | 2.18 (4.73 w226, 4.87 w213) | driver, per live pipeline |
| mimalloc | 1.41 (1.61, 1.65) | ours and the title's `XMemAlloc`; **not attributed** |
| title anon | 0.97 | title |
| files | 0.38 | includes the 188 MiB unpacked-container file |
| glibc arenas | 0.16 | driver threads; already capped |

`mallinfo2` in every run: 5,8xx mapped blocks, **5.0-5.2 GiB** allocated by the driver. w232's 2.18 GiB of other anon
is the same allocation mostly swapped out (233 % of it), so it is cold.

## Finding: each stored pipeline carries the same 2 MiB, and the driver gets a new copy of it 2,165 times

* A store entry holds **two** binaries: the pipeline's code (tens of KiB) and one of exactly 2,097,152 bytes whose key
  reads `..._NVDICT_...`. In a sample of 228 entries there are **two** distinct contents (both under the *same* key).
* The store is 24,103 files, 53.8 GB; about 48 GB of it is those two blobs. A load reads 4.2 GB and imports
  2,165-2,184 entries, so `vkCreatePipelineBinariesKHR` makes ~2,165 objects holding 4.2 GiB of one content.
* The driver's host memory follows the imported bytes (w116: 1.13 bytes of `malloc` per byte; w232: 5.47 GB against
  4.76 GB of binaries behind the live pipelines).

## Cuts built

### 1. One `VkPipelineBinaryKHR` per distinct large binary: `VICTORY_BINARY_SHARE=1` (**default off**)

`pipeline_binary/share.rs`: a binary of 512 KiB or more is made once per content (XXH3, never the key), kept until the
device goes, and handed to every later create. At most 16 are kept. If a create with a kept object fails and the same
entry works with its own, sharing turns itself off for the run and the entry is not thrown out of the store.

* **Expected: up to ~4.2 GiB of driver host memory, or nothing.** It depends on whether the driver refers to the binary
  object or copies it into each pipeline; that cannot be read from the CPU. Measure before turning it on.
* Cost: one XXH3 of 2 MiB per import on the worker that imports: **158 us** (`the_cost_of_one_identity_of_a_two_mib_binary`,
  test build, best of 20, machine at load ~110), so ~0.34 s summed over a load's ~2,165 imports and nothing per frame.
  If the driver does share, it may also skip a 2 MiB copy per import (not measured).
* Off by default because it changes how the driver is called (this driver has already corrupted the heap on one
  `VK_KHR_pipeline_binary` call).

### 2. The unpacked containers are released after the boot pass: default on, `VICTORY_SHADER_KEEP_RELEASE=0` = old

The store prefetch hashes all 18,974 containers in `shaders.rpf.containers`, which left the whole 188 MiB file resident
for the run. It is now `MADV_DONTNEED`ed after the pass; the few thousand a load reads fault back from the page cache.

* **Expected: ~150-180 MiB of PSS** (clean file pages: the kernel could have reclaimed them under pressure, but they
  count in the soak's ceiling and in `VICTORY_STORE_PREFETCH_MAX_PSS_MIB`).
* Side effect: the prefetch reaches that PSS cap later and imports somewhat more entries at boot.

## How to prove cut 1 (GPU runner)

```sh
# seconds, no title: driver bytes per imported compute pipeline, share off then on
scripts/gpu env VICTORY_GATES=G18 __GL_SHADER_DISK_CACHE=0 cargo nextest run -p victory-vulkan g18_host_memory_per_pipeline --no-capture
# then one load against a plain one
scripts/load own-share VICTORY_BINARY_SHARE=1
```

* G18: `GATE G18 compute import share=false` vs `share=true`, `malloc ... B/pipe`. About 2,100,000 B/pipe lower = keep;
  unchanged = the driver copies, drop `share.rs`.
* Load: `footprint  driver host memory` and `other anon` in `report.txt`; counters `pipeline_binary.shared_held` (2),
  `shared_reused` (~2,160), `shared_reused_bytes` (~4.5e9), `import_failed` 0; no log line `sharing is off for this run`.
  Then default it on (`share::wanted_in`).

## Not built

* **mimalloc, 1.4-1.65 GiB.** No run has a heap profile, and the code shows no unbounded cache: translations are not
  kept in memory, stamp memos are ~1 MiB a thread, the shared table store is 96 MiB and fully used (1.9M evictions:
  halving it saves under 50 MB and costs restamps). One run would name it:
  `scripts/load heap VICTORY_HEAP_SAMPLE=256 VICTORY_MI_STATS=1` (not a performance run), read the `heap-sample` and
  `mi-stats` lines. No allocator setting was changed.
* Driver memory for code (~0.9 GiB) and computes primed but never bound (~0.4 GiB): see `driver-host-mem-2026-12-19.md`.

## Next cuts

1. **Store the dictionaries once on disk** (and hand `share.rs` the same buffer): 53.8 GB -> about 6 GB, and a load
   reads ~0.2 GB instead of 4.2 GB, which is page cache inside the same memory cap and part of `import_us` (60 s summed
   over threads). `VICTORY_STORE_COMPRESS` already uses the largest binary as a zstd dictionary but still decompresses
   it into every entry.
2. The heap profile above.
