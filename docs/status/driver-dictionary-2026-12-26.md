# 5 GiB of host memory and ~100 GB of disk were copies of one driver dictionary (2026-12-26)

- NVIDIA 620.85 trains a 2 MiB zstd dictionary from pipelines it has compiled and compresses later code with it. Every pipeline
  captured into our binary store then carried the dictionary (key `..._NVDICT_...`), and every pipeline made from the store kept a
  copy in host memory: ~2.15 MiB each (fit over 512 samples of 134 runs, r2 0.997), 5.19 GiB in w331.
- **Two sources.** (1) The driver's disk cache: with it on, every pipeline of a process has the dictionary. (2) The process itself: after
  300 to 400 compiled pipelines. The driver offers no switch (`pipelineBinaryInternalCache` and `...CacheControl` are false,
  `CompressedData` is true).

  | warm into an empty store | files | store | with the dictionary |
  |---|---|---|---|
  | 28 compute programs, disk cache on | 32 | 59.3 MB | - |
  | the same, `__GL_SHADER_DISK_CACHE=0` or an empty folder | 32 | 0.84 MB | 0 |
  | 700 random lines of the book, disk cache off | 767 | 840 MB | 366 |
  | the same, this fix (3 processes) | 767 | 82 MB | 0 |

- Gate G32 (`target/loop/g32.txt`): an entry without the dictionary costs 107 KiB of malloc (compute), 42 KiB (library part).
- **Fix** (`pipeline_binary/driver_cache.rs`): with the binary store `victory` turns the driver's disk cache off, the store refuses an entry
  that carries the dictionary, and `victory translate --warm-pipelines` goes on in a fresh process (`exec`, same pid, `round N done` lines)
  as soon as one appears; big programs are compiled last. `VICTORY_DRIVER_DISK_CACHE=1` = old; a `__GL_SHADER_DISK_CACHE` of the user
  stands. The store's identity says so: a new store directory, one full warm, `warm-state-4`.
- **Not measured yet:** host memory of a game load; whether a load that makes thousands of pipelines *from* the store trains a dictionary too;
  whether anything made outside the store now compiles where the driver's cache used to answer.
