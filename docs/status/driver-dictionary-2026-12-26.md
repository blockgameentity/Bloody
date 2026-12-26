# 5 GiB of host memory and ~100 GB of disk were copies of one driver dictionary (2026-12-26)

- NVIDIA 620.85 trains a 2 MiB zstd dictionary from its own disk cache and compresses pipeline code with it. Every pipeline captured
  into our binary store then carried the dictionary (key `..._NVDICT_...`), and every pipeline made from the store kept a copy in
  host memory: ~2.15 MiB each (fit over 512 samples of 134 runs, r2 0.997), ~5 GiB with the 2,586 pipelines of w314.
- Same 28 compute programs of the title, 32 entries, `victory translate --warm-pipelines` into an empty store:

  | driver disk cache | store | largest entry |
  |---|---|---|
  | on, the title's (966 MB) | 59.3 MB | 2,160,659 B |
  | `__GL_SHADER_DISK_CACHE=0` | 0.84 MB | 84,506 B |
  | on, empty folder | 0.84 MB | 84,505 B |

- Gate G32 (`target/loop/g32.txt`): an entry without the dictionary costs 107 KiB of malloc (compute), 42 KiB (library part).
- Fix: `victory` turns the driver's disk cache off when the binary store is asked for (`pipeline_binary/driver_cache.rs`).
  `VICTORY_DRIVER_DISK_CACHE=1` = old; a `__GL_SHADER_DISK_CACHE` of the user stands. The store's identity says so, so this is a
  new store directory and needs one full warm. `warm-state-4`.
- **Not measured yet:** host memory of a game load, and whether anything we create outside the store now compiles where the
  driver's cache used to answer.
