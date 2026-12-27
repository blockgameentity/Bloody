# Our own heap: a function table in every object (2026-12-27)

Read from the counters of `blood-v4-main`; sizes from `rustc -Zprint-type-sizes`. CPU-proved only, never loaded. No switch: the layout of
our structs changes, nothing they do.

## Cut

| struct | bytes before | after | live in that run | saved |
|---|---|---|---|---|
| `target::Target` (map value) | 624 | 272 | 48,314 (`image.live`) | 17.0 MB in full map slots, more with the empty ones |
| pipelines and pipeline parts (`Pipeline`) | 1,680 | 48 | 4,867 (`pipelines.live.total`) | 7.9 MB |
| host imports (`mirror::Held`) | 1,672 | 40 | 1,154 (`vk_import.mirror.n`) | 1.9 MB |
| `resource::Resource` (one a title resource) | 1,848 | 216 | not counted until now | 1.6 MB a thousand |
| `Buffer`, `Mirror`, `ShaderModule`, `Layout`, `Fence`, `Timeline`, ... | 1,648 - 1,704 | 16 - 72 | not counted | 1,632 bytes each |

Known total: 26.8 MB (25.6 MiB), computed, not measured. The next run says what the resources are: `resource.{live,live_bytes}` (times 7.56 = what
they took before).

- `ash::Device` is a handle and 204 function pointers *by value*. Every wrapper that destroys its own Vulkan object cloned it. They hold
  `device::DeviceTable` now, a reference to one copy found by content (`victory-vulkan/src/device/table.rs`). A new wrapper should too.
- The two depth twins in `Target` are boxed: a handful of targets have one.

## Seen, not cut here

- **Tile upload buffers kept by threads: 168.9 MB (161 MiB) at the end, equal to their peak**, the largest named piece of our heap.
  `VICTORY_SCRATCH_POOL=1` (exists, off) bounds them to 32 MiB plus 256 KiB buffers a thread: about 129 MiB less. It needs one load.
- The fall of the mimalloc PSS from 1.58 GiB (40 s) to 1.17 (90 s) is swap (0.55 GiB), not memory given back: 1.72 GiB at the end.
- `heap_roots` `seen`: 19.9 MB written whole for 1,245,184 slots, 341,783 of them ever used. 14 MB to win if "done" were the zero state;
  that is a change of the Blood scan kernel.
- `critpath` rings 43 MB: only with `VICTORY_CRIT_PATH=1`. Root-table array 24 MiB: must not shrink (`table_store`).
- Command streams: 88 bytes a command, at most 4,096 kept a list: already bounded.
- Pipeline binaries: 352 MB in the driver for 4,867 live pipelines, not our structs.
- **VRAM is live data.** Tile slabs: 2,048 MiB for 31,341 live tiles (1,959 MiB), 1,736 for 1,715 at 90 s; shadows: 595 MB for 583 MB in
  use. Slack 21-105 MB, and it is the room the next promotion takes.
- About 1.4 GiB of the Rust heap has no name in the counters. `VICTORY_HEAP_SAMPLE=256 VICTORY_MI_STATS=1` on a load gives it one.
