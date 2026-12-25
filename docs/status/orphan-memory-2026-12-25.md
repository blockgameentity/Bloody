# Memory freed under a running shader, and used pipelines that were dropped (2026-12-25)

CPU-proved; not yet seen on a load.

## 1. The guard's memory is freed by one rule now (`victory_vulkan::guarded`, `remap_orphan.rs`)

- w266 (async compute) lost the device on a read of `0x5f0c60000` by a meshlet-culling dispatch on the compute lane. The page lies
  in a 2 MiB import made six seconds before (`0x5f0c20000`). The import must have been freed while the guard's table still let it in.
- The retire rule itself waits for both lanes and for the published table. The hole is beside it. An import is reference-counted.
  A retired entry that finds another owner (a lookup's clone in `device_address_covered`, a detile's pin, a shadow's reader) gives up
  only its own count. If that owner then lets go last, its plain drop freed the memory at once, still listed, with shaders running.
  `keep_pins` closed this for detiles (`w193-hair`); every other owner was open.
- Now the destructor decides. Imports (`Held`) and device heaps (`DeviceHeap`: shadows, pool chunks) dropped while still listed go
  back to the retired list, and wait as for any retire. Counter `remap.orphans`: 0 means the path was never taken.
- That this is what hit w266 is likely, not proved: the logs of that run do not say who dropped the import.

## 2. Async compute stays off

w266: 6.0 ms/frame on the compute lane, 4.0 ms of it beside graphics, but 10.2 ms/frame in which the GPU had nothing queued. The title's
lists wait for labels that later submissions write, so the console's order holds queues back. It was 6.5-10 % slower at the same scene.
The most it could give is about 4 ms of 36. Not worth a load before the holds are gone.

## 3. Graphics pipelines a draw has used are kept (`VICTORY_PIPELINE_KEEP_USED`, default on, `=0` = old)

`cold_evict` dropped idle graphics pipelines as it did compute ones (`lost-dispatch-2026-12-25.md`). w289: 1,136 dropped, 905 of them
used before, 547 made again (compute included), 1,738 graphics binds of nothing. Draws are lost until the pipeline is back. Longer waits at submission (w289: 300 ms)
did not help: 2,052 -> 1,738. Read on the next load: `null_binds.graphics` and `pipeline.cold_reloaded` down; `other.anon` and host PSS for the cost.
