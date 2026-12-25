# The title's descriptor heaps were in the BAR window (2026-12-25)

- **Symptom:** ~68 % of the title's own samples on its job threads stood in its descriptor-table fill (`+0x4d9efd0`, `+0x4eec8e0`),
  about 0.7-1.4 us a descriptor. Not page faults (w266), not ordinary cache misses (w267).
- **Cause (w268, `perf record -d -e mem_load_misc_retired.uc/upp`):** ~90 % of the thread's *uncached* loads are the two `vmovups ymm0,[rax]`
  of that loop; every address lies in 128-512 KiB maps of `/dev/nvidia0`. `CreateDescriptorHeap` used `Memory::zeroed` ->
  `Mirror::new` (`Class::Upload` = `DEVICE_LOCAL | HOST_VISIBLE`) since `f81652df` (2026-12-02): each read a PCIe round trip.
- **Fix:** `Memory::for_descriptors` -> `Mirror::cached`: `HOST_CACHED` system memory with a device address. `VICTORY_DESC_HEAP_CACHED=0` = old.
- **Measured, w270 against w261 / w267:** fill loop 29.6 % -> 0.5 % of guest-24; uncached loads of all job threads -> 0; title code on the
  critical path 20.5 / 19.5 -> 10.6 ms/frame. **Frame time unchanged** (+2.6 / -1.1 % at the same scene; two plain runs differ by 2.3 %):
  the GPU is 89 % busy, its share of the path grew by as much. The 19.2 ms "title floor" of w257 held this stall and is void.
- w269 died at 62 s in `vkAllocateMemory` (image block): the kernel answered `NV_ERR_NO_MEMORY` and the driver used the null (`glcore+0xa9c057`).
  Host memory, not this change (same kernel lines on 2026-12-24). w270 ran with `VICTORY_DROP_HOST_AVAIL_MIB=12288` and finished, 4 GB in swap.
- **Method worth keeping:** `perf stat -t <tid> -e cpu_core/mem_load_misc_retired.uc/u` finds any CPU read of device memory in a second.
  Needs `-m 32` for `perf record` (mlock limit) and one thread at a time.
