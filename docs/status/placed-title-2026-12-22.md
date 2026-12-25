# Title pages straight in video memory (`VK_EXT_map_memory_placed`), 2026-12-22

CPU only; no GPU run. Verdict: **the idea works for one arena, not for title memory in general, and no frame-time gain is
shown yet.** Run gate G24; build step 1 (the write-combined heap) only if it passes. No runtime behaviour changed; one
counter family and one opt-in gate were added. Read `placement-2026-12-22.md` with this.

## The title's memory (w232 `counters-1-1.json`, `run-1-1.log`)

| reservation (protect/attr) | size | what it is | CPU access | aliases | placed map? |
|---|---|---|---|---|---|
| `2404/283`, `0x732d500000` | 2,199 MiB | write-combined heap, anonymous commit | writes; reads **unmeasured** | one view (inferred: no section maps make it) | **yes, one object** |
| `2404/23` | 3,378 MiB of VA, 895 MiB of pages | alias pool | none (vodka's analysis) | many | no: an object maps once. It needs no CPU map at all |
| `2004/23` | 6,236 MiB | streaming pool | DirectStorage writes, title cached reads | many | no (cached reads over BAR) |
| `22004/183` x3 | 2,331 MiB | cached heaps | reads and writes | | no |
| `2404/27`, `8404/27`, `1404/27` | 76 MiB | fixed `0xf4..` ranges (descriptor heap etc., inferred from sizes) | written, and read by our stamping | | no |

By class: write-combined 2.87 GiB of pages shown, 10,575 of them with 43,341 extra views (693 MiB; these fit the
pool's 895 MiB, not the heap, but the counters are not per arena). Cached: 8.56 GiB shown, 51,755 aliased pages.
Section remaps (78k `shared_over_nothing` calls) do not touch the anonymous heap.

Our own reads of write-combined-class memory over the run, which become BAR reads where they hit the heap:
detile 2,166 MiB (757 calls), mapped-texture compare 769 MiB (206), upload 22.5 MiB. Not split by arena.
Descriptor reads (1,812 MiB) are on the `0xf4..` ranges and stay on the host.

GPU: 687 MB read and 141 MB written over PCIe per frame (view lengths, an upper bound). 585 MB of the reads are
`banned` or `cooling`, both caused by CPU writes. **But that run also counted dispatches a policy drops** (ray tracing off,
1.10M drops; three of the four big `banned` readers are dropped `bvh_skinning` kernels), so part of those MB never crossed
PCIe. The census now keeps dropped dispatches apart (`placement.skipped.*`). For the seven kernel families in `VICTORY_PLACEMENT_KERNELS`, every
`host.*` view in the log lies in the `2404/283` heap (distinct views: reads 41 MB, writes 19 MB), beside 1,822 MB
of tile views and 108 MB of shadow views of the same heap; pool views are pool, and no host view is in a cached arena.
Those are distinct views, not traffic. `placement.mem.<wc|cached|other>.<read|write>.<vram|host>_bytes` (new) splits
the traffic by class on the next run; `wc` host bytes are the heaps this design moves (the pool counts as VRAM
only when it is served from VRAM).

Churn that exists because of the two copies (120 s): 52,626 tiles promoted, 22,155 demoted, 3.8 GB uploaded,
0.67 GB read back. How much of it is the heap is not recorded.

## The hard parts

- **One mapping per memory object.** Aliased pages cannot be served. The heap has one view. The pool has no CPU
  side, so it wants born-in-VRAM plus the sparse window, not a placed map. A second import of one allocation
  (opaque fd) might give a second view; not tried, not needed for the heap, and too close to G3 to try casually.
- **Scatter and remaps** only matter for section-mapped arenas. One object per 64 KiB page costs one allocation and
  one VMA each (2.87 GiB = 47k); G24 measures it, the design does not depend on it.
- **One device address range** needs no sparse binding here: one memory object, one buffer, `device = base + (va -
  arena)`, one `IMPORTS` entry, so views never cross a seam. If G24 says a sparse buffer accepts type 4, the heap
  could also live in the window at `va + constant`.
- **CPU reads of BAR** are uncached. x86 has no write-only page, so a fault can see the first access to a page but
  nothing after it: a read detector cannot run in production, and sending 2.2 GiB back at run time is not worth
  building. The title asked for write-combined memory; the live A/B plus `--profile-threads` shows a reading loop.
- **Kernel paths.** A driver mapping refuses `get_user_pages`: `process_vm_readv` (value waits, `host::read_into`)
  is expected to fail on it. G24 reports it, with `pread`/`pwrite`, `mprotect`, `madvise`.
- **Locked operations** on write-combined memory are bus locks. If the title does interlocked writes in the heap,
  Linux may throttle it (`split_lock_mitigate`). G24 times `lock add`; a run must check `journalctl -k` for `bus_lock`.

## Gate G24 (main agent, when the GPU is free)

```sh
scripts/gpu env VICTORY_GATES=G24 VICTORY_G24_BIG_MIB=2304 cargo nextest run --release -p victory-vulkan g24_ --no-capture
```

`scripts/gpu` enters the dev shell itself. It uses at most about 2.6 GiB of VRAM. Read the `GATE G24 INFO` lines (BAR heap
size; 2,048 scattered 64 KiB objects; one heap-sized object) and the verdict. It skips without a `DEVICE_LOCAL |
HOST_VISIBLE` heap of twice the object (no resizable BAR). CPU proof (`g24_cpu`): the address plan of all three parts
stays in bounds, and `spirv-val` accepts the transform.

**Why it cannot fault the way G3 did.** G3 exported ReBAR memory as a dma-buf and mapped that file itself, a second CPU
mapping the Vulkan driver did not make, and the GPU raised an MMU fault. G24 enables no external-memory extension, exports
and imports nothing, and maps each allocation exactly once with `vkMapMemory2`, the path G1 and G2 test. That removes G3's
mechanism; it is not a proof that no other fault exists. One thing is new: part C, if the driver accepts type 4 in a sparse
buffer, gives 64 KiB of the heap a second *GPU* address (the sparse bind, as G12 does with device-local memory) and uses
only that address while bound. Every GPU address the shaders get is inside a bound range.

## Step 1, if G24 passes: `VICTORY_WC_VRAM=1` (off by default, not written yet)

At the `2404/283` commit: reserve as now (below 2^40), allocate one type-4 object, map it placed, zero it, enter it
in `IMPORTS`. Keep the range out of `anon_memfd`, `phys::place`, tiles, shadows, devmem and prefault. Release: unmap
after the GPU is past it. Decommit: zero in place. DirectStorage and copies write through the mapping. Our reads of
the range use `MOVNTDQA` copies (or a GPU copy to cached staging for detile), and every `process_vm_readv` path asks
the range first. A section map over the range is an error that names itself.

**Go** if G24 shows: a 2.2 GiB placed map with BAR1 charged about its size; `movntdqa` at 1 GB/s or more (2.9 GB of
our reads then cost under 3 s of a 120 s run, on worker threads); and `lock add` below a few microseconds.
**No-go** if a streaming read is in the low hundreds of MB/s, or the live run shows title threads stalled on loads.

## Estimate (not measured)

- GPU: **0 to a few ms/frame** of 59.5; no gain is claimed. `placement-2026-12-22.md` finds the named host readers that run
  cost under 1 ms/frame in all (work included), and GPU time did not move when `cooling` went from 128 to 292 MB. The one
  result for moving buffers to VRAM (a replay, 2026-12-10, 41 % less GPU time) moved all title memory, long before tiles.
  The one card-level PCIe sample (878 MB/s received, another run) also implies little traffic.
- CPU critical path: **up to 1.5 ms/frame** (w232: `lock.reg.remap` 1.27, `wait.tile_gate` 0.33, both only partly
  from this heap) plus some of the `mmap_lock` stalls. Stamping does not get cheaper.
- Memory: VRAM +2.2 GiB, less the heap's tile and shadow copies (all tiles live are 1.86 GiB); host -2.2 GiB of
  memfd and pinned import at most. One copy instead of two.

## Fallback

Stay on today's memfd import (plus tiles) without `memoryMapPlaced`, without a ReBAR heap far larger than the arena,
on unified memory (the Deck: the host pages are already the one copy), on cards under about 12 GB (the 6 GB budget
is already at 158 %), or when the allocation or the placed map fails.

## Result of G24 (2026-12-25): no

CPU reads of placed video memory run at 55 to 79 MB/s and a locked add takes 25 us; `counter-luck-2026-12-25.md` has the figures.
