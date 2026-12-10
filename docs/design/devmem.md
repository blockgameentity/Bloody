# Title buffers in GPU memory (`VICTORY_DEVMEM`)

Status: design + CPU-side prototype (`crates/victory-devmem`, 14 unit tests;
`victory-gpu/src/devmem.rs` census glue). Default off. Nothing here has run on the
GPU. Numbers marked (est.) are estimates, not measurements.

## 1. Why, and the target

Every title buffer (UAVs, constants, vertex/meshlet data, indirect args, root
targets) is the title's own host memory imported zero-copy (`resource::IMPORTS`,
`phys.rs` 256 MiB chunk imports). Every GPU access to it crosses PCIe. A replay with the
captured memory in plain VRAM cut GPU time 41 % (tiny dispatches ~50x faster).

Target (user, 2026-12-10): beat the console, **120 fps = 8.3 ms/frame**. So: the GPU reads
title buffers at VRAM speed in steady state; CPU-visible paths only where the title writes
from the CPU; no per-frame bulk copies; dirty-range uploads only.

## 2. What the counters say (crawl-1, 100 s world load, `counters-1-1.json`)

| fact | value |
|---|---|
| title physical pages imported and pinned (`phys.pinned_bytes`) | 7.48 GB (cached 6.65 GB, write-combined 0.78 GB) |
| import windows live (`import.live_bytes`, aliased windows count twice) | 12.1 GB, 117 windows; 60 M table hits |
| one physical allocation of 6.54 GB (`phys.alloc.380`), one of 0.94 GB (`.280`) | the title's GPU heaps |
| textures: made 5.4 GB, live 4.27 GB (already VRAM images) | not part of this design |
| process VRAM at end / total | 9.5 GB / 24 GB: ~12 GB of headroom for devmem + driver |
| title CPU writes into cached pages by DirectStorage (cumulative) | 8.56 GB (streaming, one-off per page) |
| descriptor reads by our host (WC heap) | 1.97 GB cumulative, heap = 1.245 M x 32 B = 38 MiB |
| indirect calls: mesh 188 k (14 k non-zero), dispatch 124 k (25 k non-zero) | arguments are GPU-produced |
| capture frame 15216: memory ranges the frame names | 9394 ranges, 6.4 GiB; root-target spans 767 MiB (293 changed mid-frame); guard table 64 ranges = 10.4 GiB of device VA |

### Classification (what each class is, size (est.), where it goes)

| class | members | est. size | placement |
|---|---|---|---|
| **GPU-only** (GPU writes, title CPU never touches after init) | culling output, meshlet/instance lists, indirect-arg buffers, UAV scratch/ping-pong, G-buffer-adjacent buffers | 1-3 GB (est.; the 6.5 GB heap is mostly textures' source pages and these) | VRAM, same device addresses; CPU trapped |
| **CPU-written, GPU-read** | constant buffers, per-frame instance/skin/transform data, vertex/index streaming, root-parameter targets, descriptor tables | 20-80 MiB written per frame (est.), 0.3-1 GB resident | VRAM copy + dirty-range upload; small hot rings stay ReBAR-mapped |
| **CPU reads back** | queries, readback buffers, occlusion results, CPU-visible counters | tens of MiB | stays host (zero-copy) or trap + readback |
| **Cold** | texture source pages after the VRAM upload (DirectStorage destinations), unreferenced remainder of 256 MiB chunks | likely the largest share of the 7.5 GB (est. 3-4 GB) | not GPU memory at all: stop importing them (lazy per-granule import) |

The census (section 5) turns every (est.) into a measurement. It cannot see UAVs reached
through the bindless resource heap (the culling kernels are exactly that): that is the main gap
(see 3.1).

## 3. Design

Everything is tracked per 64 KiB granule (the console page; `GRANULE`).

### 3.1 Classifier (ledger + policy)

`victory-devmem::ledger`: per granule `gpu_writes`, `gpu_reads`, `last_cpu_touch`, cache class
(WC reservations are CPU-written by definition and never GPU-only). `Kind` = Cold / GpuOnly /
CpuWritten / Shared / ReadMostly. A CPU touch older than `quiet_frames` (120) is forgiven (init).
`policy::candidates`: >= 8 GPU writing submissions, quiet, coalesced into runs >= 256 KiB, longest
first, cut to the budget (`VICTORY_DEVMEM_MAX_MIB`, default 4096 MiB; BAR1 is never used for this).

Inputs, in order of cost:
1. Root-resolved UAV/CBV/SRV ranges per dispatch (`taint::written_and_read`; table UAVs exact, root
   UAVs capped at 16 MiB). Implemented. Misses bindless UAVs.
2. **Guard-side bitmap** (planned): the pointer guard already sees every guarded access; with a
   VRAM bitmap (1 bit per 64 KiB of the 2^40 window = 2 MiB per 1 TiB... only the imported
   ranges: ~0.2 MiB) and an `OpAtomicOr` on stores, the GPU itself reports which granules it wrote/read.
   Census-only build (`VICTORY_DEVMEM=census` + guard variant), keyed in the shader caches; cost
   is one atomic per guarded store, so it is a measurement mode, not a default.
3. CPU side: see 3.3 (write tracking) and 3.2 (read trap). Our own host reads (`read.detile`,
   `read.descriptor`, `heap_scan`) are CPU touches too and must be reported to the ledger.

### 3.2 GPU-only ranges in VRAM at their own addresses

Placement = a window of a device-local arena heap entered in `IMPORTS` as
`(buffer, device, into)` -- the same tuple `phys::hold_chunk` already uses, so
`device_address_of`, `import_covers`, the guard table and the root publish path need no change.
`victory-devmem::arena` is the bookkeeping (fixed-size heaps, first-fit, budget, title address ->
(heap, offset)). Heaps are `DEVICE_LOCAL` and **not** `HOST_VISIBLE` (the replay's `DeviceHeap`,
commit 94550972: no BAR1 charge, staged 64 MiB copies).

Two ways to keep addresses already handed to the GPU valid:
- **A (first, no new machinery):** replace the window like a remap does
  (`retire_imports` + `hold_chunk`-style entry + `heap_roots::on_import_retired`, which restamps
  descriptors). Addresses change, so the move happens at a submission boundary, with the old
  window retired through `remap::retire` (freed once the GPU is past it). Stale device addresses
  stored *inside title memory* by earlier stamps are exactly what the restamp path already handles.
- **B (stable addresses):** G7 `VICTORY_SPARSE_WINDOW`: the title window is one sparse buffer
  (device address = base + (va - origin), one constant offset); placement is a
  `vkQueueBindSparse` rebind of the granule from imported host memory to device-local memory.
  No restamp, and the guard's table collapses to one range. G7 passed (reads, writes, CPU round
  trip exact on NVIDIA 595) but has never run in a game; a bind is a queue operation (wait on a
  fence today: batch binds per frame). Phase 2.

Moving: `Upload` (host -> VRAM staged copy on the transfer path, before the first submission that
uses the new address), then protect the title's views.

**CPU trap**: the XMem books know every view of a backing page (`phys.aliased.*extra_views`:
43 k WC, 68 k cached). After upload, every view of the granule is `PROT_NONE` (our own host reads
use the chunk's separate private mapping, which stays accessible, so tests and `compare` still
work, but must be treated as a CPU touch). The first title access faults in the existing SIGSEGV
region handler (`victory-linux::fault`, 64 KiB `Guards`); the handler cannot allocate or talk to
Vulkan, so the faulting thread parks on a futex while a service thread executes
`Coherence::cpu_touch` actions: wait for the timeline value of the last submission that wrote the
granule (the title already waited its fence before reading, else it races on the console too),
`Readback` (staged VRAM -> host, through the chunk mapping), unprotect all views, `Rehost`
(window back to the host import, restamp). The access then retries.

Failure modes and breakers (`victory-devmem::coherence`, tested): a granule demoted twice is
pinned to the host for the run; more than `storm` (default 64) demotions in one frame turns
the whole feature off and evacuates (`evacuate()`); a touch during an upload aborts it (host copy
stays the truth); a late "uploaded" never resurrects an aborted promotion. A fault storm would
cost ~20-50 us per demotion plus the copy, so the budget is "less than one demotion per frame on
average" and the counter `devmem.demotions` is the first thing to read.

### 3.3 CPU-written, GPU-read ranges: dirty-range uploads

Resident VRAM copy + mirror of the host pages; at submission time upload only the dirty parts.
Write tracking options:
- mprotect read-only + fault per 64 KiB: 2-5 us per first write per granule per frame. At
  hundreds of dirty granules per frame that is milliseconds: rejected for hot data.
- soft-dirty (`clear_refs`): process-wide, and it write-protects pinned anonymous pages: rejected.
- **userfaultfd write-protect, async mode + `PAGEMAP_SCAN`** (kernel here 7.3): no faults at all; the
  kernel records writes; one ioctl per submission returns the dirty 4 KiB runs and re-arms
  them atomically. Works on shmem/memfd (our backings). **Must be verified by a CPU-only gate
  (G8) before relying on it**: memfd + several MAP_SHARED views, writes through one view seen
  through the scan of another, cost of a scan over 64 k pages. Our own GPU/DMA writes do not set
  the bit (good: it separates CPU writes from GPU writes).
- Hot small rings (instance/constant upload rings, < 64 MiB total): ReBAR-mapped VRAM, the
  title's CPU writes straight into a BAR1 mapping. Only with a hard BAR1 budget (<= 2 GiB for
  all devmem, recorded in `phys.*`-style counters); today the ring (32 MiB) and the guard table
  (`Class::Upload`, DEVICE_LOCAL|HOST_VISIBLE) already live there. BAR1 exhaustion is card-level:
  the cap is enforced in `Arena` terms and never auto-grows.

Ordering: the title writes, then submits (`ExecuteCommandLists`); the dirty scan + upload copy is
recorded at the front of that submission on the same queue (or an earlier transfer submission
signalled on the timeline the GPU waits on). That is the console's contract; no title change.
Mid-frame rewrites after submit are a known console race too (the replay already documents it).

### 3.4 Keep zero-copy

Cold granules, READBACK data, any granule demoted twice, descriptor heaps (their stamping makes
the host read them: 1.97 GB), anything not backed by memfd runs (`phys.fallback_no_run`: 131
windows), and everything while `VICTORY_PHYS_IMPORT` is off.

### 3.5 Pointer guard and import table

No new range kinds: a VRAM window is an `IMPORTS` entry like a chunk window, so the guard table
(`sanitize::imported`) lists the arena heaps (each heap's device range) in place of the replaced
chunk windows. Net table entries do not grow (arena heaps are large and merge). With B the table is
the single window. Retiring a window removes it from the guard table *before* the memory is freed
(existing `remap::retire` order).

## 4. Steady-state PCIe traffic per frame (120 fps)

Budget: PCIe 4.0 x16 ~24 GB/s practical = 200 MiB per 8.3 ms frame at 100 %. devmem target
**<= 48 MiB/frame (~5.8 GB/s, <= 25 % of the link)** so streaming (textures) and the title's own
DMA keep their share.

| flow | per frame, steady state |
|---|---|
| GPU-only ranges (reads, writes, indirect args) | 0 (VRAM) |
| CPU-written -> VRAM dirty uploads | = bytes the title's CPU wrote: **16-48 MiB (est.)**; at most one coalesced staged copy per submission group (~12 per frame today), no re-send of clean granules |
| descriptor heap restamps | < 1 MiB (dirty descriptors only; 38 MiB heap in total) |
| parameter ring | ~6.2 k slices in the captured frame; already BAR1, unchanged |
| readbacks (CPU touches a VRAM granule) | 0 by design; < 1 demotion/frame tolerated, each <= 64 KiB x pinned-after-2 |
| bulk copies | none: no frame-sized or heap-sized copy ever; promotion uploads are one-off and rate-limited (<= 64 MiB/frame while promoting, never inside the frame's critical submissions) |

Today for comparison: every GPU *read* of a title buffer crosses PCIe (cache misses included),
so a buffer read by 3 passes costs ~3x its size per frame at best; the replay A/B shows the GPU
side bound by it (41 % of GPU time).

## 5. Prototype (this branch)

- `crates/victory-devmem` (portable, no OS/Vulkan; 14 tests): `ledger` (classification),
  `policy` (candidates, budget), `arena` (VA -> VRAM map, budget, coalescing free list),
  `coherence` (state machine, demotion pinning, storm breaker, evacuation), `Mode`.
- `victory-gpu/src/devmem.rs`: `VICTORY_DEVMEM=census|1`; hook at `Dispatch` (not yet indirect
  dispatch/draws); counters `devmem.*` in `counters-*.json`: `granules`, `bytes.{gpu_only,
  cpu_written,shared,read_mostly,cold}`, `plan.{runs,bytes,largest}`. Behaviour-neutral
  except the per-dispatch root resolution (same cost as one taint resolve).
- **Not implemented:** the executor (staged upload, view protection through the XMem books'
  alias list, IMPORTS replacement and restamp, SIGSEGV park/service thread), UFFD-WP dirty scan,
  guard bitmap, indirect/draw hooks, class `Other` heap handling. `=1` currently only logs the
  plan (same as census). This is deliberate: the classifier numbers decide whether the executor
  is worth building (if `plan.bytes` is < 256 MiB the idea is moot), and the executor must not
  be first run blind on the card.

## 6. Risks

1. Census blind spot (bindless UAVs) may hide most GPU-only bytes: then build the guard bitmap first.
2. Aliased views: one missed alias of a protected page = silent stale data. The books must provide
   *all* views (including later-created ones: a view mapped after promotion must start PROT_NONE).
3. Title code that reads GPU-written data without a fence (race on console, "works" there because of
   timing): becomes a readback storm; the breaker makes it fall back, not break.
4. GPU address stored in title memory by earlier stamps (descriptors, root blocks) -> restamp
   coverage; B (sparse) removes this class.
5. VRAM: images already take 9.5 GB; 4 GiB default budget leaves ~10 GB; a 24 GB card's Linux
   desktop also lives there (user's 4 monitors). Hard cap, no growth.
6. Xid risk is real on any new GPU-visible address path (G3 lesson): the first live run is a
   *census-only* run, then a tiny placement (<= 256 MiB) with the pointer guard on.

## 7. Live A/B for the GPU agent (one run at a time, `scripts/gpu`, --window, --max-rss 20480)

Prerequisite: build this branch (`scripts/heavy`, 4 jobs).
1. **Census** (safe, behaviour-neutral): world load as crawl-1, saved-profile seed, 60 s, with
   `VICTORY_DEVMEM=census` vs a plain run of the same build. Compare: frames presented (overhead
   must be < 3 %), then read `devmem.bytes.*` and `devmem.plan.*` in `counters-*.json` at the end.
   Decision rule: `plan.bytes` >= 512 MiB -> build the executor; < 256 MiB -> build the guard
   bitmap census next (bindless gap) before deciding.
2. (After the executor exists, not now) `VICTORY_DEVMEM=1 VICTORY_DEVMEM_MAX_MIB=256`, same seed:
   gates are 0 Xid, `devmem.demotions` < 1/frame, `devmem.storm` 0, GPU time by pipeline
   (`gpu-stats`) vs baseline, then 1024, then 4096 MiB; each step only after the previous one is
   clean. Never rerun a faulting run unchanged.
3. G8 (CPU-only, no GPU): UFFD-WP async + `PAGEMAP_SCAN` on memfd with aliased views.
