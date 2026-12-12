# Title buffers in GPU memory (`VICTORY_DEVMEM`)

Status: design + CPU-tested prototype (`crates/victory-devmem`, 37 tests incl. G8 and a real-SIGSEGV
test; glue in `victory-gpu/src/devmem*`). Default off. Nothing here has run on the GPU. Numbers marked (est.) are estimates, not measurements.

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

## 5. G8 result (CPU only, this machine, kernel 7.3.7) -- PASS

`crates/victory-devmem/tests/g8_uffd.rs`: userfaultfd write-protect in async mode
(`UFFD_FEATURE_WP_ASYNC | WP_UNPOPULATED | WP_HUGETLBFS_SHMEM`, `UFFD_USER_MODE_ONLY`, no privilege
needed) + `PAGEMAP_SCAN` (`WP_MATCHING | CHECK_WPASYNC`, category WRITTEN) on a memfd with two
`MAP_SHARED` views.

| measurement | result |
|---|---|
| write through view A / view B, scan each view | exact: A's scan = {A's pages}, B's scan = {B's pages}, no signal, no handler |
| **a write through A is NOT in B's scan** | tracking is per VMA/PTE: **the books must scan every view of a page and OR the results** (the alias list the executor already needs) |
| a clean re-scan after a scan | empty (the scan re-arms atomically) |
| `pwrite()` to the memfd (stand-in for DMA/GPU) | not reported: CPU writes are separated from device writes |
| first write to an armed page | 0.70 us, resolved inside the kernel (mprotect + SIGSEGV handler: 1.96 us, measured too) |
| scan of 2 GiB populated, nothing dirty | 0.50 ms (0.25 ms/GiB; 512 MiB: 0.10 ms) |
| scan of 2 GiB, 16,384 dirty pages (64 MiB) | 0.81 ms; 4,096 dirty: 0.65 ms |

So the dirty scan of 8 GiB of tracked granules is ~2-3 ms of CPU, once per submission group at
worst, and CPU-written granules cost nothing per write. The mprotect fallback (measured, works,
2 us per first write per page per arming) is only for kernels without WP_ASYNC. Not measured: cost
with many VMAs (the XMem books show ~110 k extra views): scan per view; keep tracked views coalesced
(`shown_ranges` already coalesces 64 KiB neighbours) and measure in the live census.

## 6. What is built (all behind switches, default off)

- `victory-devmem` (portable, 37 tests): `ledger`, `policy`, `arena`, `coherence`, `bitmap`
  (the GPU write-bitmap contract), `exec` (Executor over a `Host` trait; mock-host tests for ordering,
  data round trip, pinning, storm breaker, evacuation, failed upload, budget, remap), `park` (the
  async-signal-safe futex park + service rendezvous; `tests/trap_signal.rs` takes a real SIGSEGV on a
  PROT_NONE page, serves it from another thread and retries the access).
- **Census of bindless UAVs**: `VICTORY_DEVMEM_BITMAP=1` (with `VICTORY_DEVMEM=census`). The emitter
  (`victory-spirv-emit` `emitter/devmem_mark.rs`) adds one relaxed `OpAtomicOr` after every guarded
  store and buffer atomic: bit `(device_addr >> 16) & (2^22-1)` of a 512 KiB bitmap whose address is the
  `u64` at byte 16 of the guard header (0 = none). The host (`victory-vulkan` `devmem_bitmap.rs`) keeps two
  bitmaps in upload memory, flips the header pointer once a second, reads and clears the idle one;
  `victory-gpu` decodes it against its import windows (`bitmap::decode`: window granules, collision
  count, orphan bits) into the ledger. Keyed in all three shader caches (`VICTORY_DEVMEM_BITMAP`).
  Emitter test: one `OpAtomicOr` in the store helper when asked, none otherwise; module validates.
  **Coordination with `sparsewin`/`descheap`**: neither branch changes the emitter yet. The contract
  (`victory_devmem::bitmap`) and the single call site `Emitter::devmem_mark(base, offset)` are all they
  need to keep: if the guard leaves the hot path, call it at the store/atomic site with the final
  device address (with the sparse window the address is `base + (va - origin)`; `index` and `decode`
  are the only two places that know the mapping and change together). Cost: one atomic per guarded
  store -- a measurement mode, not a default.
- **Executor** (`VICTORY_DEVMEM=1 VICTORY_DEVMEM_EXEC=1`; `=1` alone only plans): `victory-gpu/src/devmem/{exec,host}.rs`.
  - Promote (per <= 16 MiB piece, <= `VICTORY_DEVMEM_PROMOTE_MIB`=64 MiB per second): protect every view
    (`PROT_NONE`, from `victory-hle` `views_lookup` = the XMem books' `shown` list) -> staged upload
    from a *separate* shared mapping of the backing memfd (never a title address) into an
    arena `DeviceHeap` (256 MiB, DEVICE_LOCAL not HOST_VISIBLE: no BAR1; file ported from the replay
    branch, commit 94550972) -> `resource::devmem_publish` (IMPORTS window = heap buffer + offset,
    descriptors restamped through `heap_roots::on_import_retired`).
  - Fault: SIGSEGV -> `victory_loader::linux::devtrap` hook -> `Trap::on_fault` (lock-free 2 MiB
    bucket count, futex park) -> `devmem-svc` thread: retract, wait for the timeline values issued before the retract (`Host::mark` /
    `wait`: `ISSUED` per lane, no queue lock, no idle), read back into the pages, unprotect all views,
    quarantine the slot with its mark; `tick` frees it once `reached(mark)` (never blocks).
  - CPU-write evidence (`dirty.rs`, `devmem/watch.rs`): each tick the ledger's GPU-written runs are
    armed (userfaultfd WP async) and `PAGEMAP_SCAN`ned through **every** view (`views_lookup`), the
    per-view dirty pages are folded back to canonical granules and OR-ed, `note_cpu` is called for them
    and a per-granule clean-scan count is kept (`Watch`). A granule is plannable only after
    `VICTORY_DEVMEM_WATCH_TICKS` (3) clean scans; a view that cannot be armed/scanned leaves its
    granules unknown (never promoted, `devmem.watch.failed_views`); no userfaultfd = nothing is promoted.
  - Retract epochs (`epoch.rs`, `devmem::Recording`): a command list registers the epoch current at its first
    recorded command and releases it at `reset`/drop (not at submit: a title re-submits a list). A retract
    bumps the epoch; its quarantined slot is freed only when no list that began earlier is alive
    (`Mark.drained`), and then only after the timeline values issued at that moment are reached.
    Lists that began before the executor started are untracked (nothing was published yet).
  - Fault path takes no title-memory-books lock: the executor keeps each promoted granule's view starts,
    the host keeps its memfd backing (dup'd fd + offset) from upload, so `views`/`run_at` are never
    called on a fault or evacuation. `heap_roots::HEAP` is never taken either (`on_import_retired` is
    atomics only). The tick thread still calls `views`/`run_at` at promote time: a held books lock only
    delays it.
  - Lock safety: `IMPORTS` is a `held::TrackedRw` (thread-local depth, async-signal-safe to read).
    The SIGSEGV hook passes `held` to the service; a held fault retracts with `try_write` and, if busy,
    defers the table change to the lock's next release (`apply_deferred_retracts`, also each tick) while
    the bytes still come home at once.
  - Breakers: 2 demotions pin a granule; > 64 in one frame (`VICTORY_DEVMEM_STORM`) switches the
    feature off and the next tick evacuates everything; a service lock wait > 2 s answers "real fault"
    and counts `devmem.exec.fault_timeouts`; a remap (`retire_imports`) brings the granules in
    its range home first (`on_remap`, bounded wait). Only granules wholly inside one memfd run, of
    class cached, and not write-combined are ever planned.
  - Counters `devmem.exec.*` (promoted/demoted granules, upload/readback bytes, faults served/foreign,
    resident, placed bytes, parked/passed, fault_timeouts, disabled).

## 7. Known holes (read before the first live executor run)

1. **Never run on the GPU.** The census is safe; the executor has only CPU/mock proof. Its first run is
   `VICTORY_DEVMEM_MAX_MIB=256`, `VICTORY_DEVMEM_PROMOTE_MIB=16`.
2. **CPU-write evidence is one scan per second**: a granule the CPU writes only between two scans and
   then goes quiet for 3 scans is still promoted (cost: one fault, then pinned after 2). Writes by
   other processes/DMA (DirectStorage via pwrite) are not seen by the page-table bit (G8). Not run on a real
   title yet: the first live run must show `devmem.watch.failed_views` small.
3. `read(2)`/`write(2)` by the kernel into a PROT_NONE view returns `EFAULT` (DirectStorage writes by
   page number through the section's own view, so it is unaffected; a file read into a promoted
   granule would fail). Granules written by DirectStorage are textures' sources, not GPU-only data.
4. Our own host reads of title memory by title address (`host::read`, detile, descriptor scans) on a
   promoted granule take the fault path: correct, but they count as demotions.
5. In-flight submissions that already named the VRAM address keep reading VRAM after a demotion (stale
   w.r.t. later CPU writes); the console races the same way. The slot is quarantined until a GPU wait.
6. The demotion wait is a timeline wait for submissions issued before the retract (it can still be
   long if the GPU is behind, but it no longer idles the device or takes the queue lock). A list recorded before the retract and submitted after it is covered by the retract epochs (6).
7. Deadlock exposure: `IMPORTS` is tracked (`resource/devmem_tests.rs`); the books and `HEAP` locks are not
   taken on the fault path (see section 6). Remaining: the 2 s executor-lock timeout when `tick` holds it
   during a long upload (answers "real fault"; keep `VICTORY_DEVMEM_PROMOTE_MIB` small).
8. Per-view dirty tracking multiplies scan work by the view count (5).

## 8. Live runs for the GPU agent (one at a time, `scripts/gpu`, `--window`, `--max-rss 20480`)

Build this branch with `scripts/heavy` (4 jobs). All numbers come from `counters-*.json` and the soak report.
1. **Census, behaviour neutral (queued by the coordinator):** world load as crawl-1, saved-profile seed,
   60 s, `VICTORY_DEVMEM=census VICTORY_DEVMEM_BITMAP=1` vs the same build plain. The bitmap run
   changes the shader hash: **warm the caches first** (`precompile`, under `HEAVY_EXCLUSIVE=1 scripts/heavy`)
   or compare against a plain run on the same cold cache. Read `devmem.bytes.*`, `devmem.plan.*`,
   `devmem.bitmap.{polls,granule_marks,ambiguous_max,orphan_bits_max}`. Overhead gate: frames within 3%
   (plain census) / within 10% (bitmap: one atomic per guarded store). `ambiguous_max` must be 0 (else
   widen `BITS_LOG2`); a large `orphan_bits_max` means stores outside the imports (those are refused
   by the guard anyway, but mark first: investigate).
2. Decision: `plan.bytes` >= 512 MiB -> step 3; else report the numbers and stop.
3. **Executor, small:** `VICTORY_DEVMEM=1 VICTORY_DEVMEM_EXEC=1 VICTORY_DEVMEM_BITMAP=1
   VICTORY_DEVMEM_MAX_MIB=256 VICTORY_DEVMEM_PROMOTE_MIB=16`, 60 s, same seed. Pass: no Xid, `devmem.exec.*`
   shows promoted_granules > 0, `demoted_granules` < 1/frame, `disabled` 0, `fault_timeouts` 0,
   `passed` 0, picture non-bg px within noise of the plain run. Fail on any Xid: stop, report, do not rerun
   unchanged. Then 1024 and 4096 MiB, each only after the previous is clean; compare GPU time by pipeline
   (`gpu-stats`) and frames against the plain run.

## 9. The pool born in VRAM (`VICTORY_VRAM_POOL`, **on by default on a discrete GPU**)

What kept GPU-only title memory out of VRAM by default: the executor above needs CPU-write evidence,
copies data in, and is off; meanwhile every title buffer, the GPU-only alias pool included, reaches the
GPU through the 256 MiB host-pointer chunks of `phys::place`, and the driver commits every page of an
import (dl1: `phys.chunk_forced_commit_bytes` 5.2 GB of 7.48 GB imported). The alias pool
(reservation protection `0x2404`, attributes `0x23`, `victory_devmem::title::is_gpu_pool`) has no CPU
access and no initial data by declaration (vodka's analysis), so it needs neither evidence nor a copy:
it is **born in VRAM**.

- **Where:** `phys::place` asks `phys::vram::place` first. A chunk of a backing (same key as the host
  import: backing + chunk start) is a `DeviceHeap` (DEVICE_LOCAL, not HOST_VISIBLE: no BAR1, shared by
  the graphics/compute/transfer families) instead of a host import. Every alias of a page names the one
  copy; a remap is a book update, never an evacuation. The pool is tracked always (`devmem::pool`);
  `VICTORY_DEVMEM_POOL=1` still only changes the executor's ledger class.
- **Decision** (`victory_devmem::vram::decide`, pure): not demoted before (no ping-pong); CPU-demotion
  breaker (`VICTORY_VRAM_POOL_DEMOTIONS`, default 8: a declaration the title breaks that often is not
  trusted for the rest of the run); no live host import of that chunk (bytes never held twice); our
  budget (`VICTORY_VRAM_POOL_MAX_MIB`, default 25 % of the largest device-local heap, at least 256 MiB:
  6 GiB on a 24 GiB card, 1.5 GiB on a 6 GB card); the driver's `VK_EXT_memory_budget` room
  (`budget::admits`); and, last (it walks the title's books), **every** view of the chunk's pages inside
  the pool (`set_title_memory_backing_views`). Budget refusals retry; the others hold for the run (the
  chunk becomes a host import as before).
- **Making a chunk:** VRAM zero-filled on the transfer lane (an untouched memfd page reads zero), every
  view `PROT_NONE` (shared trap, `devmem::trap`: counts first, then `mprotect`), *then* the backing's data
  pages (`SEEK_DATA`, through a separate shared mapping of the memfd) copied in, so nothing written
  before the protection is lost and nothing can be written behind the copy. Fresh pool backings are all
  holes: nothing is copied and no host page is ever committed.
- **Views that appear later** (`memory_remapped`): protected if they show a VRAM chunk's page; views that
  leave are forgotten (the trap counts only: the address shows other memory now).
  **DirectStorage** never writes a protected view by address: a page-list read writes the backing, and a
  plain-destination read whose destination is a protected view (`remap::must_write_through_backing`)
  decodes into scratch and goes in through the backing (`xmem::write_virtual`, by the alias books). Either
  way `remap::backing_written(backing, offset, len)` uploads each written backing range into the VRAM copy
  once (`phys.vram.dstorage_upload_bytes`), whatever the number of aliases. The first live run (`b4`) lost
  all three chunks within 0.6 s of placing them, most likely to plain DirectStorage reads (64 KiB-aligned
  faults, 88k plain reads in the run).
- **Who touched it:** the SIGSEGV handler hands the trap the faulting `rip`, `rsp`, the write bit and the
  tid (`devtrap::set_ctx`, `park::Fault`). The first 32 faults are logged as `VICTORY_VRAM_POOL: the CPU
  touched pool memory` with `thread` (`/proc/self/task/<tid>/comm`), `at` = `title <image>+0xRVA` or
  `<object>+0xoffset` of our binary / a shared library (`addr2line -e target/<profile>/victory 0x...`),
  `write`, `answer` and `stack` (up to 12 code addresses found on the stack, read with
  `process_vm_readv`). All are counted: `phys.vram.faults_by_title` / `faults_by_us`.
- **Answer** (`victory_devmem::vram::answer`): a **read by our own code** is served from a **snapshot**:
  the work issued so far is waited for, the contiguous stretch of that view (up to 32 granules, 2 MiB)
  is read back from VRAM into the backing and the view becomes `PROT_READ`; `vram-tick` puts snapshots
  back to `PROT_NONE` once a second, so the next read takes a fresh copy, and a write to one faults and
  demotes. A **write**, a fault with no context, or a **title read** demotes
  (`VICTORY_VRAM_POOL_TITLE_READS=snapshot` serves title reads from snapshots too: they may then see a copy
  up to 1 s old of bytes the GPU keeps writing). Counters `phys.vram.{snapshots,snapshot_bytes,
  snapshots_rearmed,snapshot_failed}`.
- **CPU touch that demotes** (served by the one `devmem-svc` thread, pool first, then the
  executor): demote the chunk: book entry out and marked host, import windows retracted (never waiting
  for `IMPORTS`; deferred if the parked thread holds it), wait for the timeline values already issued,
  read back on the transfer lane, write only blocks that are non-zero or not holes (an all-zero block over
  a hole stays a hole), unprotect, then `remap::retire_unlisted` frees the heap after the GPU passed it
  (guard range dropped first). A failed readback keeps the views unreadable (`lost`) rather than show zeros.
- **Pressure** (`vram-tick`, 1 s): chunks of freed backings are dropped without readback; when
  `VK_EXT_memory_budget` usage is within `VICTORY_VRAM_POOL_MARGIN_PCT` (5 %) of the driver's budget,
  the coldest chunk (last placement frame) is demoted (does not count toward the breaker).
- **Guard and pagedir:** `DeviceHeap::make` enters the heap's device range in `sanitize::imported`, so the
  pointer guard and `VICTORY_PTR_PAGEDIR` admit VRAM chunks like any import; import-table windows are
  `hold_chunk` places (`phys/tests.rs` `a_vram_chunk_resolves_in_the_import_table_and_the_guard_for_every_alias`).
  `maps::readable_end` never lets a span cross the edge of a protected view (`Book::readable_end`).
- **Off:** `VICTORY_VRAM_POOL=0`; forced off on unified memory (Steam Deck: zero-copy stays the design),
  with `VICTORY_PHYS_IMPORT=0|off|check`, `VICTORY_CAPTURE` (a capture reads title memory), a
  `VICTORY_SPARSE_WINDOW`, or when the executor owns the pool (`VICTORY_DEVMEM_POOL=1` +
  `VICTORY_DEVMEM_EXEC=1` + `VICTORY_DEVMEM`). The log says which (`VICTORY_VRAM_POOL: ...`).
- **Counters** (`counters-*.json`): `phys.vram.{enabled,off_reason,budget_bytes,chunks_live,bytes_live,
  bytes_peak,chunks_made,places,initial_data_bytes,dstorage_upload_bytes,refused.*,alloc_failed,
  protect_failed,demoted.{cpu,pressure,dead},faults_served,faults_held,faults_retried,lost,
  readback_bytes,views_protected,readable_capped,snapshots,snapshot_bytes,snapshots_rearmed,
  snapshot_failed,faults_by_title,faults_by_us}`. Read beside them: `phys.pinned_bytes` and
  `phys.chunk_forced_commit_bytes` (should fall by about `bytes_live`), smaps memfd PSS (`footprint`), and
  the driver's VRAM figure (`footprint.vram`).
- **Proof (CPU only):** `victory-devmem` `vram_tests.rs` (defaults per GPU kind, switches, decision order,
  budget and freeing, ordered demotion with aliases, lost copies, dead backings, aborted chunks, breaker,
  remaps, coldest under pressure, readback hole rule, upload segments, readable edges);
  `phys/vram_host.rs` (`SEEK_DATA` on a real memfd); `xmem/portable_alias.rs` (every alias found by
  backing offset); `phys/tests.rs` (import table + guard); `vram_snap_tests.rs` (answer matrix, snapshot
  stretch over aliases, re-arm, writes through the backing reach each chunk once); `park.rs` (the service
  sees the faulting access); `phys/vram_fault.rs` (our code vs unknown code, a stack scan never faults);
  `xmem/portable_pages.rs` `write_tests` (a write by title address lands in the backing pages).
- **Known limits:** the snapshot and DirectStorage paths are CPU-proved only. Each snapshot read waits
  for all issued GPU work and reads up to 2 MiB back (a reader of ours that walks a pool range every
  frame costs that every second; watch `snapshots` against `faults_by_us`). Windows has no read-only
  snapshot (its read faults demote). A redirected DirectStorage read is counted twice in
  `write.dstorage.*`. A list recorded before a
  demotion and submitted after it writes the VRAM copy, which is freed only after the usual retire margin;
  its writes after the demotion are lost (the executor's retract epochs are not used here yet). Windows
  keeps the backing alive through the chunk's section handle, so dead chunks are freed only at pressure.
  Between the title's `mmap` of a new alias and our protect, a CPU write through that alias would reach
  the backing only (the pool declares none).
