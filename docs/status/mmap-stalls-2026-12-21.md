# The address-space lock after w232: our writers cut (`VICTORY_BACKING_IO`, `VICTORY_MAP_VIEW_DIRECT`, `VICTORY_PREFAULT_ADAPT`)

2026-12-21, CPU-proved only (unit tests + a contended micro-bench; no game load, no warm: runtime switches, nothing keyed).
Read from `target/loop/w232-pcf-quarantine/` with `victory-soak --critpath`, `mmap-census-1-1.txt`, `counters-1-1.json`.

## Which class

Stalls are 8.6 % of the path in w232 (65 stretches, 5,081 ms of 58,996 ms). By cause:

| # | cause | ms | ours? |
|---|---|---|---|
| 1 | **job title blocked in `vm_mmap_pgoff`, after `lock.reg.remap`** | 6x 511 | the lock: ours and the title's |
| 2 | job waits for the GPU (`+0x74fb0c27`) | 8x 474 | the GPU |
| 3 | `table_stamp` in `__futex_wait` | 4x 408 | `stamp-stalls-2026-12-21.md` |
| 4 | **job title blocked in `vm_mmap_pgoff`, after the `Sleep` burst** | 3x 399 | as #1 |
| 5 | submit `execute` futex | 4x 291 | |
| 9 / 12 | job hooks `lock.reg.remap` futex / job title after `lock.reg.remap` | 3x 195 / 2x 150 | the REG lock the mmap calls run under |

So the largest class is the title thread asleep in `vm_mmap_pgoff` (#1 + #4 = 910 ms, with #9 and #12 the same chain 1,255 ms:
**1.5-2.1 % of the path, a quarter of all stall time**); `lock.reg.remap` is 1.32 ms/frame on the path, and the REG
lock's holders (`vram_tiles.reg.remap.on_promoter_us` 1.82 s) are the promote worker doing the very mmap/mprotect calls
that wait for the address-space lock.

## What the census says (it is a convoy of writers, not one long holder)

`mmap holders` names a holder for only 6 of 13 lock-wait stalls (1,176 ms), and the named ones are *writers themselves*
(`xmem.map` on `guest-19` 17.6 ms, `tile.mprotect` on `guest-19` / `vram-promote`, `tile.map` on `vram-shadow`). Summing
every episode's waiters (`mmap-census-1-1.txt`, 214 episodes, longest 749 ms):

| thread | waits in | ms |
|---|---|---|
| `vram-shadow` | `vm_mmap_pgoff` (`tile.map`) / `__vm_munmap` | 4,323 / 2,093 |
| `vram-promote` | `do_mprotect_pkey` / `vm_mmap_pgoff` / `__vm_munmap` | 3,061 / 2,325 / 1,749 |
| `devmem-svc-2,3` | `do_mprotect_pkey` | 657 |
| title `guest-19` / `guest-18` | `vm_mmap_pgoff`, `xmem.map` + `xmem.zero` | 4,320 / 3,374 |

Our threads wait 14.2 s, the title's 7.7 s. A writer of `mmap_lock` holds it only for its VMA edit (tens of us), but it
first waits for every reader in flight to leave, and every later reader (all page faults: the DirectStorage pool's
`mmap_read_lock_killable` readers, 14 threads) queues behind it; the next writer then waits for a new drain. Each *write
acquisition* costs everybody one drain cycle, so what matters is how many we make, not how long we hold. The title makes
~291k (`xmem.mmap.map_shared` 255k + `map_zero` 36k, 14.4 s in the calls); ours were:

1. **Every host byte move to or from a title backing memfd** went through `phys::map_view`: `mmap(PROT_NONE)` reservation,
   `mmap(MAP_FIXED)` of the file over it, `munmap` on drop = **3 write acquisitions per move**, however small:
   - `vram-shadow`: `read_host` / `write_host` / `read_seg` / `fill_copy` (the edge baselines: 29.7k `edge_checks`, 29.3k
     `window.checks`, 528-2,736-byte reads; the census's `mmap(0x0,0x210..0xab0)` / `munmap(..,0x5ac)` waiters);
   - `vram-promote`: `upload_and_init_batch` mapped each run of tiles (`phase.upload_map_us` = **3.88 s** wall);
   - `vram_host` (`upload_range`, `snapshot`, `readback`), `vram_tiles_sync`, `vram_tiles_readback`, the seam's `with_mem`,
     `devmem/host.rs` (`write_pages`, `upload`, `readback`).
2. `heap-publish`'s `MADV_POPULATE_WRITE` in 2 MiB slices: a *reader* hold, but the one the census names for the longest
   stretches (8 runs, 1,441 ms; ep 52 738 ms with 6 writers queued; ep 29 192 ms; ep 42 199 ms; the thread in `D` inside the
   populate = allocation under memory pressure, so a slice's time is not the 0.2 ms of an idle machine).

## Change

### 1. `phys/backing_io.rs`: `pread` / `pwrite` instead of a mapping (`VICTORY_BACKING_IO`, default on, `=0` = old)

`read_with(fd, off, n, f)` (a per-thread buffer stack, no zero-fill), `write(fd, off, bytes)`, `fill_buf` for batches.
`pread`/`pwrite` reach the same shmem page cache a `MAP_SHARED` view reaches, take **no** address-space lock for writing and
make no mapping, so no title page or GPU import changes protection or content visibility at any moment it did not before:
the bytes land in the page cache the title's views show, exactly when the old `copy_from_slice` through a view did. Falls back
to the mapping (counted `phys.backing_io.mapped`) when the switch is off, the read is over 16 MiB, or a transfer is short
(a read past the file's end, which a mapping answers with `SIGBUS`: unchanged).

A side effect that is a win by itself: `pread` of a punched hole copies zeros and **allocates nothing** (test), where a
mapping's read fault allocates the page.

Converted: all sites above, and `vram_shadow::device::{with_bytes -> pread, put_bytes -> pwrite}`. Not converted:
`vram_tiles_batch.rs:568` (the non-`fast` upload, a fallback) and `phys.rs` `compare` (`=check` mode).

### 2. `map_view` of a page-aligned request is one `mmap` (`VICTORY_MAP_VIEW_DIRECT`, default on, `=0` = reserve first)

The reservation exists to cut an address aligned beyond a page out of it; with `align <= 4096` the kernel's address is already
right. 2 write acquisitions per view (`mmap` + `munmap`) instead of 3 for the callers that still map (a chunk import with an alignment above a page keeps
the reservation; the adapter reports 4096 here, so chunks map directly too). Counters `phys.map_view.{calls,us,unmaps}` (calls + wall us of the mapping call,
the wait for the lock included) show what is left.

### 3. Adaptive prefault slice (`VICTORY_PREFAULT_ADAPT`, default on, `=0` = fixed)

`before_import` still starts at 2 MiB; a slice that took over 1.5 ms halves the next one (floor 128 KiB), one under 0.3 ms
doubles it back (`prefault::next_slice`, tested). Idle machine: identical (the bench below cannot tell a fine slice from a
coarse one at load 30, so the base stays 2 MiB); under the pressure of ep 52 each hold is cut to a fraction. New counters
`import.prefault_slice_{us,max_us,over_1ms,over_5ms}`; `VICTORY_IMPORT_PREFAULT_KIB=<KiB>` sets a fixed base.

### Not done

- mprotect batching: the callers already coalesce adjacent granules (`fast::coalesce_page_ranges`: `vram_tiles_phase`, `sync`,
  `demote`, `snapshots`, `seam`); the `tile.mprotect` waits are one call per run, queued behind the convoy.
- The title's own 291k `mmap`s (`xmem.map` 455k pages in 255k calls, 1.8 pages a call): the next lever for the class, in the HLE
  (merge adjacent `XMemMapPhysicalPages` pieces of one backing into one `mmap`), not touched here.

## Proof

`cargo nextest run -p victory-gpu` 1,770 passed; the phys / devmem / prefault set also with `VICTORY_BACKING_IO=0
VICTORY_MAP_VIEW_DIRECT=0 VICTORY_PREFAULT_ADAPT=0` (400 passed). New tests (`phys/backing_io/tests.rs`, `tests_os.rs`,
`prefault.rs`):

- reads equal the mapping path (and the bytes written through a mapping) at 9 offset/length shapes, page edges included;
- a `pwrite` shows through a mapping that existed before, and a mapping's write shows through `pread`;
- **a `PROT_NONE` title view stays exactly as it was** (same `/proc/self/maps` line count and permissions before and after,
  bytes in the page cache; reopened it shows them);
- a punched hole reads zero and the read allocates no block; a write into it allocates;
- 200 rounds of reads and writes add and remove no VMA, `backing_io.mapped` unchanged; the mapping path adds and removes one;
- nested reads get their own buffer, the stack never exceeds 4 buffers or 16 MiB each;
- a page-aligned view is one mapping, same bytes and alignment as the reserved one, and leaves nothing behind;
- the slice policy halves / doubles / stays inside `[128 KiB, base]`; an adaptive populate leaves the same pages resident.

### Micro-bench: `bench_waiter_latency` (`--run-ignored only --no-capture`)

4 worker threads doing what `vram-shadow` / `vram-promote` do per round (3 small reads of 64-2,736 bytes, one 64 KiB tile
read, one 256-byte write) against a 64 MiB memfd, while a "title" thread `mmap(MAP_FIXED)`s 64 KiB pieces (what
`XMemMapPhysicalPages` does) and a thread first-touches fresh anonymous pages (a page fault). 1.5 s per way, debug build, host
load 31-33 (other agents), 3 runs:

| way | moves/s | title `mmap` p50 / **p99** (us) | page fault p99 (us) |
|---|---|---|---|
| reserve + fixed + munmap (old) | 178k / 181k / 161k | 8-9 / **133 / 130 / 206** | 6-8 |
| one `mmap` (`MAP_VIEW_DIRECT`) | 202k / 229k / 191k | 10-11 / 128 / 219 / 472 | 6-9 |
| **`pread` / `pwrite`** | **2.76M / 2.84M / 2.92M** | **4-5 / 13 / 14 / 14** | 5-7 |

The title's `mmap` p99 falls 10-15x (130-206 -> 13-14 us) and the workers make 15x the moves with no lock traffic at all. The
single `mmap` alone raises throughput 15-25 % but not the waiter's latency (the number of writers is the same per move), as
the model says: it only stops one of the three calls. Max values (9-14 ms) are the scheduler at load 32, not the lock.
`prefault::tests::bench_writer_wait_by_slice` (2 MiB / 512 KiB / 128 KiB, same load) is too noisy to separate the slices,
hence the adaptive policy instead of a smaller constant.

## What to read in the next load

- `perf crit` stalls: classes #1 / #4 ("job title blocked in `vm_mmap_pgoff`", w232 910 ms) and `lock.reg.remap` 1.32 ms/frame
  should shrink; `mmap queued: vram-shadow in vm_mmap_pgoff 4520, vram-promote in do_mprotect_pkey 3453` should lose
  `vram-shadow` entirely and most of `vram-promote`'s `vm_mmap_pgoff` / `__vm_munmap`.
- `phys.backing_io.{reads,writes,read_bytes,write_bytes,mapped}` (`mapped` should be ~0), `phys.map_view.{calls,us,unmaps}`
  (what mappings are left, and their wall time), `vram_tiles.async.phase.upload_map_us` (w232 3.88 s; now the `pread` time).
- `import.prefault_slice_{max_us,over_1ms,over_5ms}`: the longest single populate hold of the run; `over_5ms` > 0 with `heap-publish`
  still the census's top holder would mean the slices are slow for a reason a smaller one does not fix (the cgroup's reclaim).
- Copy cost: the tile upload now copies backing -> buffer -> staging (two copies, was one through the view): ~3.85 GB over the
  run on the promote workers, off the critical path; `phase.upload_submit_us` rising by the staging copy's share is expected.
- If the title's `xmem.map` waits stay, the convoy is the title's own 291k calls: merge adjacent pieces in the HLE.
- A/B: `VICTORY_BACKING_IO=0 VICTORY_MAP_VIEW_DIRECT=0 VICTORY_PREFAULT_ADAPT=0` is the w232 behaviour (runtime switches, no warm).
