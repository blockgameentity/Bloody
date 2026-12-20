# The title's physical-page map calls (2026-12-20)

CPU-proved only (no GPU run, no game load). Follows `mmap-lock-2026-12-20.md` and `mmap-lock-r2-2026-12-20.md`. Evidence: w216
(`target/loop/w216-critpath-r2`, `counters-1-1.json`): the title's own threads blocked 12x, 1.9 s, in `vm_mmap_pgoff`.

## What the counters say

| counter (120 s) | calls | time | max | over 5 ms | pages |
|---|---|---|---|---|---|
| `xmem.mmap.map_shared` | 226,170 | 6.5 s | 49 ms | 339 | 421,160 (1.9 a call) |
| `xmem.mmap.map_zero` | 31,349 | 3.4 s | 73 ms | 153 | 192,823 (6.2 a call) |
| `xmem.mmap.map_none` / `window` | 0 | | | | |

Each is one `mmap(MAP_FIXED)` = one write of `mmap_lock`; 0.029 ms a call on average, so the time is the wait, not the work.

Which API: `map_shared` and `map_zero` are called only from `XMemMapPhysicalPages` (`map_contiguous_runs`: a run of consecutive
pages of one backing per `mmap`; a null page number = zero), `XMemMapPhysicalPagesScatter` (same per run; **page number 0 = unmap
= `map_zero`**, the log's `unknown=N first=[0,0,0]` lines: 4,136 and 6,720 pages in one call each) and `map_alias` (the GPU
queue's `CopyPageMappingsBatchX`). The run log shows the boot's pattern: `XMemMapPhysicalPages` with `pages=1` at addresses
ascending by exactly 64 KiB per call (calls 64, 128, 256 ... 4096 at `0x711d350000`, `0x711d750000`, `0x711df40000`): one page a call
over consecutive addresses. Whether their backing pages continue each other is not in the log.

## What could be cut, and what could not

Not knowable offline (needs the next load's counters): how many calls are exact repeats, how many continue the previous call, how
long a page stays mapped. This change adds those counters and the two cuts that are exact by construction.

1. **Exact no-op remap** (`VICTORY_XMEM_MAP_NOOP`, default on; `=0` = map as before). A run is skipped when the *kernel* says the
   range already is that: `PROCMAP_QUERY` (`vma_probe.rs`) returns every VMA of the range read-write, shared, same `(dev, inode)` of the memfd and
   file offset = the run's. Gated first by the books (`Books::relation`: the range lies in one run of the same backing with consecutive
   pages: no ioctl for the common non-repeat) and by `remap::must_write_through_backing` (a VRAM pool, tile or shadow owns the range:
   map as before, so their bookkeeping hears the remap). A skipped run also skips `alias::record` and `memory_remapped`
   (`record_scatter` takes an `unchanged` mask): the books, the imports over the range and the images made from it stay valid, which
   they are, since no page changed. A read-only or `PROT_NONE` page (a tile's trap, a `VirtualProtect`) fails the kernel test and is
   mapped read-write as before (mutation-tested: with the protection test disabled the random test SIGSEGVs).
2. **Zero in place** (`VICTORY_XMEM_ZERO_MADVISE`, default on; `=0` = `mmap` as before). A zero run over a range that is private
   anonymous read-write memory already (`vma_probe::private_anon_rw`) is `madvise(MADV_DONTNEED)`: same fresh zero pages, a pinned
   import keeps its old pages exactly as with a new mapping (the books and `memory_remapped` still run), no VMA replaced, read side of
   the lock only. A range with a file mapping, `PROT_NONE`, a hole, or a failing `madvise` is mapped as before. Unmapping a physical
   page (the common zero) still needs the `mmap`: a file mapping cannot be zeroed in place without writing the shared page.
3. **Scatter in address order** (`VICTORY_XMEM_MAP_SORT`, default on; `=0` = list order). A list with distinct addresses that is not
   ascending is run in address order (`scatter_order`), so pages that continue each other are one run whatever order the title listed
   them. Distinct addresses commute; a repeated address keeps list order.

Not done, and why:

- **Joining consecutive single-page calls** (the boot's 64 KiB steps): every call must have mapped when it returns (the title may read
  the page at once), so a later call cannot be folded into an earlier one without a lazy map (userfaultfd or a fault handler), which
  adds a fault per first touch and its own lock traffic. The counter `adjacent_prev` says how much there would be.
- **Map-then-unmap pairs**: the `unmap_*` age classes say how many; eliding the first needs the same laziness.
- **`map_alias`** (GPU queue): not skipped; its books are updated under the lock around the `mmap`.

## Switches and counters for the next run

Switches: `VICTORY_XMEM_MAP_NOOP`, `VICTORY_XMEM_ZERO_MADVISE`, `VICTORY_XMEM_MAP_SORT`, `VICTORY_XMEM_MAP_CLASSES=0` (no `xmem.map.*`
counters), `VICTORY_XMEM_MMAP_STATS=0` (no timing). All runtime, no warm.

`xmem.map.<class>.{calls,pages}` (a call = a run, one `mmap` before this change):

| counter | reads |
|---|---|
| `shared_over_same` / `_other` / `_nothing` | runs by what the books showed there: same pages (the repeat share), other pages (a real remap), nothing |
| `noop_skipped` | runs not mapped (the saving) |
| `noop_owned` / `noop_kernel_differs` / `noop_unknown` | same pages by the books, mapped anyway: a pool/tile/shadow owns it / the kernel disagrees (protection) / no `PROCMAP_QUERY` |
| `adjacent_prev` | runs continuing this thread's previous run (address and backing page): the lazy-map upper bound |
| `zero_over_shown` / `zero_over_unshown` | zero runs over physical pages / over nothing physical |
| `zero_in_place` / `zero_mapped_after_probe` | zero runs done by `madvise` / still mapped |
| `unmap_lt_10ms` ... `unmap_older`, `unmap_not_seen` | pages unmapped after `show` mapped them, by age (`not_seen`: mapped before, or evicted from the 64k-entry sample; first 256 pages of a run) |
| `scatter_listed_runs` / `scatter_sorted_runs` / `scatter_sorted_used` | runs of a scatter list as listed and as sorted (what the sort is worth) |

`xmem.mmap.probe.*` (the `PROCMAP_QUERY` asks, time and count) and `xmem.mmap.zero_madvise.*` join `map_shared` / `map_zero`. Success
= `map_shared.calls + map_zero.calls` down by `noop_skipped.calls + zero_in_place.calls`; `map_*.over_5ms` and the `vm_mmap_pgoff`
stalls on `perf crit` follow.

## Tests and bench

- `map_runs_tests.rs`, on real memfd mappings: `random_maps_and_zeroes_read_and_write_as_plain_mmaps_do` (4,000 steps: maps, repeats of
  what is shown, zeroes, writes, read-only pages remapped; a reference arena maps per run with plain `mmap`; every page of both is
  compared at three offsets after every step), `a_scatter_list_in_any_order_leaves_what_per_entry_maps_leave` (300 lists: random order,
  nulls, repeated addresses, zero entries; the new run/sort/record path against one `mmap` per entry in list order, books checked),
  `scatter_runs_join_what_continues_whatever_the_list_order`; `vma_probe::tests`.
- Bench (`--run-ignored only bench_map_calls`, debug, ~1.9 pages a call, 12 % zero calls, 3 backings of 16 pages, a 40-page arena;
  `mmap`s = writes of the lock):

  | repeats among maps | old mmaps | new mmaps + madvise | wall old / new (debug, no contention) |
  |---|---|---|---|
  | 0 % (only chance repeats) | 20,000 | 19,639 + 161 | 27 / 43 ms |
  | 20 % | 20,000 | 17,693 + 152 | 32 / 41 ms |
  | 50 % | 20,000 | 14,698 + 136 | 42 / 52 ms |

  The new path is ~1 us a call slower with nobody contending (the books lookup, the sample stamps, the ioctl on a repeat); it pays only
  by taking writers out of the lock queue. The real repeat share is the first thing the next load's `shared_over_same` says; at 0 %
  this change is the counters. The zero cut is small here because the bench's zero runs mostly hit shown pages; the title's first
  zero of a fresh arena is the case it serves.
