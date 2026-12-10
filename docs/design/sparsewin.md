# sparsewin: shader addresses that cannot fault, so the software guard can go

Branch `sparsewin`. Owner of: address translation and fault safety. The `devmem`
branch owns where the bytes live and how they are synced (its design doc did not
exist in that worktree when this was written; see "Interface with devmem").

## Problem

`VICTORY_PTR_CHECK` (default on) wraps every `PhysicalStorageBuffer` access of a
translated shader in a table scan (`ptr_check_admits`, `DontInline` helper):
a title address that is non-zero but not imported faults the card (Xid 31, and
Xid 109 when the access hangs). Measured with `sassq` on 12 hot shaders
(wave 32): the guard is **55% of the expanded SPIR-V instructions** (485,561 vs
216,289 with `VICTORY_PTR_CHECK=0`), and 22% of SASS / 43% spills. Narrower
guards (per-base hoisting, hot-range first, constant window) recover 0-10%: the
cost is the call and branch structure around every access, not the compare.

## What the 4090 driver supports (G7 2026-12-04, 595; G10 below is the new probe)

| fact | value | source |
|---|---|---|
| `sparseBinding`, `sparseResidencyBuffer`, `residencyNonResidentStrict` | all true | G7 |
| `sparseAddressSpaceSize`, `maxBufferSize` | 2^40 | G7 |
| Largest *usable* window | **512 GiB**. A 1 TiB buffer is placed at a non-zero base and its last page's bind fails (device lost, no Xid) | G7 |
| Unbound page | read 0, write dropped, no fault | G7 |
| Bind granularity | 64 KiB | G7 |
| Device-local memory binds | yes | G7 |
| `VK_EXT_external_memory_host` imports bind (memory type outside the buffer's `memoryTypeBits`: out of spec, accepted by 595) | yes, exact reads/writes, CPU sees GPU stores | G7 |
| Bind latency | 0.3-0.5 ms per call, 18 ms per 1024 binds in one call, own queue | G7 |
| Pinning the base (`bufferDeviceAddressCaptureReplay`, opaque address) | **unknown: G10 stage 3** | new |
| Last window page + never-bound pad beyond it, 2^39 + 4 GiB + 1 MiB buffer | **unknown: G10 stage 1/2** | new |

Existing code (all off by default): `victory-vulkan/src/sparse_window` binds every
import (`mirror::import`, `phys` chunk windows) at `title va - origin` (origin
default 2^40 - 512 GiB) into the window and makes the window the import's device
address (`VICTORY_SPARSE_WINDOW=1`). The guard table then holds one 512 GiB range
that the two branchless hot-range compares admit first. That is the G7 state: it
makes addresses constant-offset but the guard stays.

## Design: fold, do not check

Every address a shader dereferences is replaced by

```
folded = K + ((address - K) & (2^39 - 1))        K = the window's device base
```

then the caller's `u32` offset and the access width are added. Properties
(unit-tested in `tests_sparse`, 200k random + edge addresses; GPU-tested by G10):

* `folded` is always in `[K, K + 2^39)`; with offset < 4 GiB and width <= 64 B the
  access is inside `2^39 + PAD`, PAD = 4 GiB + 1 MiB, **never bound**. So no
  address a shader can form leaves the sparse buffer: the hardware cannot fault.
* An address inside the window (every stamped device address) is its own fold:
  identical to today, no semantic change for valid accesses.
* Everything else (null is still rejected by the existing `>= 64 KiB` test, a
  title word used as a pointer, garbage) lands on some page of the window: 0 if
  unbound (the console's out-of-range read), someone's bytes if the page is bound.
  The guard returned 0 for all of these. This difference only exists for *wild*
  pointers; it cannot fault. It is the one semantic risk, see "Not proven".
* Cost: sub, and, add (3 64-bit ALU ops) + one L1-hit load of K from the guard
  header (`+24`, `SPARSE_HEADER_BASE_AT`) in `Header` mode, none with a fixed base.
  No table, no loop, no call (helpers become `Inline`: the branchless body is
  small, so the 7-13 GiB IR blow-up that made them `DontInline` does not recur).

Alternative (compare form, `(addr - K) <= SIZE - width` + select) costs the same
ALU and keeps the "wild reads 0" semantics, but needs a branch or select per
access; the mask is the cheapest. The compare form is the fallback if the
wild-pointer difference ever matters (one `select` more, same helpers).

### Switches

* `VICTORY_SPARSE_WINDOW=1` (existing) + **`VICTORY_SPARSE_DIRECT=1`**: translator
  folds (K from the header). `VICTORY_SPARSE_DIRECT=0x<hex>`: K a module constant
  (needs a pinned base, G10 stage 3). Both keyed in `fast_cache::PROBE_VARS` and
  `shader_cache` (new translation) and need `VICTORY_PTR_CHECK` on (the header).
* `sanitize::open` creates the window eagerly when direct is requested, writes K at
  header+24 before the first shader, and **fails the recorder** if the window cannot
  be made (a direct module with no K would fault). Buffer = 2^39 + PAD (window must be
  exactly 512 GiB: `VICTORY_SPARSE_WINDOW_GIB` unset).
* Fold is wired at every raw dereference: `guarded_load/store_*`, `resolve_table_*`
  (x3), `d16`, `buffer_atomic`, `bvh_node`. `ptr_check_admits` returns true; the
  `>= 64 KiB` live test stays. The table, counters and `VICTORY_PTR_COUNT` are
  inert in this mode.

### Expected reduction (`sassq`, 12 hot shaders, expanded SPIR-V instructions)

| variant | expanded instr | vs guard |
|---|---|---|
| `VICTORY_PTR_CHECK=1` (today) | 485,561 | |
| `VICTORY_PTR_CHECK=0` (diagnostic, faults the card) | 216,289 | -55.5% |
| `VICTORY_SPARSE_DIRECT=1` (K from header) | 246,825 | **-49.2%** |
| `VICTORY_SPARSE_DIRECT=0x8000000000` (fixed K) | 224,617 | **-53.7%** |

Per shader (exp/RDNA, guard -> header -> fixed): UpdateParticles 18.7 -> 9.1 -> 8.2,
MS_VS_Transform 16.4 -> 7.9 -> 7.1, LightMixOutput 16.6 -> 8.0 -> 7.2,
scattering_b 21.3 -> 10.1 -> 9.1. Direct closes 89% (header) / 97% (fixed) of the
gap between the guard and no guard. The earlier SASS finding (guard off = -22% SASS,
-43% spills; constant-window form only -10%) predicts SASS around -18..-21%; **SASS is
not measurable offline** (driver returns none), so that is the number to confirm with
`VICTORY_SHADER_STATS` on the GPU box.

## What it needs from the rest of the system (coverage)

Direct mode is only correct if **every byte a shader may legitimately read is bound
in the window and every stamped device address is a window address**:

1. Host imports: done by G7 code when the title address is inside
   `[origin, origin + 512 GiB)` (default 512 GiB..1 TiB: the XMem arenas sit just below
   2^40, `xmem/mapping/range.rs`, and the world-load log shows `0xf0_...` bases there).
   Seen in `crawl-3` log: bases `0x140000000`/`0x180000000` (exe image, 5-6 GiB) and
   `0x75e4cc500000..` (host-heap VirtualAlloc, ~2^46.8) are **outside**; they keep
   their own import address and would read 0 under direct. Fix options: place
   VirtualAlloc'd title heaps below 2^40 like `range.rs` already does for XMem; a
   second 512 GiB window for the low image range or relocate `origin` per run
   (`VICTORY_SPARSE_ORIGIN_GIB`). The counters `sparse.outside/unaligned/failed` in
   `counters-*.json` measure exactly this; a direct run now logs a WARN for each.
2. Our own device buffers a shader reaches by pointer (none known besides the
   guard header/table, which the guard code reads unfolded) and **VRAM-resident
   copies** (devmem): they must be bound at their title VA.
3. Aligned imports: ranges must be 64 KiB aligned at both ends (`Geometry::offset`).

### Interface with devmem

End state: *device VA of a title byte = K + (title VA - origin)* for host imports
**and** VRAM copies. devmem allocates `VkDeviceMemory` (device-local) for a title
range and calls `sparse_window::bind(device, va, len, memory, 0)`; resync logic stays
theirs. A relocation is `bind` over the same range (books keep the owner;
`release` unbinds only what the old owner still holds). Cost of a move: one bind
call (0.3-0.5 ms) per contiguous range, batchable. If the base can be pinned equal to
the title origin (G10 stage 3), stamping becomes the identity and raw title pointers
stored in title *data* (which the guard refuses today) start working.

## Bind cost and frequency

0.3-0.5 ms per `vkQueueBindSparse`, serialized on its own queue under the window
lock, waited on a fence before the address is published. World load: hundreds of
256 MiB chunk binds (phys import) = well under a second; the per-mapping path made
8,409 imports in one run = ~3-4 s of binds spread over the load, off the submit
queue. Unmaps (`Held::drop`) unbind with the same cost. Batch via
`SparseMemoryBind[]` per call (1024 binds = 18 ms).

## Not proven (honest list)

* G10 not run (CPU-only agent): bound-page/last-page placement, pad reads, pinned base.
* Coverage counters for a real world load are unmeasured (`outside` ranges above).
* Wild-pointer semantics differ from the guard (see Properties); nothing here shows
  the title relies on 0 from wild pointers; the 32k-91M "refused" counts of earlier runs
  were mostly ranges dropped by the 8-entry table, not wild reads.
* Mesh/`mesh_probe` stores, `ptr_regs` snapshot form (`VICTORY_PTR_FORM=snap`) are not
  folded (snap form is opt-in and is incompatible: do not combine).
* SASS and frame time effect: only the SPIR-V-level metric exists.

## GPU A/B (one at a time, `scripts/gpu`, free >= 14 GB, `--window`, `--max-rss 20480`)

0. Probe (no game): `VICTORY_GATES=G10 VICTORY_G10_STAGE=query scripts/gpu env VICTORY_GATES=G10 VICTORY_G10_STAGE=query cargo nextest run -p victory-vulkan g10_ --no-capture`, then `STAGE=place` (binds, no shader access), then full. Verdict: the `GATE G10 ...` line. Stop at any Xid.
1. Coverage (window on, guard still on): world load with `VICTORY_SPARSE_WINDOW=1`; read `sparse.bound/outside/unaligned/failed` in `counters-*.json`. Direct needs `outside+unaligned+failed == 0` (or the memory they name unused by shaders).
2. Direct: same load with `VICTORY_SPARSE_WINDOW=1 VICTORY_SPARSE_DIRECT=1`, `VICTORY_GPU_TIMESTAMPS=1 VICTORY_SHADER_STATS=1`. Compare against the baseline load: Xid none, picture (`--screenshot last`, `--diff`), `passes.md` G-buffer %, top-10 slowest shaders ms/dispatch, SASS size/spills (`victory sass-board`). Pre-warm the pipelines off-lock first (all SPIR-V is cold: new translation hash).
3. Fixed base (translator-only today): `VICTORY_SPARSE_DIRECT=0x<base>` folds against a constant that the host does not yet place the buffer at (opaque-address creation is not wired in `sparse_window`): do not run it on the card until G10 stage 3 accepts a base and `create` uses it.

## Update 2026-12-10 (coordinator review)

**Default form is now compare-and-select**, not the pure fold: `a' = (a - K) < 2^39 ? a : K + 2^39`. Every
out-of-window address (the world's wild accesses) goes to the never-bound pad: reads 0, writes dropped, never onto
a bound page, so a wild store cannot corrupt title data. Property test `tests_sparse` (200k random + edges): outside
-> pad, inside -> unchanged. `VICTORY_SPARSE_DIRECT=fold` keeps the pure fold (diagnostic); `=0x<hex>` = select with a
constant base; `=fold:0x<hex>` both.

sassq re-score (12 hot shaders, expanded SPIR-V instrs): guard 485,561; **select 249,601 (-48.6%)**; fold 246,825
(-49.2%); fixed-base select 227,393 (-53.2%); guard off 216,289 (-55.5%). The compare+select costs 2,776 instrs more than the fold
over the whole set: negligible next to the 236k the table scan cost.

**Header offset:** K lives at guard header **+24** (`SPARSE_HEADER_BASE_AT`); +16 is the devmem bitmap address
(devmem 46e63860, `devmem_mark`). Direct mode must keep the `devmem_mark` call at every store/atomic site when
`VICTORY_DEVMEM_BITMAP=1` (mark the *original* title address, before the window select).

**Coverage (counted from crawl-1/crawl-3/wcap-10 logs, "imported contiguous buffer span" lines, 25 of 261 imports logged):**
23-25 imports (590-740 MiB) at 0xf0_xxxx_xxxx (512 GiB..1 TiB), 2 (359 MiB) at 0xf4700000/0xf5200000 (the resource
heap region, below 4 GiB), **none at 2^46.8**. The `0x75e4...`/`0x140000000`/`0x180000000` bases I first quoted are
*image* loads (`victory_loader::linux::image`), not imports: the exe is never shown as imported in these logs, and the
DLL images are code. So with the old origin (512 GiB..1 TiB) the two low heaps (the resource heap!) fall outside;
with the new direct default origin 0 and size 512 GiB, the low heaps and the exe image fit, and the 0xf0.. arenas do not
-> hence the placement change below (everything the title allocates goes under 2^39):
* `xmem/mapping/range.rs`: in direct mode XMem arenas are capped at 2^39 (`address_range`, unit-tested).
* `victory-loader/src/linux/vm_range.rs` (new): `VICTORY_TITLE_HEAP_BELOW_GIB=<n>` (implied 512 by
  `VICTORY_SPARSE_DIRECT`) places `VirtualAlloc`/`map_view` reservations top-down in `[4 GiB, n GiB)` from
  `/proc/self/maps` gaps, falling back to anywhere (unit-tested: gap order, pick, a real reservation).
* `sparse_window`: default origin is 0 in direct mode (`VICTORY_SPARSE_ORIGIN_GIB` still overrides).
Unmeasured: the real `sparse.outside` counter on a load (A/B step 1 below); the title's own DLL data/stack/TEB are
host memory and never imported.
