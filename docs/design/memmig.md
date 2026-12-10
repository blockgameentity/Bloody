# Release after migrate (`VICTORY_DEVMEM_RELEASE=1`)

Builds on `docs/design/devmem.md` (classifier, PROT_NONE executor, SIGSEGV park, epochs) and
`docs/design/memfoot.md` (ledger). Branch `memmig` = devmem rebased on main. Default off, Linux only,
discrete GPUs only (devmem is already forced off on UMA: on the Deck host memory *is* the GPU's, nothing
to migrate and nothing to release).
Status: executor logic proven on real memfds (`tests/release_memfd.rs`, 8 tests); Linux host glue compiles;
**not run on a GPU.** The chunk-import split (2.1) is now implemented (`phys/clip.rs`, section 8) and unit-tested on the CPU; its live effect is unmeasured.

## 0. The point, in numbers
Migrating a buffer host -> VRAM is zero-sum for host+VRAM. The sum only falls where a byte is held twice, or
where we release a host page the title will not touch. From memfoot (lw-on/crawl-3): host PSS 16.9 GB
(title ~12.3 + ours ~4.2), VRAM 8.9 GB, of which the texture images (4.4 GB) duplicate title pages.

## 1. What can be released
| class | when | what fault-back needs | status |
|---|---|---|---|
| GPU-only buffers (devmem classifier: >= 8 GPU-writing submissions, quiet 120 frames, no CPU write seen by uffd-wp for 3 scans) | granule is `Vram` (promoted, views PROT_NONE, window published) for `quiet_ticks` (5) ticks, and the GPU passed the mark taken at publish | readback of the 64 KiB slot into the pages | **implemented** (`exec/release.rs`) |
| textures (read-only sampled images from title memory) | image complete (every level the title holds uploaded, `from` == first resident level), no CPU write to the source for N epochs (same uffd-wp evidence over the *source* pages), image not `gpu_writable` | **re-tile** from the image: copy image levels to staging, swizzle into the console layout (`texcopy` has the host retile), exact only for same-format BC/uncompressed, no `mip_shift`, no packed neighbour texture in the granule | design only: needs the image-source `Host::readback` variant and the per-granule "all covering images complete" predicate |
| everything else (descriptor heaps, rings, WC, CPU-written, readback targets, anything demoted twice, non-memfd runs) | never | | pinned to host by the existing policy |

Granule rule: a granule is released only if *every* byte of it is covered by promoted content (buffers) or by
complete images (textures); partially covered granules stay.

### 2.1 The pin problem (solved by the chunk split, section 8)
`fallocate(PUNCH_HOLE)` under a page the driver pinned (host-pointer import, `phys::CHUNK` = 256 MiB, 6.94 GB
pinned) frees nothing and leaves the import showing the old page; and re-importing a range with a hole faults zero
pages back in. So `Host::unpin` must be true before a punch. `LinuxHost::unpin` asks `phys::range_pinned`
(live chunk covering the bytes): **true only when no chunk covers them**, so release stays inert (counter
`devmem.exec.release.blocked_pinned`) until chunks are cut around released ranges:
1. `phys::plan` clips a chunk at released granules (variable chunk start/len keyed by start, `prewarm` too);
2. retire the old chunk (`remap::retire`: freed after the GPU is past it) -> pages unpinned;
3. only then punch. Order is already enforced by the executor (`unpin` before `punch`).
Cost: more, smaller imports (NVIDIA allows ~4096 allocations: keep clipped chunks >= 8 MiB, merge small gaps by
*not* releasing granules in runs shorter than that).

## 2. State machine (implemented)
`promote` (protect all views -> upload -> publish) -> `Pending{mark}` -> `release_tick` each tick:
`ticks >= tick0 + quiet` AND `host.reached(mark)` (a submission recorded against the old host window must not
read a punched page: zeros) -> per run still `Vram`: cap check (`VICTORY_DEVMEM_RELEASE_MAX_MIB`, partial runs
allowed) -> `unpin` (false: retried, given up after 30 ticks, host pages and VRAM copy kept) -> `punch`
(error: counted, nothing marked) -> granules in `released`.
Tests: punch frees `st_blocks` exactly; unpin refusal and an unreached mark punch nothing; a fault before the
release cancels it for that granule; the cap; off by default.

## 3. Fault-back: fast and bounded
Path (existing, extended): SIGSEGV -> hook -> `Trap` park -> `devmem-svc` -> `on_fault` -> `home()`: retract,
GPU wait on the mark (cheap: usually already reached), readback into the pages (writing the memfd through our
side mapping *allocates* fresh pages, so the hole fills), unprotect all views, quarantine slot.
- **Read-ahead:** the same wait serves up to `VICTORY_DEVMEM_RELEASE_AHEAD` (8) following released
  granules (a CPU walking a buffer faults once per 576 KiB, not per 64 KiB). Test `fault_back_reads_ahead_on_one_wait`.
- **Cost (est., from devmem 20-50 us per demotion + 64 KiB at ~10 GB/s staged = ~7 us/granule):** ~50 us per
  fault + ~7 us per granule; 1 fault/frame at 120 fps = < 1 % of a frame. Storm breaker unchanged
  (`VICTORY_DEVMEM_STORM` 64 demotions/frame turns promotion off); granules pinned to host after 2 demotions.
- **Bounded memory:** fault-back is per granule (+ read-ahead); a breaker trip or exit **never** evacuates
  released granules in bulk (`evacuate_pending_except`): a mass readback of GBs would need the RAM we released.
  Released granules come home only on a touch or a title remap (`evacuate_range`).
- **Failure is loud:** if the VRAM copy cannot be read (device lost), the view stays PROT_NONE, the fault is
  "real" (`false`), `release.lost_granules` counts it. Never zeros. Test `a_lost_vram_copy_is_never_shown_as_zeros`.
- Kernel `read(2)` into a released granule still EFAULTs (devmem.md hole 3); DirectStorage writes by page number
  through its own view, so it is unaffected, and textures' source pages are rewritten by DirectStorage only when
  streamed (a write to a released texture source granule = a CPU touch = fault-back first: fine, wasteful once).

## 4. Interaction with eviction R1 (`VICTORY_EVICT_TARGET_MB`)
- Buffers: unaffected (R1 only retires sampled textures).
- Textures whose source pages are released: the image is the **only** copy. Evicting it destroys the data.
  Rule implemented: `residency::evict_lru_if_over_budget` skips any image whose `made::span_of(key)` overlaps a
  released granule (`devmem::released_overlaps`; executor busy = skip). To evict such an image anyway the
  sequence must be: re-tile image -> host pages (fault-back of its source granules) -> then retire the image.
  That is the same readback path as texture fault-back (class table row 2), so it is implemented together
  with it. Until then the two features compose by exclusion (released images are never evicted).
- Consequence for a 6 GB card: with release on, evictable VRAM = images whose host pages are *not* released.
  The policy must therefore release textures only while VRAM is not under pressure, and on pressure
  *un-release* (fault-back) the coldest first, then evict. See 5.

## 5. A 6 GB card: what spills back to host
VRAM budget 5.5 GB = render targets ~2.3 + driver ~0.7 + staging 0.3 -> ~2.2 GB for migrated data. Priority
(highest VRAM value per byte first): GPU-only buffers read every frame (cull output, indirect args, instance
lists) > hot textures > cold textures. Spill order when `usage > target`: (1) cold textures: fault-back source
pages (if released) then evict the image (host holds it again); (2) buffer granules not written for N frames:
`demote` (readback, unprotect, free slot) -- these simply return to zero-copy host. Both are the existing
paths; the new piece is the pressure-driven choice, wired from `budget::current()` like R1. Host then grows
back by what spilled (worst case = today's footprint), never beyond it.

## 6. Budget table (GB; est. = estimate, measured = memfoot ledger)
Console reference: 13.5 (title budget, unified).
| scenario | host | VRAM | host+VRAM | note |
|---|---|---|---|---|
| today (measured, crawl-3/lw-on) | 16.9 | 8.9 | 25.8 | |
| + our overhead cuts R2/R3/R4 (est. -1.7) | 15.2 | 8.9 | 24.1 | memfoot |
| + buffers migrated & released, 2 GB (est.) | 13.2 | 10.9 | 24.1 | zero-sum: only moves; GPU reads at VRAM speed |
| + texture source pages released, 4.4 GB (est.) | 8.8 | 10.9 | **19.7** | the duplicate is gone |
| same, 6 GB card (VRAM 5.5; est.) | ~11.5 | 5.5 | ~17 | hot textures only in VRAM, cold ones back in host |
| unique bytes floor (title 12.3 + RT 2.3 + ours 2.5 + driver 1) | | | ~18 | no scheme goes below without shrinking title pools |
**Honest result: host+VRAM lands at ~18-20 GB, about 5 GB above the console's 13.5.** The title's own ~12 GB
of non-texture data (code, CPU heaps, audio, buffers) plus render targets and our fixed costs is already ~18 GB;
release removes the duplicates (-4.4 GB textures) and moves buffers; it cannot take the sum under 13.5 without
touching live title pools, which the memory rule forbids. Host RAM alone drops to ~9 GB (RTX 4090) / ~11.5 GB
(6 GB card), and VRAM <= 6 GB is met by R1 + spill. State this before promising "beat the console".

## 7. GPU runner commands (after the chunk split in 2.1 lands; today they only show `release.blocked_pinned`)
Build: `CARGO_BUILD_JOBS=8 scripts/shell cargo build --release -p victory -p victory-harness` in `.claude/worktrees/memmig`.
Run tail as in memfoot.md section 5. Gate order, one load each, stop on any Xid:
1. `env VICTORY_DEVMEM=1 VICTORY_DEVMEM_EXEC=1 VICTORY_DEVMEM_BITMAP=1 VICTORY_DEVMEM_MAX_MIB=256 VICTORY_DEVMEM_PROMOTE_MIB=16` (devmem.md step 3 must be clean first).
2. same + `VICTORY_DEVMEM_RELEASE=1 VICTORY_DEVMEM_RELEASE_MAX_MIB=256`: read `devmem.exec.release.*`
   (`blocked_pinned` > 0 and `granules_total` 0 = expected until 2.1), PSS drop in `smaps` lines vs step 1.
3. then 1024, 4096 MiB; with `VICTORY_EVICT_TARGET_MB=5000` for the 6 GB proxy. Pass: no Xid, `lost_granules` 0,
   `faultback_granules` per frame < 1, picture within noise, `other.memfd_xmem` PSS down by `release.bytes_now`.

## 8. Render targets, import-forced commit, and the chunk split (second pass)

### 8.1 Import-forced commit (coordinator question b)
G6: the driver faults a whole imported range in. Chunk imports are on demand (the pre-import worker is off by
default), but a chunk is 256 MiB, so one referenced byte commits 256 MiB. Numbers from lw-on (measured):
title physical allocations 7.48 GB (6.54 + 0.94); `phys.pinned_bytes` 6.94 GB; title CPU writes (DirectStorage
cumulative) 5.62 GB cached + 0.23 WC + 0.19 other = 6.04 GB; memfd PSS 6.0 GB at 40 s, 7.1 GB in crawl-3 at 90 s.
So **pinned minus written = ~0.9 GB (est., lower bound: the DirectStorage figure counts rewrites) was committed
only because we imported it**, growing as more chunks are touched; crawl-3 suggests 1-1.5 GB.
Direct measurement, new: `mincore` on each chunk's fresh mapping just before the import
(`phys.chunk_forced_commit_bytes` = `chunk_bytes` - `chunk_resident_before`), CPU-proven by
`mincore_counts_untouched_memfd_pages_as_not_resident` (3 touched pages = 3 resident; the import's populate = all).
Fix (no pool shrink): `VICTORY_PHYS_WINDOW_MIB=8` imports the 8 MiB-aligned window around a referenced address
instead of the 256 MiB chunk (<= ~900 imports for 7.5 GB, far below the 4096 allocation limit); pages nobody
references stay uncommitted.

### 8.2 Render targets (coordinator question a)
RT / UAV-texture images (`gpu_writable`, ~2-2.5 GB of VRAM, est.) stand for title addresses whose pages are never
CPU-written (the GPU writes the *image*, not the memfd: the same bytes are not even coherent today). Their host pages
are committed only by chunk imports. `VICTORY_PHYS_SKIP_RT=1`: when `made::track_writable_phys` registers such an
image, its backing pages are excluded from every future import and the chunks that cover them are retired
(re-imported clipped on the next bind). `=punch` additionally frees the already-committed pages
(`fallocate(PUNCH_HOLE)`) after the driver let go (`phys.rt_punched_bytes`). Risk: a raw GPU pointer into an RT
address is no longer imported (the guard answers its usual refusal; it read stale zeros before), and a CPU
read of RT memory sees zeros (it never saw GPU results). Not measured: the RT share of the 6.94 GB.

### 8.3 The chunk split (implemented, `crates/victory-gpu/src/phys/clip.rs`)
- Exclusion unit = 64 KiB page of a *backing* (aliased views share the pin). `exclude/include/any_excluded`.
- `clip_with(plan, run, address, align, window, excluded)`: the standard chunk plan cut to the part around the
  address with no excluded page (and to the window); `None` if the address itself is excluded; unclipped plans are
  returned unchanged, so nothing changes when no exclusion and no window is set. Clipped chunks get the id
  `1<<63 | start/align<<17 | len/align` (exact, never collides with a plain index). `place()` applies it;
  `import_at`/`import_span` return "no import" for an excluded address instead of falling back to a per-mapping
  import; the pre-import worker skips chunks with excluded pages.
- `retire_over(backing, at, len)`: removes every live chunk covering the pages from the table, drops every import
  window naming its buffer (`resource::drop_windows_of_buffer`, descriptors restamped), hands the chunk to
  `remap::retire_unlisted` (guard table first, freed after the GPU is past it) and answers `true` only when every
  such chunk is really dead (weak handles). `LinuxHost::unpin` = this for each granule; `exclude`/`include` are the
  new `Host` hooks the executor calls before the first `unpin` and on fault-back/give-up.
- Tests: no exclusion = plain plan; cut between two excluded pages; excluded address refused, neighbour survives;
  window sharing one id and cut by an exclusion; run offset not at the chunk start; retire with no chunks;
  executor order (exclude before unpin, include after fault-back or give-up).
- Known limits: assumes the VA and backing offsets are 64 KiB congruent; a view spanning excluded pages is cut (a
  shader reading across it hits the guard); more, smaller imports (watch `chunks_made`).

### 8.4 Updated budget (GB; est. unless noted)
| scenario | host | VRAM | total |
|---|---|---|---|
| today (measured) | 16.9 | 8.9 | 25.8 |
| + overhead cuts R2/R3/R4 | 15.2 | 8.9 | 24.1 |
| + import-forced commit removed (window imports; central 1.2, range 0.9-2) | 14.0 | 8.9 | 22.9 |
| + RT backing never committed (central 1.0, range 0-2; overlaps the line above) | 13.2 | 8.9 | 22.1 |
| + 2 GB buffers migrated and released (moves bytes) | 11.2 | 10.9 | 22.1 |
| + texture source pages released (-4.4) | 6.8 | 10.9 | **17.7** |
| same on a 6 GB card (VRAM 5.5) | ~9.5 | 5.5 | ~15 |
Floor (unique bytes): title non-texture ~7.9 + textures 4.4 + RT 2.3 + ours 2.5 + driver 1 = ~18; the table lands
at about that. **Still ~4 GB over the console's 13.5 GB**, ~2 GB over on a 6 GB card; the two new items close
~2-3 GB of the earlier ~5 GB gap, not all of it. Biggest remaining unknowns: the RT share of the pinned bytes and
the texture re-tile fault-back (the 4.4 GB row is not implemented).

### 8.5 GPU runner (all default off; one load at a time, stop on any Xid)
Baseline numbers first: any run prints `phys.chunk_bytes`, `phys.chunk_forced_commit_bytes` (the answer to (b),
no switch needed). Then, one switch per run, `--for 90`, compare `smaps` memfd PSS, `phys.chunks_made`, `phys.clipped_plans`,
`import` stage time, frames, picture:
1. `env VICTORY_PHYS_WINDOW_MIB=8` (watch `fallback_*`, import time per frame).
2. `env VICTORY_PHYS_SKIP_RT=1`, then `=punch` (read `phys.rt_punched_bytes`, `phys.retired_chunks`; picture must match).
3. devmem + `VICTORY_DEVMEM_RELEASE=1` (chunks now retire: `release.granules_total` > 0 expected, `blocked_pinned` small).
