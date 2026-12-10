# Release after migrate (`VICTORY_DEVMEM_RELEASE=1`)

Builds on `docs/design/devmem.md` (classifier, PROT_NONE executor, SIGSEGV park, epochs) and
`docs/design/memfoot.md` (ledger). Branch `memmig` = devmem rebased on main. Default off, Linux only,
discrete GPUs only (devmem is already forced off on UMA: on the Deck host memory *is* the GPU's, nothing
to migrate and nothing to release).
Status: executor logic proven on real memfds (`tests/release_memfd.rs`, 8 tests); Linux host glue compiles;
**not run on a GPU; the chunk-import split (2.1) that makes release effective live is NOT done.**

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

### 2.1 The pin problem (why the Linux host answers "blocked" today)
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
