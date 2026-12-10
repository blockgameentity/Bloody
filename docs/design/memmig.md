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

## 9. Texture source-page release (`VICTORY_DEVMEM_RELEASE_TEX=1`, default off) - pass 3

Done (CPU-proved): `victory-devmem/src/exec/tex.rs` (`Executor::release_texture(id, va, len)`, texture-granule states
Pending -> Released -> restored/Lost, `tex_fault`, `unrelease_range` for eviction, `tex_forget_range` on a remap,
counters `tex_released_granules`/`tex_faultback_granules`) and `Host::restore_texture(id, va, len)` (default: error).
Semantics: protect + exclude + mark, then unpin + punch once the GPU passed the mark and the granules were quiet; one touch
of any granule rebuilds the WHOLE texture (a retile walks whole mips), unprotects and re-includes; a touch before the punch
cancels; a failed restore leaves the pages PROT_NONE (`lost_granules`), never a wrong byte. 5 real-memfd executor tests.

Byte exactness (`victory-gpu/src/devmem/retile.rs`, `TexPlan`): the pages come back as `Layout::tile` of every level's rows
(the same `Layout::detile/tile` walk the CPU detile and `texcopy` use) into zeroed pages. That equals the original bytes only
if the title's pages held texels plus zero padding, so `TexPlan::verify_exact(memory)` (detile all levels, tile into zeros,
compare) is the gate run on the real bytes BEFORE a texture is offered; any stray byte in padding/tail slack refuses release.
Tests: RGBA8/BC1/BC7, 4KB_S and 64KB_S, 256/512 px, 1, 2 and 10 mips: identical; a dirtied padding byte is refused; a memfd
punch (st_blocks 0) then restore is byte exact. Not yet in: the producer of `TexPlan` input in `victory-gpu` (candidate
selection: complete same-format image, no `mip_shift`, no packed neighbour, every granule byte covered) and
`LinuxHost::restore_texture` (needs the image's per-level rows: `vkCmdCopyImageToBuffer` per level into a staging buffer
(BC: blocks via the BLOCK_TEXEL view, as the G5 gate showed), then `TexPlan::restore` and a write into the memfd through the
side mapping; the compute re-tile shader `retile_spirv` exists for >= 4 byte elements but the CPU walk is exact and the
copy is the cost, so the GPU shader is an optimisation of the tile half only, to measure after the first live run).
So there is no live effect yet; the 4.4 GB duplicate row is unlocked by that wiring, not by this commit.

## 10. Compressing cold memory (MADV_PAGEOUT + zswap): evaluation

Machine: zswap enabled (zstd, max_pool 25 %, shrinker on), 64 GiB swapfile (11 GiB used), no zram. The counters say the pool
is already saturated by the desktop: `zswpout 132.6M` vs `zswpwb 64.2M` (about half of stored pages written back to disk).
Probe `scripts/pageout_probe.c` (128 MiB anon, `MADV_PAGEOUT`, then a one-word touch of every page, this machine, under load):
| page content | pageout | fault-back mean / p50 / p99 / max |
|---|---|---|
| mostly zero (reserved heap, touched once) | 5.7 us/page | 4.1 / 3.9 / 7.9 / 151 us |
| pointer/table-like | 13.7 us/page | 7.7 / 7.3 / 13.3 / 217 us |
| random (incompressible) | 8.9 us/page | 1.8 / 1.7 / 3.6 / 27 us (bypassed zswap or swap cache) |
| 1/3 each | 10.0 us/page | 4.9 / 3.8 / 10.6 / 134 us |
All 127 of 128 MiB left RSS. A fault costs ~4-8 us (an in-RAM zswap hit); pageout ~6-14 us/page, i.e. 1 GiB = 1.5-3.5 s of
one core. A page that zswap evicted to disk costs a disk read (tens to hundreds of us; the `>100 us` tail).
Verdict: works on this desktop, but the savings are small and bounded by what is idle AND not pinned:
- Cannot apply: anything a Vulkan import pins (phys chunks 6.9 GB, 64 MiB mapping imports), the memfd XMem pages while
  imported (MADV_PAGEOUT does not touch shmem pinned by the driver), GPU-visible heaps.
- Candidates: title `VirtualAlloc` anon heaps (2.2/1.2/0.6 GiB blocks, 2.5 GiB resident in the 35 s smaps), our mimalloc
  heap, glibc arenas (1.5 GiB), `shaders.rpf.containers` (file-backed: simply `MADV_DONTNEED`/drop, re-read from disk, no swap).
  Untouched reserved memory is never resident, so it saves nothing: the "audio heap never touched" is already free.
- Deck: no swap by default (SteamOS has zram 1 GiB-ish only), 4 cores competing with the title: a pageout daemon burns the
  CPU the title needs and zram eats RAM it compresses into. Only a net gain for pages idle for a long time; keep OFF there.
- Risk: the title's heap pages are touched by the allocator on free/alloc without notice (the faults cost 4-8 us each, 2-3
  frames' worth of 3.3 ms budget at 300 fps if a hot path hits them): never page out anything touched in the last N s.
Number for "title pages idle more than N s": needs the live process. Measure on the runner with unprivileged clear_refs
(`echo 1 > /proc/<pid>/clear_refs` resets Referenced; after N s read `Anonymous:` minus `Referenced:` per anon mapping in
`/proc/<pid>/smaps`, excluding mappings whose `VmFlags` has `io`/is a memfd/imported ranges). Do N = 5, 15, 30 s during a
steady world load; that idle-anon total is the upper bound of this idea (guess from the 35 s smaps: <= 1-1.5 GiB of the
4.3 GiB anon, so a zstd ~2.5x ratio would free <= ~0.8 GiB, versus 4.4 GiB for texture release). Default: not implemented.

## 11. Texture release wired (pass 4): `devmem/texrel.rs`, `target/texsrc.rs`, `victory-vulkan/src/image_rows.rs`

Flow (all behind `VICTORY_DEVMEM=1 VICTORY_DEVMEM_EXEC=1 VICTORY_DEVMEM_RELEASE=1 VICTORY_DEVMEM_RELEASE_TEX=1`):
1. `devmem-tick` (1/s) calls `texrel::scan`: up to 16 not-yet-seen read-only uploaded textures / 96 MiB per tick.
2. Per texture, refusals are counted: `from != 0` or image/layout shape mismatch (`refused.shape`), `mip_shift != 0`
   (`refused.mip_shift`: O14 drops mip 0 from the image of every large read-only texture, so these cannot be reproduced;
   the O14 clamp is now opt-in (`VICTORY_MIP_CLAMP=1`), so by default this count should be ~0), no/multi-plane layout (`refused.format`), span smaller than
   the layout (`refused.span`) or no whole 64 KiB granule inside it (`refused.smaller_than_a_granule`), pages unreadable.
3. Proof 1 `TexPlan::verify_exact` on the title's bytes (`refused.verify_exact`: padding/tail slack not zero).
   Proof 2: the VRAM image is read back per level (`image_rows::read_levels`) and compared with the rows the layout
   detiles out of the pages (`refused.image_mismatch`: wrong format/size/stale image; `refused.image_read`: copy failed).
   Both happen BEFORE any page is touched, so a texture that passes restores bit-identically by construction.
4. The interior granules (whole 64 KiB granules inside the texture; edge granules shared with neighbours stay on the host)
   go to `Executor::release_texture`: refused when granules are not Host state (`tex.refused_not_host`), aliased views
   overlapping another release (`tex.refused_alias`), or protect/prepare failure (`tex.refused_other`). Aliased views of the same
   pages are all protected and any of them faulting restores the texture.
5. Release = unpin + punch as for buffers. Fault-back: `Host::restore_texture` -> `texrel::restore`: read levels from the
   image, `TexPlan::restore`, write the interior granules through a memfd view; a failure leaves the pages PROT_NONE
   (`devmem.tex.faultback.failed`).
Eviction skips textures whose pages are released (`released_overlaps`) as before.

Counters (counters-*.json / report footprint): `devmem.tex.candidates`, `.offered`, `.refused.*` (above), `.verified_bytes`,
`.faultback.count|failed|bytes|us_total|us_max`; executor side `devmem.exec.tex.released_granules`,
`.released_bytes_total`, `.released_now` (textures), `.faultback_granules`, `.refused_alias|not_host|other`;
`devmem.exec.release.bytes_now` is released bytes now (buffers + textures). Fault-back ms = `us_total / count / 1000`.

Tests (CPU): victory-devmem 68 (texture state machine, alias-view touch, cancel, eviction, lost image, pinned),
`devmem::retile` 3 (RGBA8/BC1/BC7 1-10 mips exact, dirty padding refused, memfd punch+restore). Device (runner):
`victory-vulkan copy_memory_tests::read_levels_returns_every_requested_level_tight` (ignored by default).
The `dirty::live` flake: the test named granules by address of a mapping that was only 4 KiB aligned, so a write could land
in the neighbouring granule depending on where mmap put it; the maps are now 64 KiB aligned.

Runner commands (one game load each, PSS counted; `HEAVY_EXCLUSIVE=1`, `--max-rss 20480`):
```
A: VICTORY_DEVMEM=1 VICTORY_DEVMEM_EXEC=1 VICTORY_DEVMEM_RELEASE=1                              (buffers only)
B: A + VICTORY_DEVMEM_RELEASE_TEX=1
C: B + VICTORY_MIP_CLAMP=1                                                                      (O14 VRAM saver, quarter-size images: expect refused.mip_shift to rise)
scripts/gpu env VICTORY_GATES= cargo nextest run -p victory-vulkan --run-ignored only read_levels   (device test, once)
```
Read from report/counters: `devmem.tex.candidates/offered`, each `refused.*` (the mip_shift share says how much C is worth),
`devmem.exec.tex.released_bytes_total`, `release.bytes_now`, `devmem.tex.faultback.count/us_total/failed` (expect ~0 faults:
textures are never CPU-read after upload; any storm means a CPU reader of released texture pages, e.g. a re-upload),
PSS vs A, frame time p50/p99, and `devmem.tex.refused.image_mismatch` must be 0 or small and explainable. Abort condition:
`faultback.failed > 0` or a SIGSEGV at a released texture address.

## 12. Full-resolution textures: VRAM estimate and eviction as the safety net

Correction: with the O14 clamp off the eligible textures' images are ~4x larger (the clamped image was the chain from
mip 1 = 1/4 of the full chain), not 4/3.

**Estimate (lw-on, clamp was ON in that run)**: `image.live_bytes` 4447 MiB (35,145 images). Per `memfoot.md`: 677 wc-streamed
textures = 2071 MiB (avg 3.06 MiB: large, the O14 candidates) and 42,816 cached textures = 1516 MiB (avg 36 KiB: far
below 1024 px, not eligible). If all 677 are eligible (upper bound): 2071 -> ~8280 MiB, +6.2 GB, total VRAM 8.9 -> ~15 GB, over 55 %
of a 22 GB budget (12.1 GB) so eviction WILL run. If half are: +3.1 GB, ~12 GB. Lower bound: others in the 1516 MiB being eligible
only adds. The logs hold no per-image size histogram, so this is a range (+3 .. +6.2 GB), now measurable: new counters
`footprint.vram.o14_eligible_n/bytes` (uploaded read-only textures the clamp would halve, at their current size: multiply by 4 for
what a clamped run held) and `footprint.vram.textures_bytes`.

**Eviction as the safety net, checked (target/residency.rs, victory-vulkan/src/budget.rs)**
- Budget: `heap_budget` of VK_EXT_memory_budget is the per-process estimate the driver gives *after* other processes' usage
  (it shrinks when the desktop / VRChat allocate); `heap_usage` is this process only. The trigger `usage > 55 % of budget` is therefore
  relative to what is left for us. Caveat: both are summed over every DEVICE_LOCAL heap (a ReBAR BAR heap is counted in both).
  No CPU test possible beyond the arithmetic (existing `budget` tests); read `budget_device_bytes`/`usage_device_bytes` in a run
  while VRChat is open.
- Victim order: least recently *bound*, not sampled. `Target.last_used_frame` is refreshed when a texture is bound/stamped
  (`touch`, `view_from`), and a bindless heap texture that is sampled every frame through an already-stamped slot is NOT touched.
  So for heap textures the order is oldest-stamped first, and a hot one can be evicted. Nothing observes per-draw sampling of
  bindless slots (the RESIDENT/WANTED bitmaps in `residency.rs` exist but nothing calls them: no shader feedback is wired).
  Unit test: `victims_are_least_recently_used_first_and_stop_when_enough_is_freed`.
- Coming back: **it did not.** Eviction retires the image and clears the Set 1 slot to the stand-in, but a heap descriptor stays
  `Done` and is only re-stamped when the title rewrites it (`gather`: `words != seen || Open`), so an evicted bindless texture
  stayed on the stand-in (white) permanently (table-root textures were re-resolved per publish and did come back). Fixed:
  `list/heap_owners.rs` remembers the heap slots stamped per placed texture (`stamp.rs`), and eviction calls
  `heap_roots::retry(slot)` for them (`reopen_for`), so the next publish re-stamps; with lazy textures (default) the slot is on the
  stand-in until a `tex-make` worker has rebuilt the image at full resolution from the title's pages (still resident in host
  memory, unless texture release took them: those are skipped by eviction). Counter `footprint.vram.evict_reopened_slots`.
  The delay is not provable on the CPU: at least one publish plus the worker's detile/upload (p50 131 us, p99 11.5 ms per texture
  in lw-on `t.texture`), so usually one to a few frames of stand-in. A hot texture evicted by the order above flickers, then its
  bind refreshes `last_used_frame` and protects it for 16+ frames.
- Not done (needs the GPU): measuring flicker/thrash. Runner: `VICTORY_EVICT_TARGET_MB=9000` (forces eviction on the 4090) vs unset,
  `--screenshot last`, `evicted`, `evict_reopened_slots`, `t.texture.*` counts (re-uploads), fps p99 and a picture compare after
  settling. Watch for `evicted` growing without bound (thrash). A shader-side residency feedback (the unused WANTED bitmap) would make
  the order truly least-recently-sampled; not built.

## 13. Least-recently-SAMPLED eviction (`VICTORY_TEX_FEEDBACK=1`, default off)

**Host-only first (measured, rejected).** The heap is bindless: what a draw "can reach" is the whole descriptor heap, so a host
mark at each draw/dispatch is all ~35k bound slots (coarse to the point of marking everything, which says nothing) and costs
263 us per draw (debug build; 1.3 s/frame at 5000 draws, `feedback::tests::host_marking_cost_...`, ignored microbenchmark). Rejected on both
counts. (Root-table textures already refresh per publish.)

**Shader-side (built).** `victory-spirv-emit/src/emitter/tex_mark.rs`: after the Set 1 slot is read from the stamped descriptor, an
`image_sample`/`image_gather`/`image_load` with a non-zero valid slot does `OpAtomicLoad` of the slot's bit and only when clear one
`OpAtomicOr` (a hot texture = one cached load per sample, not an atomic: the `VICTORY_PTR_COUNT` lesson). The bitmap (262,144 bits =
32 KiB, double-buffered, BAR-visible) is found through the pointer-guard header at byte 24 (`HEADER_SAMPLED_AT`, 0 = none), exactly
like the devmem write bitmap: no parameter slot, no layout change; needs the guard (default on). `victory-vulkan/src/tex_feedback.rs` flips the
header's pointer and returns the set slots of the one the GPU just left (no sleep; a late mark lands in the next window). Keyed in the 3 shader
caches (`VICTORY_TEX_FEEDBACK`). `target/feedback.rs`: `pump` every 4 frames records `SAMPLED[slot] = frame`;
eviction's candidate age is `max(last_used_frame, SAMPLED[any bound slot])`. Cost model (debug): pump 0.41 ms per take at 37k marked slots =
~0.1 ms/frame amortised, fold 0.12 ms for 45k targets per eviction pass. GPU cost is unmeasured (one load + compare per sample per lane; run it).

**Thrash guard.** `Thrash`: an evicted texture is pinned against eviction for 600 frames, doubling each time it comes back and is evicted again
(cap x16, reset after 4x the pin). `pick_victims` orders unpinned least-recently-sampled first and takes pinned ones only when that is not enough.

Tests: `tex_mark` emitter test (one load + one atomic or per sample, spirv-val clean, none when off), `drain`, `record`, `Thrash`, `pick_victims`
(pinned last), vulkan/emitter contract constants. Unmeasured: shader cost, flicker rate. Runner: A = `VICTORY_EVICT_TARGET_MB=9000`; B = A +
`VICTORY_TEX_FEEDBACK=1` (cold translate: the shader cache key changed, warm first or compare after a warm); read `tex.feedback.pumps/marks_seen`
(marks_seen > 0 proves the shader marks arrive), `evicted`, `evict_reopened_slots`, `t.texture.*` re-uploads, fps p50/p99 against A and against no
eviction at all (GPU ms of the top shaders: `--ab-live`).

## 14. Read-hot placement (`VICTORY_DEVMEM_HOT_READS=N`) and where the GPU's reads come from

Title buffers are host imports read over PCIe. The census already knew which granules the GPU wrote;
it now also keeps, per 64 KiB granule, **read heat** (reads per frame, x16, a 7/8 moving average) and
**read bytes** (`victory_devmem::ledger`).

- **Measure (always with `VICTORY_DEVMEM=census`):** `devmem.read.host_bytes`, `devmem.read.vram_bytes`,
  `devmem.read.vram_permille` (cumulative, from the roots of every compute dispatch and one in
  `VICTORY_DEVMEM_DRAW_SAMPLE` (8) draws counted with that weight; attributed to VRAM when the executor
  holds the granule at the time of the 1 s tick / 10 s counters dump). Bytes per frame =
  delta / delta of `devmem.read.frame`. Not seen: vertex/index buffers (outside the roots) and bindless
  resource-heap reads, so it is a lower bound of the PCIe traffic, exact for table/root-pointer reads.
- **Place:** `policy::hot_candidates`: granules the GPU never wrote, the CPU quiet on (`Kind::ReadMostly`),
  heat >= N, hottest first within `min(policy budget left, per-tick bytes, hot_room)`, no minimum run
  (small constant buffers are the point). `hot_room` = `VICTORY_DEVMEM_HOT_PCT` (50, below the 55 % where
  texture eviction starts) of the `VK_EXT_memory_budget` budget minus usage: 6 GiB on Pascal ->
  3 GiB total, device-local use included. UMA keeps devmem off (unchanged).
- **Coherence:** unchanged executor: every view is PROT_NONE before the copy, a CPU touch faults the
  granule back (bytes read back from VRAM), the demotion goes into the ledger (CPU active -> not a
  candidate for `quiet_frames`; two demotions ban it). Read-hot runs are also fed to the CPU-write scan
  (uffd-wp / PAGEMAP_SCAN) so a write seen before the placement keeps the granule home.
  `VICTORY_DEVMEM_RELEASE=1` then punches the host copy (no byte held twice).
- **Limits:** granules the GPU writes keep going through `candidates` (unchanged); CPU-written hot data
  (per-frame constant uploads) is not placed (stays zero-copy); the placement needs `VICTORY_DEVMEM=1
  VICTORY_DEVMEM_EXEC=1` and a phys run covering the granule (same ban list as before).
- Tests: ledger heat/bytes/hot_runs, policy hot_candidates (off by default, hottest within budget,
  CPU/GPU-written excluded, cools off), `hot_room`, executor end-to-end (place, CPU touch fault-back,
  not re-offered), gpu-side byte attribution and draw sampling.
