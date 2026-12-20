# Host imports that pin the same pages again (2026-12-20)

CPU-proved only (unit tests + a model of the w216 shape; no GPU run, no game load). Code: `crates/victory-gpu/src/resource/reimport.rs`
(+ `reimport_tests.rs`, `overlay::cut`, hooks in `resource.rs`). Follows `mmap-lock-r2-2026-12-20.md` §2.

## What w216 says (`target/loop/w216-critpath-r2/counters-1-1.json`)

| counter | value |
|---|---|
| `import.phase.count` / `bytes` | 2,792 / 13.1 GB |
| `import.phase.reimported_bytes` | 8.69 GB = 66 % of the bytes |
| `import.phase.alloc_us` | 5.65 s (max 800 ms, 142 over 5 ms, 9 over 20 ms); prefault 2.6 s, pin 1.15 s |
| big imports (>= 32 MiB) | 62 = 7.43 GB (120 MB each) |
| `import.made_bytes` / `live_bytes` | 24.0 GB / 14.07 GB |
| `phys.chunk_bytes` | 10.86 GB (42 chunks) |

Reading it: `made_bytes` (24.0 GB) = host imports 13.1 GB + chunk imports 10.86 GB, and `live_bytes` 14.07 GB = chunks 10.86 + host
**3.2 GB**. So of the 13.1 GB of host imports only 3.2 GB are alive at the end: **9.9 GB were displaced**, and 8.7 GB of what was
pinned lay over ranges that already had an import (the rest of the displaced bytes are remaps). The 2,730 small ones are 5.7 GB
(`stamp_fill` 1,840 spans = 3.14 GB, `import_at` the rest); the 62 big ones are 7.4 GB.

A `VK_EXT_external_memory_host` import cannot be extended, sliced or shared: a bigger range is a new `vkAllocateMemory` that pins every page
again (~1.7 us a page under `mmap_lock`, w215), and it displaces the imports it covers. There is no "sub-range view" to reuse beyond what exists:
`device_room`/`import_span` already return a live import that covers the view (11.6 M `import.hits`). So the avoidable bytes are the pins
that exist only because a *later, bigger* import swallowed an earlier one.

## Where the reimports can come from (and what is now counted)

Every import has a **cause**; its buffer handle is tagged with it, and a later import that lies over it says what it displaced.
Not yet read from a run (the w216 counters predate these), so which row dominates is unproven:

| new import (`Cause`) | made by | how it swallows an older one |
|---|---|---|
| `chunk` | `import_at`: 64 MiB around an uncovered address | the chunk contains fill windows / spans made earlier inside it |
| `span_new` | `import_span_in`: a view no import touched | its range overlaps nothing; baseline |
| `span_grow` | `import_span_in`: view runs past the import under its address | the whole union `[old start, new end)` is imported again, once **per step** of a growing buffer (O(n^2)) |
| `span_union` | `import_span_in`: no import under the address, view overlaps held ranges | `coalesce_with_imports` unions every overlapping held import (up to 512 MiB) so two views sharing pages do not ping-pong |
| `fill` | `stamp_fill` 1 MiB grid windows | doubling of a continued window |
| `other` | only as an *old* kind: chunk windows, mirrors, replay imports | |

Counters (`counters-*.json`, only non-zero rows are printed):

| counter | meaning |
|---|---|
| `import.cause.<new>.{count,bytes}` | imports made, by cause |
| `import.reimport.<new>.<old>.{bytes,count}` | bytes of a `<new>` import lying over imports tagged `<old>`; the matrix says which pair is the 8.7 GB |
| `import.reimport.after_retire_bytes` | the overlap lay over a range a remap retired shortly before (last 4,096 retires): the pages came back |
| `import.retire.{calls,whole_bytes,hole_bytes}` | what remaps retired (whole import ranges) against what they changed (the window): `whole/hole` is what `VICTORY_IMPORT_PARTIAL_RETIRE` could keep |
| `import.grow.{made,headroom_bytes,skipped_cap,skipped_room}` | growth headroom granted / refused |
| `import.clip.{clipped,saved_bytes}` | chunks cut to their gap, bytes of imports not pinned again |
| `import.partial_retire.{windows,kept_bytes}` | remaps that retired a window only (opt-in) |

## Changes

| switch | default | `=0` / effect |
|---|---|---|
| `VICTORY_IMPORT_GROW` | on | no headroom: an extending import is exactly the view's end, as before |
| `VICTORY_IMPORT_GROW_MAX_MIB` | 64 | most headroom beyond the view per import |
| `VICTORY_IMPORT_GROW_LIVE_MIB` | 2048 | bound on the live bytes of grown imports (`import.grow.skipped_cap`) |
| `VICTORY_IMPORT_CLIP` | on | `import_at` always imports the whole 64 MiB chunk, as before |
| `VICTORY_IMPORT_CLIP_FIXED_US` | 1400 | the fixed cost of one `vkAllocateMemory` the clip weighs against pin time |
| `VICTORY_IMPORT_PARTIAL_RETIRE` | **off** (`=1` on) | a remap retires its whole import range |

None is a translation key (no warm).

1. **Growth headroom** (`reimport::grow_end`, in `import_span_in` for an import that extends one under the address). The import is made as
   long again as the one it extends (capped by `GROW_MAX_MIB`), so a buffer read further each frame is imported O(log n) times. The end is
   clipped to the **readable run** (the headroom is title memory that is mapped: no page is made resident that was not), to the **start of the
   next import** (so headroom never swallows one: that would be the reimport it exists to avoid), and to the 512 MiB span limit; the live bytes of
   grown imports are bounded by `GROW_LIVE_MIB` (a registry that drops imports `IMPORTS` no longer holds, like `stamp_fill_window`'s). `stamp_fill`
   spans (already doubling in `stamp_fill_window::window`) are left alone. Risk: a bigger import is retired by a remap in its headroom too
   (`GROWABLE_SPANS` logic is unchanged); the first import of a range gets no headroom.
2. **Chunk clip** (`reimport::clip_chunk`, in `import_at` after `host_gap_for`). A 64 MiB chunk over live imports pins them again. It is cut
   to the gap around the address (lo = end of the last import before it, hi = start of the first after) when pinning the overlap again
   (`over MiB x 435 us`, = 1.7 us a page) costs more than the other gaps' own imports would (`(gaps - 1) x 1400 us`, pessimistically every gap of the
   chunk is later wanted), and the gap is >= 256 KiB. So a chunk with two big imports and a hole is cut; a comb of many small windows is not
   (the prepaid whole chunk is cheaper there). The clipped import overlaps nothing it was clipped around (test), so it re-pins 0 bytes. Views
   across the seam are cut like at any chunk edge today (`stamp_fill` handles those). Not for `VICTORY_SPARSE_WINDOW`-flat addressing
   assumptions: that mode is off by default and the clip does not change a window's address.
3. **Partial retire** (opt-in; `overlay::cut`, `retire_window` in `resource.rs`). `retire_imports` removes *every whole import* that overlaps a
   remapped range, so a remap of 4 KiB re-pins the other 63.99 MiB at the next view. With `=1` only the remapped window leaves `IMPORTS`; the head and
   tail stay, name the same `VkBuffer` at the same device addresses, and the owner (`Held`) is keyed at the tail's start (`import_heal`'s rule: freed
   with the last range naming it; an owner no part names any more is retired as before, after `rekey_survivors`). Slots stamped from the hole are
   restamped (`on_import_retired`), the rest are not (their device address did not change). **Why off:** it changes which imports stay live across
   a remap, and the retire path has a history of faults (`h3-hair`, Xid 31) that only a GPU run clears; the whole-vs-hole counters say what it is
   worth before anyone turns it on. A remap that widened the range (a growable span, `GROWABLE_SPANS`) always retires whole.

Not done:
- **Union cap** (`span_union`): `coalesce_span_plan` imports the union of every held import a view touches (up to 512 MiB); the only way to
  keep a big import out of it is a policy for views that merely touch its edge. Wait for `import.reimport.span_union.*`.
- **Job threads**: an import on a job thread is already reached only after `device_room` / `phys::place` / the existing-import fast path answered
  no (`import_span_impl`, `import_span_in`); there is no deferred import (the title reads 0 from a range not yet imported: not safe, see
  `mmap-lock-r2` §2). Fewer and no-longer-swallowing imports are what cuts them (`t.import_vulkan.guest-*`).
- `phys.fallback_no_run` 979 (title memory that is not XMem pages cannot use a chunk): nothing to prefer there.

## Model of the w216 shape (`reimport_tests.rs`, `cargo nextest run -p victory-gpu w216_shape --no-capture`)

A set of live ranges; every import pins its whole range; the planners are the real ones.

| shape | imports | pinned MiB | pinned again MiB |
|---|---|---|---|
| a buffer read 1.7 MiB further per step to 256 MiB, no headroom -> headroom | 149 -> 10 | 19,163 -> 885 | 18,907 -> 629 |
| a buffer read 4 MiB further per step to 512 MiB, no headroom -> headroom | 128 -> 12 | 33,024 -> 2,364 | 32,512 -> 1,852 |
| 3 chunks of 4 live 14 MiB imports with 2 MiB gaps, touched in each gap: whole chunk -> clip | 15 -> 24 | 360 -> 192 | 168 -> 0 |

(The second row keeps linear growth past 64 MiB: the headroom cap. Pinned = 33 GB -> 2.4 GB is the model's size, not w216's: w216's
live imports are not one growing buffer. The rows say the planners do what they claim; the share of w216's 8.7 GB each cause carries is
what the next load reads.) Cost on the third row at 435 us/MiB + 1.4 ms/import: 177 ms -> 117 ms; wall-clock of the largest single
`vkAllocateMemory` (the lock hold) 64 MiB (27 ms) -> 14 MiB (6 ms).

## What the next load should read

1. `import.reimport.<new>.<old>.bytes` (sum = `import.phase.reimported_bytes`): which pair is the two thirds. If `span_union.*` dominates, the
   growth/clip changes cannot fix it: the next change is the union policy above. If `chunk.fill` or `chunk.span_*` dominates, clip is the lever;
   `span_grow.span_grow` or `fill.fill`: headroom.
2. With the switches on: `import.phase.reimported_bytes` and `import.phase.bytes` against w216 (8.69 / 13.1 GB), `import.phase.count`
   (should not rise by more than `import.clip.clipped`), `import.phase.alloc_us`, `alloc_over_20ms`, `alloc_max_us`, `count_big`.
3. `import.grow.made` / `headroom_bytes` against `skipped_cap` / `skipped_room`; `import.live_bytes` must not rise by more than the headroom
   (it is bounded by 2 GiB); `footprint` PSS must not move (the headroom is mapped memory: if it does, lower `GROW_MAX_MIB`).
4. `import.retire.whole_bytes` / `hole_bytes` (potential of partial retire) and `import.reimport.after_retire_bytes` (pages that come back: the
   share of the reimports a remap caused). Only then A/B `VICTORY_IMPORT_PARTIAL_RETIRE=1` (runtime, no warm) with `VICTORY_IMPORT_TRACE=1` to
   check the `import-retire` lines name only the hole.
5. A/B for fps: `VICTORY_IMPORT_GROW=0 VICTORY_IMPORT_CLIP=0` against the defaults; a picture/`alloc` difference between them is the regression
   test for the clip's seam cuts (`stamp_fill.span_tried` rising = views cut at clip seams).
