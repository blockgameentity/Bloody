# Table stamping: the structural options (2026-12-22, CPU only)

Data: `target/loop/w232-pcf-quarantine` (`counters-1-1.json`, `report.txt`). No GPU run, no bench in this round.

## Where it stands

- `table_stamp`: 52.8 ms/frame summed over five job threads (6,072 calls/frame, 8.7 us), 11.18 ms/frame on the
  critical path (frame 73.8 ms). 59M slot visits and ~50M stamp calls in the run; a copy of a stamped record
  (`stamp_memo.hit` unwritten, 93 % of hits) needs no write but still costs a ~1 us lookup.
- Why the lookup is needed: the stamped word is a *device* address, and what it should be changes under it
  (imports move and retire, tiles publish ~12/frame, `world_moves` ~410/s, texture retires).
- Also seen, not explained: `stamp_stall.stuck` 88 (max 916 ms), `table_stamp` in futex waits on the critical
  path. The lock is not identified.

## The options

| | removes | verdict |
|---|---|---|
| (a) shader translates title -> device | the address-state dependency of buffer records: >= 52 % of stamp calls (constants ~10.2M + placed-buffer runs ~15.7M of ~50M; textures/mixed <= 44 %) | **the way**, with (c) |
| (b) one device range laid out like the title's space | 0 slot visits (the CPU still writes and verifies each) | blocked: the driver excludes imported host memory from sparse buffers, the forced bind lost the device (`ceiling-2026-12-17.md` 4). Whether title memory can live in host-visible VRAM is unproven |
| (c) stamp at creation, copies free | alone 0 %: validity is mutable, every copy must be verified | with (a) a title-form stamp is a pure function of the record: verify becomes seal + tag bit, or nothing |
| (d) stamp at submit, used tables only | ~0 beyond owed tables (1.65M table sets already skipped) | `VICTORY_STAMP_DEFER` was slower live (w195-w198); no |

Emitter today: the resolve helpers read tag, length, address (+16) and stride from the slot (host import over
PCIe), then range-check the address against the guard's table. (a) adds three dependent loads per resolve of a
tagged address (the header word, root, leaf; in VRAM if placed there). Many resolves are hoisted out of loops
today (`VICTORY_RESOLVE_LICM`), not all (table below); **the GPU time is not measured**.

## Plan (the ms are estimates, none measured)

| stage | what | `table_stamp` on the path |
|---|---|---|
| 0, landed | `VICTORY_TABLE_SLOT_SKIP` off by default | 11.2 -> ~10.8 |
| 1, landed, off | page table and its lookup in the resolve helpers (`VICTORY_TITLE_ADDR=1`) | 0 (enabler) |
| 2, landed, off | the host publishes the table and tags buffer records; the CPU does the same work as before | 0 |
| 2b | a tagged record's scan checks seal + tag only (no memo lookup, no frame or world rule) | ~6 |
| 3 | textures through a GPU record -> Set 1 slot table, stamp at creation, no table scan | ~1 |

A 10x cut needs stage 3. Stage 2 alone is under 2x.

### Stage 0

Runs w220..w232: the slot digests applied to 20-70k tables of ~7.4M misses and left ~10-30k of ~60M slot visits
alone (w232: 32,768 tables, 15,787 slots), while every miss of a hooked table paid an xxh3 per slot, a `Vec`
and a mutex in a 64k-entry array. The estimate of 0.35-0.45 ms/frame on the path (3-4 % of `table_stamp`) comes
from that work, not from a bench. Runtime switch, no warm; `=1` = old. Skipped slots are now stamped by the
ordinary path (witness, memo), which writes the same bytes
(`the_bytes_a_partial_stamp_leaves_are_those_of_a_whole_one`).

### Stage 1 and 2: what is in the tree

`VICTORY_TITLE_ADDR=1`, off, keyed. The source edit changes the translator hash: the next load needs a warm even
with the switch off.

- Stamped word: `TAG (bit 63) | (title - 0x70_0000_0000)`. Window 64 GiB; every XMem arena of w232 lies in
  `0x70..0x80_0000_0000`.
- Table: one `u32` per 64 KiB granule (device address >> 12, 0 = none), 4 MiB, host-visible and device-local
  (`Class::Upload`), written in place. Its address is at guard header +48.
- Tagged: buffer views (not constants, not textures) whose device address is what a plain host import answers,
  with every granule of the view wholly inside that import. Everything else keeps the device stamp: partial
  granules, device addresses not 4 KiB aligned or past 2^44, VRAM tile answers, device-local windows, top-level
  structure views, the heap-scan and constant-view paths.
- The stamped length is clamped by `stamp_room` from the device address before tagging, as before.

### The lookup: which form, and why

| | dependent loads per resolve | needs | span |
|---|---|---|---|
| two levels (stage 1 as first built) | 3 (header, root, leaf) | device address only | 2^40 |
| (a) flat 2^24 entries, sparse | 1 | `sparseBinding`, `sparseResidencyBuffer`, `residencyNonResidentStrict` (else a zero page bound over every hole), a sparse queue for binds, and the two-level table as fallback | 2^40 |
| (b) reuse root and leaf within an invocation | 1-3 | a cache keyed on the address bits, per invocation | 2^40 |
| **chosen: flat window, header word cached** | **1** | `bufferDeviceAddress` only | 2^36 at `0x70_0000_0000` |

The window makes (a)'s flat table small enough to be an ordinary 4 MiB buffer, so no sparse features, no binds and
no second code path; Pascal has all it needs. What (b) was after is in it: the table's address is read once, in
`main`'s entry block, into a `Private` variable. An address outside the window keeps the device stamp.

**Hoisting** was checked first (12 kernels, `%main` off against on): 11 show only added blocks, no line removed or
moved, so `RESOLVE_LICM`/`GVN_ROOT` hoist a translated resolve exactly where they hoisted the plain one (the
lookup is inside the helper they act on). The exception is `edd83d08`: the larger helper crosses the inline
budget there, and 4 `translate_title` and a few typed-load calls stay calls. The copies in loops are
`inline_loops` putting helper bodies into loops, as it does with the switch off.

### The in-flight rule

An entry is read by a submission at any time while it runs. When an import moves or memory is unmapped, every
submission recorded or issued before the change may still read the old entry; a submission issued later may read
the old or the new one.

What keeps that safe is not the table. **A translated address goes through the pointer guard like any device
address**, and the guard's listing is what holds import memory:

1. A retired import stays alive and listed until the graphics queue is `MARGIN` (256) submissions past the
   retire and the compute work issued before it is done (`remap::retire_unlisted`). Then it is unlisted, and it
   is freed only after the table without it is published and drained.
2. So an old entry names listed, live memory or an address the guard refuses (loads 0, stores dropped). It can
   not reach freed memory. This is the same guarantee a stale device stamp has today.
3. An entry is written only with the import table held for reading, and only for granules wholly inside one
   import, whose memory is the title's live pages (an import is never a copy: nothing is half-copied).
4. A change of the import table (`overlay::insert`/`remove`, `retire_range`, `register_import`,
   `drop_windows_of_buffer`) queues a `Refresh` on the same retire list, holding the entries as they are at the
   change. When the old work has drained, each of those still unchanged follows the current import or goes to 0;
   one published since stays (applying the map's newest state to it would take a later change's memory from
   work that is still allowed to read it: the randomised test found exactly that). A restamp publishes the new
   mapping sooner.
5. An entry is one aligned `u32`: a concurrent reader gets the old or the new value.
6. Tile promotion and demotion do not touch the table: it maps host imports only. A restamp after a promotion
   writes the window's device address over the tagged word, as it does over a device stamp.

Limits of the guarantee: it is about memory safety and about work from before a change. After a move, a later
submission whose record was not restamped follows the table: the new pages (which is what the title's address now
means), where a device stamp would have read the retiring ones; after an unmap it reads the old pages until the
retire list drains, then nothing, as a device stamp does. If the device address of freed memory were given
to a new import, an entry not yet refreshed would read that; a refresh is due no later than the free (it is late
only when the import table was busy at that moment), and the randomised test covers only its own addresses.

Without the pointer guard the module does not translate, and the host publishes no table (`title_pages_open` runs
only from `sanitize::open`).

### Host readers of a stamped address

| reader | how it is safe |
|---|---|
| `stamp_cas::holds` (memo, witness, "already stamped") | a tagged word that translates to the wanted device address counts as held |
| `stamp_note` read-back warning | same |
| stamp memo, stamp index, heap mirror, `stamp_room` | keep the device address, taken before tagging |
| `parameters_in` | root parameters, not slot words |
| taint, placement census | read words 0..3 (object and view), not +16 |
| table mirror, table cache, table shared | copy and compare bytes |
| tex_lazy | texture records only; never tagged |
| indirect, vertex and index binds | the title's own GPU addresses, not records |
| frame dump, capture and replay, `DUMP_VIEWS`, `DUMP_BUFFER`, image dumps, desc trace, stamp verify, scratch audit, stamp traces, placement kernels | **nothing is tagged while one of their switches is set** (`title_stamp::HOST_READERS`) |

GPU readers: the five resolve helpers that read +16 (`resolve_table_view`, `resolve_table_address`,
`resolve_table_bounds`, `resolve_table_load_stride`, `resolve_table_write`), each with a test. A hand-made module
(`VICTORY_SPIRV_OVERRIDE`) would see the tagged word; the guard refuses it.

### Tests (CPU)

- `tests_title_addr`: per helper, tagged = device-stamped stores; untagged passes; unpublished, unmapped and
  past-window drop. Off = the module as before.
- `title_stamp` tests: 3,000 random maps, moves, windows, unmaps and stamps with submissions in flight, against
  the real retire list and import-map edits; every record that was current at submit (table = import map) reads
  live, listed memory holding its title address until the submission completes. The same run with the wait removed fails (8 of 8
  seeds).
- `title_pages`: whole granules only, unencodable addresses refused, refresh adds nothing.
- Not tested: the Vulkan allocation and header write (`title_pages_open`), and the stamp paths end to end (they
  need a descriptor record and an import from a device).

## GPU cost of `VICTORY_TITLE_ADDR=1` on w232's top 10 pipelines (static SPIR-V, 2026-12-22)

`scripts/kernel-static` off/on, wave 32, the 12 stages of the ten pipelines of `report.txt`'s `tax` list, on
this branch after the merge of `main`. A tagged resolve is now about **27 SPIR-V instructions and 1 dependent
load** (the two-level walk: ~44-49 and 3). Every module also reads the table's address once (the +1 load and
~40 instructions below). "copies" = added global loads less that one.

| program | ms/frame (pipeline) | instrs off -> on | copies | of them in a loop |
|---|---|---|---|---|
| b2c93c42 ShadowMasks_Checkerboard_NoHair | 3.1 | 32748 -> 33166 (+1.3 %) | 15 | 14 |
| af41f5f8 + 3e15e653 LinearDepthSkin | 1.8 | +40 each (+0.3 %, +11 %) | 1 + 1 | 0 |
| e93df671 GatherRaymarchedLocalLights16 | 1.8 | 30179 -> 30654 (+1.6 %) | 16 | 15 |
| 19f092b5 ScreenProbes_ActivateRays | 1.6 | 74353 -> 77769 (+4.6 %) | 126 | 125 |
| 0c9f3d9e ShadowMasks_HairOnly | 1.4 | 41439 -> 41857 (+1.0 %) | 15 | 14 |
| 606e9bee + 000d0757 TiledLighting | 0.8 | +40 each (+5.5 %, +0.3 %) | 1 + 1 | 0 |
| 5f4a8014 FinalGather | 0.8 | 7735 -> 7775 (+0.5 %) | 1 | 0 |
| 8e2d5008 ReconstructRaymarch | 0.8 | 15337 -> 15377 (+0.3 %) | 1 | 0 |
| 4f426e1f SSSPrefilterHalf | 0.7 | 4878 -> 4919 (+0.8 %) | 1 | 0 |
| edd83d08 ScreenProbe_RayMiss | 0.7 | 40782 -> 42041 (+3.1 %) | 43 | 42 |

"In a loop" is static: how often a copy runs per invocation is not known. `19f092b5` needs
`VICTORY_WARM_TRANSLATE_MAX_S=3600` in a debug build.

**Against the CPU side:** the switch saves **0 ms** today: stage 2 tags records but the CPU does the same work.
Stage 2b's ~5 ms of `table_stamp` on the path is an estimate. The GPU side is real added work, one dependent load
per resolve, in loops in five of the ten. So it **stays opt-in**.

## Not proved

Any live run at all; any gain (stage 2 saves nothing); the GPU time of the lookup; that a 4 KiB-aligned import
address is what this driver gives (else nothing is tagged: see the gate below); untracked copies of a tagged
record across a tile promotion (they keep reading the host import, as device-stamped copies do).

## GPU run that settles it

One warm and one A/B, same build, runtime otherwise plain:

1. `scripts/load --warm ta-base` then `scripts/load --warm ta-on VICTORY_TITLE_ADDR=1` (keyed: two SPIR-V sets).
2. `./target/release/victory-soak --ab-live 'plain,VICTORY_TITLE_ADDR=1' --ab-skip-warm` with the load's flags,
   under `scripts/gpu`. Read GPU ms/frame and the five pipelines of the table above, the log line
   `the title table is published`, no Xid, `ptr_guard.refused` not above plain, and the same picture.

The switch only costs GPU time until stage 2b exists. Stage 2b is worth building if that GPU delta is under the
~6 ms of CPU path it could remove, and the run is GPU-idle enough for the CPU side to matter.
