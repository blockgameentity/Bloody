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
| 1, landed, off | page table format (`victory_vulkan::title_pages`) and its walk in the resolve helpers (`VICTORY_TITLE_ADDR=1`) | 0 (enabler) |
| 2 | the host publishes the table (imports, tile publishes), buffer records are stamped as tagged title addresses, their scan only checks seal + tag | ~6 |
| 3 | textures through a GPU record -> Set 1 slot table, stamp at creation, no table scan | ~1 |

A 10x cut needs stage 3. Stage 2 alone is under 2x.

### Stage 0

Runs w220..w232: the slot digests applied to 20-70k tables of ~7.4M misses and left ~10-30k of ~60M slot visits
alone (w232: 32,768 tables, 15,787 slots), while every miss of a hooked table paid an xxh3 per slot, a `Vec`
and a mutex in a 64k-entry array. The estimate of 0.35-0.45 ms/frame on the path (3-4 % of `table_stamp`) comes
from that work, not from a bench. Runtime switch, no warm; `=1` = old. Skipped slots are now stamped by the
ordinary path (witness, memo), which writes the same bytes
(`the_bytes_a_partial_stamp_leaves_are_those_of_a_whole_one`).

### Stage 1

- Format and walk: module docs of `title_pages.rs` and `emitter/title_addr.rs`. Tag = bit 63 of the address
  word; 64 KiB granules; 40-bit span; root address at guard header +48. Unpublished, unmapped or out of span =
  null view.
- Only whole granules are mapped. A view that is not `covers()`-ed is stamped with a device address, as today.
- Calls sit in the five resolve paths that read +16 (`memory_guard`, `memory_guard_fns`, `load_bounds_emit`,
  `resolve_write`, `view_direct`).
- Keyed in both key lists. Off = the module as before (`off_is_the_module_as_before`).
- The source edit changes the translator hash: the next load needs a warm even with the switch off. Batch it
  with other emitter changes.
- Nothing publishes the table and nothing tags an address yet: do not set the switch on a live run.

Tests (CPU): `tests_title_addr` (direct and bounded resolves: a tagged address with the table stores what the
device address stores; untagged passes; unpublished, unmapped and past-span drop), `title_pages` unit tests,
key audit. The modules built are `spirv-val` clean.

### Stage 2, what has to be solved

- Publish order: the table must change only when no in-flight submission still needs the old entry. This is
  the main risk (tile publishes and import retires).
- A test or audit that every reader of the slot's +16 goes through `title_address`: the sim runs one program in its
  direct and load-bounds variants, not each of the five helpers on its own.
- The stamped length is no longer clamped by `stamp_room`; the guard's reach on the translated address has to
  cover that.
- CPU readers of stamp words (`desc_trace`, frame dump, capture, `STAMP_VERIFY`, `TABLE_MIRROR`) need to
  translate or skip.
- A guard-less module passes the tag through: the host must not tag for one.
- Host memory: 32 KiB per 256 MiB of mapped span, plus a 32 KiB root.

## GPU cost of `VICTORY_TITLE_ADDR=1` on w232's top 10 pipelines (static SPIR-V, 2026-12-22)

`scripts/kernel-static` off/on, wave 32, the 12 stages of the ten pipelines of `report.txt`'s `tax` list. A tagged
resolve adds ~44-49 SPIR-V instructions and **3 dependent loads** (header +48, root, leaf); an untagged one adds a
compare and a branch. "copies" = added global loads / 3, the translate sites after the emitter's inlining.

| program | ms/frame (pipeline) | instrs off -> on | copies | of them in a loop |
|---|---|---|---|---|
| b2c93c42 ShadowMasks_Checkerboard_NoHair | 3.1 | 29628 -> 30293 (+2.2 %) | 15 | 14 |
| af41f5f8 + 3e15e653 LinearDepthSkin | 1.8 | +49 each (+0.4 %, +13 %) | 1 + 1 | 0 |
| e93df671 GatherRaymarchedLocalLights16 | 1.8 | 30179 -> 30918 (+2.4 %) | 16 | 15 |
| 19f092b5 ScreenProbes_ActivateRays | 1.6 | 74353 -> 79903 (+7.5 %) | 126 | 125 |
| 0c9f3d9e ShadowMasks_HairOnly | 1.4 | 38319 -> 38984 (+1.7 %) | 15 | 14 |
| 606e9bee + 000d0757 TiledLighting | 0.8 | +49 each (+6.8 %, +0.4 %) | 1 + 1 | 0 |
| 5f4a8014 FinalGather | 0.8 | 7735 -> 7784 (+0.6 %) | 1 | 0 |
| 8e2d5008 ReconstructRaymarch | 0.8 | 15337 -> 15386 (+0.3 %) | 1 | 0 |
| 4f426e1f SSSPrefilterHalf | 0.7 | 4878 -> 4928 (+1.0 %) | 1 | 0 |
| edd83d08 ScreenProbe_RayMiss | 0.7 | 41112 -> 42244 (+2.8 %) | ~41 | ~40 |

"In a loop" is static: how often a copy runs per invocation is not known.

**Against the CPU side:** today the switch saves **0 ms** (nothing publishes the table or tags an address), and the
stage 2 saving (~5 ms of `table_stamp` on the path) is an estimate. The GPU side is real added work, up to 3 extra
dependent loads at every resolve, in loops in five of the ten. Neither side is shown to win, so it **stays opt-in**.
Before stage 2 the walk has to get cheaper (cache the root and leaf address per invocation, or hoist the walk with
the resolve) or the gate below has to show it is free.

## Not proved

Any live gain; the GPU cost of the walk; publish ordering; the tile integration; the critical-path estimates.

## GPU asks

1. After a load on this branch: `t.table_stamp`, `table_shared.{miss_new,miss_content}` and
   `--ab-live 'plain,VICTORY_TABLE_SLOT_SKIP=1'` (runtime, no extra warm).
2. Before stage 2: a gate that times a resolve-heavy dispatch with a direct address against a tagged one, table
   in VRAM and in host memory. If the walk costs more than it saves on the GPU tail, stop at stage 1.
