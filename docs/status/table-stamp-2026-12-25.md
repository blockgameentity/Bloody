# `table_stamp` structural cut: Stage 2b (`VICTORY_TITLE_ADDR_FAST=1`, 2026-12-25, CPU only)

Data: `target/loop/w254-wave30-quiet` (`counters-1-1.json`, `report.txt`, `profile-guest-{23,24,25}.folded`).
In w254: `perf crit` 57.0 ms/frame (`table_stamp` 6.6 ms/frame critical path; 30.64 ms/frame summed over
6,664 calls/frame; `guest-23..27` spent 46.39 s across 10.07M calls, `stamp` 6.35 s, `stamp_cbv` 1.27 s).
Goal: cut `table_stamp` structurally with zero new cache layers and zero translator edits.

## Options evaluated with w254 numbers

| Option | w254 evidence | Verdict |
|---|---|---|
| (a) Stamp once at creation in heap, copies carry stamped words | `stamp_memo.unwritten` is already 43.88M / 44.61M (98.4%), yet `table_stamp` is still 30.64 ms/frame because mutable state (imports, tiles, evictions) forces re-verification and 34.89M `cbv_fast.*` buffer views bypass pre-stamped heap copies. | Partial enabler only: zero `+16..+24` at creation (`write_record_slot`) so reused slots never keep a stale tag. |
| **(b) Shader translates title -> device (`VICTORY_TITLE_ADDR=1`)** | Stages 1 & 2 already landed (keyed, off). Buffer views dominate: `cbv_fast.run_hit` 12.63M + `placed_run_hit` 22.26M = **34.89M** run hits, plus `placed_memo_hit` 13.22M + `cbv_fast.memo_hit` 1.08M (~71% of slots). `scan_batch_record_inner` + `_mm_movemask_epi8` = 369 self samples; `note_dev`/`note_unindexed_dev` = 600 inclusive samples. | **Best structural option: built Stage 2b (`VICTORY_TITLE_ADDR_FAST=1`).** |
| (c) Parallel / lazy at flush for `UsedResource` slots only | `VICTORY_STAMP_DEFER=1` regressed live in w195–w197 (7.84–7.99 fps vs 10.9 plain). `owed_tables` already skips dead compute tables (2.33M deferred, 0 paid, 2.33M forgotten). Unread per-slot count is not recorded in w254 `counters-1-1.json` (no per-slot `UsedResource` telemetry). | No; cannot remove the 34.89M CBV/placed buffer hits shaders read. |
| (d) Batch per list rather than per table | Could amortize `build_scan_ctx` (10.25M calls) and deduplicate overwritten tables within a list. | Secondary win; does not remove per-slot validation. |

## What changed

Switch: **`VICTORY_TITLE_ADDR_FAST=1`** (off by default; requires `VICTORY_TITLE_ADDR=1`; `=0` restores exact Stage 2).
**Zero translator edits.** No new cache layer (extends existing `stamp_cbv::Run`).

- `crates/victory-gpu/src/list/stamp_cbv.rs`: extends `Run` with `pub_lo`, `pub_hi`, `win_gen`; publishes
  window-free `title_pages` granules on miss or granule advance; passes `addr_word` separately to `finish()`;
  adds `fast_skip_tagged()` for sealed, already-tagged root-table slots inside a current published `Run`
  (keeps `vram_tiles::written::note_range` for placed UAVs, `table_shared::note_texture` for placed SRVs when
  recording, and `stamp_memo::note_unindexed_range(title, 1, 0)`).
- `crates/victory-gpu/src/list/table_cache.rs`: calls `fast_skip_tagged()` in both Blood `slow_slice` and
  the Rust fallback loop, with post-loop `scan_fast_valid()` re-stamp on race.
- `crates/victory-gpu/src/list/stamp.rs` & `stamp_memo.rs`: under `fast_enabled()`, tag unclamped, non-DXR
  buffer views including `kind 1/2` (so `+12` on any tagged slot is always the full view size).
- `crates/victory-gpu/src/list/stamp_memo_blood.rs`: sets `CFG_TITLE_FAST` when `fast_enabled()`.
- `crates/victory-gpu/src/list/table_shared.rs`: `#[cfg(test)] set_recording_for_test()`.
- `crates/victory-gpu/src/list/title_addr_fast_tests.rs` (+ `list.rs` decl): randomised old-vs-new test,
  slot-reuse test, and release bench.

Outside `crates/victory-gpu/src/list/`:
- `crates/victory-gpu/src/resource/title_stamp.rs`: `fast_enabled()`, `WINDOWS_GEN`, `word_published()`,
  and `title_addr.{tagged,fast_skip,run_tagged}` counters.
- `crates/victory-gpu/src/descriptor.rs` (+6/-1 lines): zero `+16..+24` before sealing under `fast_enabled()`.
- `crates/victory-blood/src/stamp_memo.rs` (+1 line) & `scan.rs` (+4/-1 lines): `CFG_TITLE_FAST` skips
  SwissMap hashing/probing on already-tagged slots (`word5` sign bit).

## Verification (CPU only, `VK_ICD_FILENAMES=/nonexistent`)

- Equality tests (13/13 pass, release `0.585s`): `title_addr_fast_matches_stage2_and_untagged_bytes`
  compares `+12` size, `title_pages.translate(+16)`, `+24` word6, and `+28` seal across CBVs, placed
  buffer SRVs/UAVs, `View::Shader` buffers/textures, copied tables, slot reuse, import moves/retires/remaps,
  and `title_stamp::window` toggles (Blood+memo, Rust+memo, Rust no-memo). Plus
  `reused_slot_clears_stale_title_tag_under_fast_mode`, `stamp_cbv`, `title_stamp`, `table_stamp_rand`.
- Release bench `bench_title_addr_fast` (80 × 256 × 12-slot tables, 25% ring CBV / 50% placed SRV / 25% tex):

| Mode | `recording=false` (copied / fresh CBV) | `recording=true` (copied / fresh CBV) |
|---|---|---|
| `untagged (off)` | 42.5 / 52.6 ns/slot | 40.6 / 44.6 ns/slot |
| `stage2 (TA=1, FAST=0)` | 39.6 / 43.9 ns/slot | 40.4 / 44.7 ns/slot |
| `stage2b (TA=1, FAST=1)` | **16.3 / 24.9 ns/slot** (2.61× / 2.11×) | **21.3 / 29.3 ns/slot** (1.91× / 1.52×) |

(`CFG_TITLE_FAST` cut `recording=false` from 17.5 -> 16.3 ns/slot; `recording=true` was flat at 21.0 -> 21.3
ns/slot because `placed::lookup` + `note_texture` + `placed_owner` dominate the remaining ~5 ns/slot.)

## Expected ms/frame & what is not proved

- In w254, `table_stamp` is **30.64 ms/frame summed** (**6.6 ms/frame critical path**). Applying the
  `recording=true` bench cut (**-34% to -48%**) to the ~71% buffer-view share gives an estimated **-24% to
  -34% of `table_stamp` (~7–10 ms/frame summed, ~1.6–2.2 ms/frame on the critical path)** — less than the
  older ~5–6 ms estimate because `table_shared::recording()` still calls `note_texture`/`placed_owner` for
  placed SRVs, and Stage 3 (textures) is still needed to approach 1 ms.
- **Not proved:** live GPU time of `VICTORY_TITLE_ADDR=1`'s dependent load (static SPIR-V shows +0.3% to
  +4.6% instructions, in loops in 5 of the top 10 pipelines); live `title_addr.fast_skip` rate; live 4 KiB
  import alignment and `vram_tiles` promotion interaction.
- **One game load to judge it:** paired A/B (`plain` vs `VICTORY_TITLE_ADDR=1 VICTORY_TITLE_ADDR_FAST=1`,
  both warm, `scripts/gpu`). Read GPU ms/frame (especially `b2c93c42`, `19f092b5`, `e93df671`, `0c9f3d9e`,
  `edd83d08`), `table_stamp` critical-path ms/frame, `title_addr.{tagged,fast_skip,run_tagged}`,
  `ptr_guard.refused`, and picture parity. Keep off unless CPU savings exceed the GPU delta.

## First live run (w294, 2026-12-25): right picture, no fault, nothing gained, because nearly nothing is tagged

`VICTORY_TITLE_ADDR=1 VICTORY_TITLE_ADDR_FAST=1`, own warm (4,470 pipelines). Picture at 100 s right, no Xid, `ptr_guard.refused` 0.
Same scene: +2.5 % ms/frame against w290 (quartiles -1.6 .. +12.3), -2.4 % against w293. `table_stamp` on the path 6.6 ms (6.4 without).

- **`fast_skip` 33,509 and `tagged` 112,255 of ~55 M memo hits.** `word_published` tags a view only when a plain host import answers its address;
  30,503 live VRAM tiles (1.9 GB) answer for most of what the title reads.
- **The shader half looks free:** GPU 32.4 ms/frame against 31.9 (w290) and 34.0 (w293). That is with few tagged words; the lookup is in every program.
- **To make it pay** the table has to name tiles too, and then an entry changes while lists in flight still read through it, under the
  tile ring's own rules for promotion and demotion. At most ~2 ms of the critical path. Not started.
- `scripts/load` sets `VICTORY_PLACEMENT_KERNELS`, which turns tagging off (`HOST_READERS`): pass `VICTORY_PLACEMENT_KERNELS=` (empty now
  counts as unset). `scripts/warmd` now counts the set keyed switches, before it called such a warm "up to date".
- The officer's nameplate is drawn in this run's picture (black in w246, w251, w254): `e5c2e25b`.

## Census: why a stamp is not tagged (`VICTORY_TITLE_ADDR_CENSUS=1`, 2026-12-26, off, runtime, no warm, never loaded)

Add it to any planned load; it needs neither `VICTORY_TITLE_ADDR` nor a tag. About 1 stamp in 64 of each thread is asked why
`word_published` would refuse it: `title_addr.why.<reason>.<constants|buffers>` (`resource/title_census.rs`; raw samples).

- **Reach of a second window, a length in the entry and tile entries:** `ok + low + high + partial_first + partial_last + tile`.
  **Not reachable:** `no_import`, `other_device`, `shadow`, `misaligned`. `past_import` (the view itself runs out of its import) is open.
- A view with several reasons counts under the hardest one, so a low address that is also misaligned is `misaligned`, not `low`.
- **Samples cover run hits and stamps from the tables, not memo or batch-scan hits.** Weigh the shares with `cbv_fast.*memo_hit` and
  `stamp_memo.{hit,kind0_hit}`: a tile's recurring views are answered by the memo, so `tile` reads too low.
