# `cooling` PCIe traffic and the seam mode: what w249 and w250 really showed (2026-12-24)

Read from the counters and logs of w249 (`0e3bf30c`, since reverted) and w250 (the revert). No new run.

## The "261 -> 0.6 MB a frame" win was not measured

- w249 hardly drew anything: 10,784 census dispatches over 524 census frames against 157,153 over 575 in w250, VRAM reads 161 MB
  a frame against 2,414, 176 of 1,167 pipelines unmade. Fewer dispatches name fewer views. The two totals do not compare.
- Most of the 261 MB is not traffic. A raw root pointer of unknown size is counted with `taint::RAW_SPAN` = 16 MiB. In w250's own
  breakdown of cooling views (`vram_tiles.cooling.*`), 5,134 of 6,202 MB (83 %) are views of 16 MiB and more, and 24 of the 32 logged
  start inside one 64 KiB page (`0x73760bc300..3b8`): per-draw pointers into one buffer, each charged the whole 16 MiB.
- New: `placement.unsized.{read,write}.host_bytes` and the report line `placement rt  host bytes of known size: ...`. Use that
  line, not the total, to decide whether placement work pays.

## Why the seam mode stormed (`VICTORY_VRAM_TILES_SEAM_WT=1`, still off)

`mark_seam` drops the page's cooldown and ban, and while the mark stands `is_host_or_cooling` is false, so `demote_page_hold` cannot
hold the page. Two views often share a seam page (allocations packed back to back, e.g. 307,200 bytes every 0x4b000):

1. view A has only its edges uncovered: `cover_view` marks the shared page and promotes it;
2. view B also has a cooling *interior* page: it cannot be covered (`seam_no_plan`), and the page A just promoted makes B mixed, so
   the fallback demotes it, with a GPU wait and a readback;
3. the hold does not bind a marked page, so A promotes it again.

The counts agree: `gap_refused` 11,724, `seam_no_plan` 11,736, `fallback_demote` 10,507, of them 10,387 repeats of a view. `NoBan` was
not needed for it (13,358 tiles went by `mixed_hold`, 18 by `mixed`). This is read from the code and the counts, not reproduced in a test.
To try the mode again, a fallback demotion must first unmark the page and refuse to mark it again until the hold ends.

**2026-12-27: written, not loaded.** `VICTORY_VRAM_TILES_SEAM_HOLD=1` (off; needs `VICTORY_VRAM_TILES_SEAM_WT=1`) does that; the storm and its end
are reproduced on the registry (`two_views_over_a_seam_page_stop_promoting_it_after_one_fallback`). Read `vram_tiles.seam_held_off` (refusals),
`keep_whole.fallback_demote` (must not rise against a plain load) and `demoted_by.mixed_hold`. `SEAM_WT` itself still has no clean live run, and a seam
page the CPU writes costs a fault per submission that writes it.

## Where `cooling` stood in w435-base (read 2026-12-27)

- Pages under the sampled cooling views: quarantine 2,885 MB, CPU 103 MB, banned 24 MB (`vram_tiles.cooling.page.*`, sums over census samples).
- `lease.held_page_s`: hard 305k, plan 45k, cpu 40k: most held page-seconds are in connected groups of views that hold a page which can never be a tile.
  Views share their edge pages and a view has one address range, so one such page keeps its whole chain on the host. Shorter holds cannot end that
  (the simulation above); only a page that stays a tile under CPU writes (the seam mode, edge pages only: `cooling.edge_only_bytes` 652 of 2,244 MB),
  a partial host bind (refused by this driver, G15) or a copy per view would.

## The "unsubmitted" readback skip is not safe as written

It skipped a demotion's readback when `devmem::issued() == tile.born`. `note_issued` runs *after* the ring's submit returned
(`record.rs`), so between the two the GPU can already be writing the tile while the test still says nothing was submitted: those
writes would be lost. A sound form needs a mark set before the submit. It is also rarely true outside the storm: the tile has to be
demoted before the next submission after it was made (~2.5 ms at 41 submissions a frame, 94.8 ms frames).

## Would shorter holds recover it? Simulated: little, so holds are unchanged

`vram_tiles_lease_sim_seam.rs`, 3600 frames. `now` = the live rule (`LeaseJoin(180)`); `cause` = no quarantine
(`VICTORY_MIXED_QUARANTINE=0`), the upper bound of every "release the hold early" rule. A model of page placement; it does not
model page bytes. No hold rule was changed, so which copy a read sees is unchanged too.

| world | host share of page reads, now -> cause | fallbacks | most trips home of one page |
|---|---|---|---|
| CPU writes a shared seam page every frame | 23.40 -> 23.38 % | 36 -> 347 | 3 -> 14 |
| every 2 frames | 23.39 -> 23.37 % | 36 -> 358 | 3 -> 14 |
| every 100 frames | 22.24 -> 22.16 % | 42 -> 408 | 4 -> 16 |
| every 900 frames | 1.99 -> 1.03 % | 96 -> 96 | 4 -> 4 |
| once | 0.61 -> 0.41 % | 24 -> 24 | 1 -> 1 |
| world views only | 0.66 -> 0.41 % | 64 -> 76 | 3 -> 3 |
| streamed over world views | 18.99 -> 15.75 % | 789 -> 2162 | 11 -> 14 |
| relapsing views | 63.88 -> 60.68 % | 513 -> 3423 | 4 -> 14 |
| views used in turns | 20.94 -> 15.16 % | 407 -> 952 | 6 -> 14 |

## Does the 16 MiB raw-pointer length reach `keep_whole`? No

`keep_whole`'s callers pass view, vertex/index, argument, copy and stamped-record lengths. A raw root pointer is resolved by
address alone (`root_device_address`). So it quarantines nothing, and there is nothing to narrow there. It does reach:

- the placement census (`classify`): the inflated `placement.*` and `cooling.*` bytes, and a hot-first sighting of 16 MiB
  (a priority, not a hold);
- a root **UAV** bind (`list/state.rs`, up to 16 MiB to the readable end) -> `written::note_range`. With the load's
  `VICTORY_VRAM_TILES_GPU_WRITTEN=1` this only marks pages (w252: `gpu_written_demotes` 0, `demoted_by.written` 7,
  `host_view.refused.written` 174). With the switch off, the built-in default, it would keep those pages on the host: not changed here.

## Counters for the next load, and what they would mean

All read-only; no decision uses them. `VICTORY_COOLING_PROBE=0` turns the write probe off (on the `vram-tiles-tick` thread, at most
128 pages = 8 MiB read from the memfd a second; no title mapping is touched).

| counter | reading |
|---|---|
| `cooling.probe.written / pages` near 0 | held pages are not rewritten: the holds are too long, a release rule is worth designing |
| near 1 | held pages are rewritten while held: promoting them would thrash, leave the holds |
| `cooling.probe.cpu_written / cpu_pages` | the same for pages a CPU fault struck; `written` includes GPU writes of the host copy, so it is an upper bound |
| `cooling.probe.seconds / pages` | how long a sample was watched; a few seconds says little about rare writes |
| `lease.held_page_s.{hard,cpu,plan}` | page-seconds held for a page that can never be a tile / a live CPU cooldown / only our planned hold. Only a large `plan` share is recoverable by shorter holds |
| `demoted_by.fault / demoted_by.fault.pages` near 1 | the CPU rarely returns to a page made a tile again; well above 1 it does |
| `cooling.edge_only_bytes`, `few_hard_bytes` (of `cooling.view_bytes`) | views held back only by shared edge pages, or by at most two hard pages: the ceiling of a sub-page seam scheme |
| `frame_tokens` | the unit of all hold lengths (title frame waits) |
