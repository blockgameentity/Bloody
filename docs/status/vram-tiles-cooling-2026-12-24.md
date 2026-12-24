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

## The "unsubmitted" readback skip is not safe as written

It skipped a demotion's readback when `devmem::issued() == tile.born`. `note_issued` runs *after* the ring's submit returned
(`record.rs`), so between the two the GPU can already be writing the tile while the test still says nothing was submitted: those
writes would be lost. A sound form needs a mark set before the submit. It is also rarely true outside the storm: the tile has to be
demoted before the next submission after it was made (~2.5 ms at 41 submissions a frame, 94.8 ms frames).
