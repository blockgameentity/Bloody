# w135 (2026-12-19): why 396 MB/frame of host reads are `not_promoted`, and hot-first promotion

Read from `target/loop/w134-shadow/0-plain` (plain, 80 s log span, 388 census frames) and `target/loop/w131-ab`
(side 0 plain vs side 2 `VICTORY_HOLE_PROBE=1;TEX_EXCLUDE_DEFER=1;TEX_TILE_STRIKES=2`). CPU-proved only.

## 1. Why the bytes are not promoted (quantified)

| candidate | evidence | verdict |
|---|---|---|
| **promotion rate, set by the `SEEK_HOLE` walk** | w134 `upload_seek_us` 59.0 s of `upload_wall_us` 62.6 s (94 %) and `upload_cpu_us` 45.8 s on `vram-promote` (73 % of a core); 23,072 tiles in ~80 s = 290 tiles/s = 18 MB/s; w131 side 2 with the probe: `upload_seek_us` 0.25 s over 11,836 batches, 63,357 tiles, and `not_promoted` read 258 -> 2.3 MB, written 162 -> 1.1 MB a frame | **the cause**: ~99 % of `not_promoted` is waiting for the promoter |
| budget | `phys.vram.budget_bytes` 6.44 GB, live 14,090 tiles = 0.88 GB, `evicted` 0, `refused.budget` 0 | not the cause on the 4090 (it will be on a 6 GB card once promotion is fast) |
| cooling / banned / excluded / mixed / no_run / pinned | `placement rt` read: cooling 20.7 + excluded 17.0 + mixed 3.1 + no_run 2.1 MB = 43 MB of 439 | ~10 %, structural, other work |
| refusals of the walk | 645 of 761 drains fruitless (85 %), 974 ranges, 237 promoted; the pace/backoff keep them at 148 ms of sleep | cost, not a cause of the bytes |
| eviction churn | `evicted` 0; `demoted` 8,982 of 23,072 (39 %) | churn comes from demotion, not budget |
| the probe's side effect | w131 side 2: `demoted` 29,838 of 63,357 (47 %), 19.3k of them in `demote_batched` (collateral of mixed views), `fault_out.demote` 2,109 -> 9,717, `guest_write_open` faults 1,148 -> 8,438, `publish_full` 8.8k -> 47.7k, `reg_held_us` 10.8 -> 27.6 s | promoting everything the title stamps promotes pages the CPU keeps writing |

Bench of the two hole tests (`bench_the_promote_hole_test`, one 8 MiB / 128-tile batch window in a memfd populated N MiB
after it): `SEEK_HOLE` walk 0.74 ms (256 MiB), 8.7 ms (1 GiB), 17.1 ms (3 GiB); `SEEK_DATA` probe 0.42 / 0.49 / 0.45 ms,
same bytes. A cheaper exact test exists already (the probe); there is nothing faster to find in the seek itself.

So the open problem is not the test but the policy: the slow walk was the only thing ordering and limiting promotion.

## 2. The change: `VICTORY_VRAM_PROMOTE_HOT=1` (off)

`phys/vram_tiles_hot.rs`. See its header. Hot-first drains (heat = placement-census sightings of a host view per 8 MiB
window, halved every 512 frames), 512 tiles a drain, cold pieces metered (512 tiles/s, none past 75 % of the tile budget),
probe implied. Diagnostics (always on): `placement.np.<read|write>.<pending|in_flight|quiet|unasked>_bytes` (report
line `not_promoted ... by queue state`) and `vram_tiles.demoted_by.<cause>`, `vram_tiles.hot.*`.
