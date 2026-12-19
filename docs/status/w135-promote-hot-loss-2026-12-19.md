# w135 (2026-12-19): why `VICTORY_VRAM_PROMOTE_HOT=1` lost fps, and the fix

Read from `target/loop/w135-ab` side 2 (`VICTORY_VRAM_PROMOTE_HOT=1`) against sides 0 and 7 (plain, same build): `report.txt`
(`perf cpu/frame/queue`, `placement rt`), `counters-1-*.json`. CPU-proved only; the fix has not met the GPU.
The two plain sides differ from each other by 8-12 % (fps 7.75 / 8.50, GPU 91.0 / 92.5 ms, top-40 pipelines 51.3 vs
48.9 / 54.7 ms), so only effects well beyond that count.

## 1. What made side 2 slower (steady 7.02 fps vs 7.75 / 8.56; frame 142.5 ms vs 126.1 / 116.8)

| candidate | side 2 | plain 0 / 7 | verdict |
|---|---|---|---|
| **CPU writes faulting on promoted pages (the title's thread waits in the fault service)** | tiles made 61.7k, demoted 34.7k (56 %); `guest_write_open` faults 5,311; `devmem.svc.answer_us_sum` 29.1 s, 9,095 answers (3.2 ms each) | made 24.7k / 28.2k, demoted 9.7k / 11.1k; 1,392 / 2,083 faults; 17.0 s / 14.8 s | **the cause of the lost frame time.** +12.1 / +14.3 s of fault service in an 83 s run = 0.15 s per second = 21 ms per 142 ms frame. The same run's GPU idle "title" share (nothing handed over) is 20.4 ms/frame against 7.5 / 4.6: +13..16 ms, and the title's `submit` is 50.4 ms/frame against 41.6 / 39.9. `demoted_by.fault` 6,169 vs 2,499 / 3,252: a page the title writes as it goes is promoted, faults, cools 30, 60, 120 frames and is promoted again (three strikes, a fourth fault bans it) |
| **texture / host-import demotions (texture churn)** | `demoted_by.mixed` 9,104 (`MixedCooldown`: `resource.rs` `demote_overlapping` of a texture source or a host import over tiles); `frame texture` 45.4 ms, `gpu_detile` 29.7, `bind_placed` 55.7, `placed_view` 46.1; `publish_full` 41.2k; `reg_held_us` 18.7 s, `reg_wait_us` 9.4 s, `make_lock_wait_us` 1.05 s | 338 / 1,589; 18.1, 13.2, 26.4, 19.2 ms; 10.1k / 14.5k; 7.3 / 10.4 s, 2.5 / 4.7 s, 0.11 / 0.17 s | real, second: the tile-making threads, not the title's thread, but every demotion publishes the whole span map under `REG`, which the fault service and the promoter share, so it lengthens (1). The same number of textures was made (`image.made` 79.0k vs 77.5k / 77.3k): each one cost 2.5x. `ours_read_trapped` faults 806 vs 355 / 426 |
| **collateral of mixed views** | `demoted_by.mixed_hold` 18,027 | 6,750 / 6,097 | multiplier, not a seed: one cooling page makes its whole view mixed (`keep_whole`), so 15.3k seeds (6.2k fault + 9.1k texture) turned into 18k further demotions and 3.2 GB read back (`readback_bytes` vs 1.8 / 0.9 GB) |
| tile stamps cost more than host stamps | stamps answered by tiles 1.68M vs 0.68M / 0.82M; `frame stamp` **35.1** ms/frame, `table_stamp` 87.5 | 93.6, 78.9 / 75.3 | **refuted.** The stamping work as a whole fell by 58 ms/frame; `table_stamp` is +9..12 ms (+11..16 %), less than the plain pair's own spread and `guest-20`'s CPU stays 19 ms. The "stamps on tiles doubled" count is the cause's effect, not a cost |
| promotion work on a thread the title waits for | `vram-promote` 20.5 ms/frame (14 % of a core) + `vram-finish` 14.7; `upload_cpu_us` 1.5 s | `vram-promote` 102.5 / 95.5 ms/frame (81 %); 57.6 / 50.4 s | **refuted.** Cheaper than plain by 60-70 ms/frame of CPU (`SEEK_DATA` probe instead of the `SEEK_HOLE` walk). Only the 138 ms `pipe.full_wait_us` and `keep_whole`'s synchronous gap promotion (`gap_promoted` 710 vs 265 / 373, on the stamping thread) touch a title-side thread: small |
| budget / eviction | `evicted` 0, live tiles 27.0k = 1.7 GiB of the 6.44 GB budget | 14.9k / 17.0k | not a cause on the 4090 |

Also read: `upload_bytes` 4.2 GB vs 1.6 / 1.9 GB, `readback_tiles` 48.6k vs 27.9k / 14.3k, `snapshot_stale` 24.3k vs 13.0k / 4.9k.

## 2. Why only 16 % of the host bytes went away (977 -> 823 MB read, 411 -> 260 MB written)

`placement rt`, host read per frame by reason (MB):

| | plain 0 | plain 7 | side 2 |
|---|---|---|---|
| `not_promoted` | 813.3 | 776.4 | **91.2** |
| `cooling` | 142.1 | 107.1 | **682.7** |
| banned | 0 | 0 | 21.4 |
| excluded / mixed / no_run | 12.5 / 2.1 / 6.8 | 22.0 / 7.9 / 6.3 | 15.8 / 6.5 / 5.1 |

Hot-first did what it was built for: `not_promoted` fell 722 MB. But **541 MB of that (75 %) came back as `cooling`**: the
tiles were demoted again by the three causes of section 1 and sit on the host for their cooldown. Written bytes tell the
same: `not_promoted` 359.7 -> 14.8 MB, `cooling` 44.0 -> 227.2 MB. What is still `not_promoted` in side 2, by queue state:
read `quiet` 89.2 MB, `pending` 2.0, `in_flight` 0.1; write `quiet` 9.8, `pending` 4.9, `unasked` 0.1. Plain's was
`pending` 704 + `in_flight` 103 MB (the promoter's backlog). `quiet` = walked lately and not a tile (a fruitless walk, or a page promoted and
demoted since): the leftover 90 MB is what the promoter itself refused; it was not examined further.
So the remaining 823 MB is **83 % `cooling`**, not unpromoted data.

The GPU did not take the cut either: GPU ms/frame 90.0 vs 91.0 / 92.5, and the 38 top pipelines in common went
**51.3 -> 54.3 ms** (+5.8 %; the plain pair itself +11.8 %), while VRAM-written bytes rose 5.4 -> 6.0 GB/frame. Even
side 4 (host 711 / 207 MB) read 92.1 ms. So -150 MB/frame read and -150 MB/frame written moved no measurable GPU time;
the PCIe lever is unproven until a run shows it (see the A/B at the end).

## 3. The fix (all runtime switches, no warm; every one only acts with `VICTORY_VRAM_PROMOTE_HOT=1`, which stays off)

| switch | default | what it does |
|---|---|---|
| `VICTORY_VRAM_PROMOTE_QUARANTINE_FRAMES` / `_KIB` | 1200 / 1024 (`0` = off) | a tile demoted by a CPU fault, a texture maker or a host import puts its 1 MiB windows in quarantine: every non-tile page of the window gets a registry cooldown (`TileRegistry::hold_pages`: no strike, never shorter than an existing cooldown) for 1200 frames, the demoted page included. All promotion paths already honour a cooldown, so siblings are not promoted to fault one by one and `keep_whole` sees the same cause. Applied by the promoter, the fault only queues the window |
| `VICTORY_VRAM_PROMOTE_FAST_BAN_FRAMES` | 8 (`0` = off) | a tile the CPU faults on within 8 frames of its making is a page the title writes as it goes: banned at the first fault, not the fourth |
| `VICTORY_VRAM_PROMOTE_COLD` | 0 (`1` = the w135 metered cold promotion) | hot only: pieces no census frame saw read from host memory leave the queue instead of being metered into tiles. 77 % of what w135 took was cold (`taken_cold_tiles` 142.8k vs `taken_hot_tiles` 41.7k) and the census gives it no PCIe byte to save; a stamp asks again, a sighting heats it first |
| `VICTORY_VRAM_PROMOTE_PIECE_MIB` | 64 (`8` = the old window cut) | a pending range is cut from its start into pieces of at most this size (was: at every 8 MiB boundary), so a view that fits is not promoted half by one drain; a half-tiled view is `mixed` and `keep_whole` completes it on the stamping thread or demotes it |

Counters: `vram_tiles.hot.dropped_cold_tiles`, `vram_tiles.hot.quarantine.{on,noted,overflow,windows,held_pages,fast_banned}`;
the existing `vram_tiles.demoted_by.*`, `guest_write_open`, `devmem.svc.*` read the effect. Reproduce the w135 side 2
exactly with `VICTORY_VRAM_PROMOTE_HOT=1;VICTORY_VRAM_PROMOTE_COLD=1;VICTORY_VRAM_PROMOTE_PIECE_MIB=8;VICTORY_VRAM_PROMOTE_QUARANTINE_FRAMES=0;VICTORY_VRAM_PROMOTE_FAST_BAN_FRAMES=0`.

## 4. CPU proof

`cargo nextest run -p victory-gpu -p victory-devmem`: 1516 of 1517 pass; the failure is
`heap_sweep::tests::only_views_that_are_not_unordered_access_are_deferrable` (SIGSEGV, known on a clean HEAD).

* `the_faults_of_a_ring_the_title_writes_every_frame_fall_with_quarantine_and_fast_ban`: a 256-page ring written every
  frame, 4 pages promoted a frame, the real registry cooldown (30 frames, 3 strikes): **old policy 1,024 faults** (four a
  page, all inside ~210 frames, all 256 banned); quarantine alone 128 faults in the first 1,500 frames (0.09 a frame against 4.9: 57x fewer a second;
  it reaches the same four faults a page ~20x later); fast ban alone 256; **both 256 faults and the ring is never promoted
  again** (4x fewer faults in total, at one 3.2 ms title stall per page).
* `hold_pages` tests (`vram_tiles_light.rs`): live tiles, seam and banned pages are skipped, a cooldown is never shortened,
  the strike count survives (next fault is strike 2 = 60 frames), strike-free holds are swept when they expire.
* Planner tests: `drop_cold` keeps the hot piece that did not fit and drops the cold ones; `cut_at` never cuts a view that
  fits a piece; piece heat = hottest window; `Queue::take_cut` drains 400 windows exactly once with hot pieces first.
* `bench_the_cost_of_applying_a_full_quarantine_queue`: 4,096 windows (the queue cap) = 65,536 granule lookups 0.45 ms plus
  11 ms of `hold_pages` against 60k live tiles, once per drain, on the promoter thread.

## 5. For the GPU runner

Needs no warm (runtime switches). Use `--ab-live` with `--window --dump-at 60,66,75`, `VICTORY_GPU_TIMESTAMPS`, the same
`--for 80 --max-rss 20480` as w135; compare `placement rt` (host read by reason: `cooling` is the number to watch,
w135 side 2 = 683 MB), `demoted_by.*`, `guest_write_open`, `devmem.svc.answer_us_sum`, `perf queue` title idle, `frame texture`:

```
--ab-live 'plain,VICTORY_VRAM_PROMOTE_HOT=1,VICTORY_VRAM_PROMOTE_HOT=1;VICTORY_VRAM_PROMOTE_QUARANTINE_FRAMES=0;VICTORY_VRAM_PROMOTE_FAST_BAN_FRAMES=0,VICTORY_VRAM_PROMOTE_HOT=1;VICTORY_VRAM_PROMOTE_COLD=1;VICTORY_VRAM_PROMOTE_PIECE_MIB=8,plain'
```

Sides: plain; the new default of hot-first (all four fixes); hot-first with only the cold drop and 64 MiB pieces (ablation
of the CPU-side fixes); hot-first with only quarantine and fast ban (ablation of the planner fixes); plain again for the
spread. Expected: `cooling` 683 -> under 250 MB, `guest_write_open` 5.3k -> under 2.5k, title idle back to plain's 5-8 ms/frame.
Expected GPU gain: **not predicted**: w135 measured none for a 26 % cut of host bytes.
