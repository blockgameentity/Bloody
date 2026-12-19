# w137: why GatherCopy's skewed 6 MiB UAV never reached VRAM (2026-12-19, CPU-proved only)

Read from `target/loop/w136-ab/0-plain` (plain, GPU-bound) and `w134-shadow/1-vram_shadow-1`. No GPU run.

## What the logs say

- `0x73760bdf00+6291456` (page offset `0xdf00`, 97 granules, ping-pong partner of the aligned `0x7379940000`):
  `host.cooling` / `host.not_promoted (unpromoted_other)` at every census, first page `0x73760b0000`. The aligned twin
  turned `tile` at 20:28:35 (w136); the skewed one never. `fa264909` has the same shape: three 5.99 MB UAVs at page
  offsets `0xd210 / 0x6a10 / 0x3a10`, plus a 3072 B one.
- Tiles never held it: `keep_whole` sees the unpromoted/cooling first page, demotes the other 96 tiles
  (`demoted_by.mixed` 2578, `mixed_hold` 4361 in w136) and `placement.np` says the not-promoted bytes are `pending` in the
  promoter queue (the `SEEK_HOLE` walk, w135). `vram_tiles.seam_*` are 0: `SEAM_WT` is off and has had no live run since its fix.
- w134 side 1 (`VICTORY_VRAM_SHADOW=1`): no `served from VRAM` and no `no shadow for this range` line for that address.
  The refusals were logged by one global cap of 24 (127 refused), spent in the first 2 s.
  71 of the 127 were `refused_cpu_written`, with `CpuWritten { granules: 17, hostile: 17 }`, `24/24`, `10/10`, `384/384`:
  a range whose every page is "CPU-hot" is not CPU-written, it is a view the tiles had just demoted.

## Two causes found in the code (neither provable from the old logs; the new `shadow-verdict|` lines name which one bites)

1. **The CPU screen counted collateral cooling as CPU writes.** `vram_shadow/screen.rs` counts `host-banned or cooling`
   pages. `keep_whole` demotes every tile of a mixed view with `MixedHold`/`MixedCooldown`, which cools them. The first
   page's cooling (the seam page the title's CPU really writes) therefore turns the other 96 pages hostile within frames,
   and a shadow candidate that ripens (1.5 s) meets `hostile` ~ `granules` > `2 + granules/16`: `CpuWritten`.
   Fix: the books remember which pages the CPU struck (`TileRegistry::mark_cpu_struck` from the `FaultCooldown` demotion,
   `is_cpu_hostile` = host-banned, or cooling *and* struck). The census counts only those; collateral is reported apart.
2. **A candidate needed two distinct recording threads, not two frames.** `SEEN` was a per-thread set and `_MIN_HITS` 2
   counted threads. A kernel recorded by one job thread each frame was seen once, forever. Now hits are distinct frames.

## Switches (all runtime, no warm; shadows themselves stay behind `VICTORY_VRAM_SHADOW=1`)

| switch | default | |
|---|---|---|
| `VICTORY_VRAM_SHADOW_SCREEN_STRUCK` | on (`=0` = old census) | only struck/banned pages count as CPU-written |
| `VICTORY_VRAM_SHADOW_HITS` | frame (`=thread` = old) | `_MIN_HITS` counts frames |
| `VICTORY_VRAM_SHADOW_UNRIPE_MS` | 8000 | a candidate with too few hits after this long is said once |

Why default on: both only change which ranges a shadow is *tried* on, and a shadow is off unless `VICTORY_VRAM_SHADOW=1`.
The coherence of an accepted range is unchanged (poisoned edges + trapped whole 4 KiB pages).

## Diagnostics (always on when shadows are on)

`shadow-verdict|0x<start>+<len>|page_off=..|<created|cpu_written|excluded|overlap|banned|budget|aborted|slow|device|plan|not_physical|unripe>|..`
once per range and outcome for ranges >= 256 KiB (512 lines), counters `vram_shadow.attempts.<outcome>`, `vram_shadow.unripe`.
`CpuWritten` now prints `collateral` beside `hostile`.

## Proof on the CPU

`vram_shadow::tests_gather`: plan of the exact shape (`0x73760bdf00`, 6 MiB: edges 256 B + 3840 B, 1535 trapped 4 KiB
pages, every byte before the start outside the plan, the view itself `Inside`); the byte model with the same geometry:
CPU writes to every page before the view and to the edge page's head cause 0 faults, GPU ping-pong reads its own
writes, an edge store is caught at the tick and keeps both the CPU's and the GPU's bytes; hit counting by frame;
screen verdicts. `victory-devmem ... only_a_struck_page_is_cpu_hostile_collateral_cooling_is_not`.

## Commands for the GPU runner

Shadow and PLACEMENT_KERNELS in every side; one warm serves all (runtime switches only):

```sh
HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19 ./target/release/victory-soak --ab-live \
  'VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce,\
VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce;VICTORY_VRAM_SHADOW=1,\
VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce;VICTORY_VRAM_SHADOW=1;VICTORY_VRAM_SHADOW_SMALL=1;VICTORY_VRAM_SHADOW_SMALL_KERNELS=fa264909,eed314ce,\
VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce;VICTORY_VRAM_SHADOW=1;VICTORY_VRAM_SHADOW_SCREEN_STRUCK=0;VICTORY_VRAM_SHADOW_HITS=thread' \
  <w136 flags> --out target/loop/w137-ab
```
Read: `rg 'shadow-verdict\|' run-*.log`, `rg 'placement-kernel\|(eed314ce|fa264909)' run-*.log` (the `0x73760bdf00` line must read
`tile`), `vram_shadow.attempts.*`, GatherCopy / fa264909 ms/frame. Side 3 (old screen and hits) should reproduce w134.
Expected: GatherCopy 7-10.7 ms -> ~1-2 ms/frame; fa264909's three 6 MB UAVs (+SMALL for the 3 KiB one) of ~4 ms.
Risk: a live shadow is sent home by a CPU touch with a full readback (`vram_shadow.demoted.*`); w134 saw 24 title faults
over 74 shadows, none on GatherCopy ranges.
