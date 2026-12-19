# VRAM tiles: fault service, seam write-through stall, readback churn (2026-12-19, CPU-proved only)

Branch `agent/tiles-fault-seam`. No GPU run was made; everything below the "Measured" lines is read from
`target/loop/w103-ab/2-vram_tiles_seam_wt-1`, `w109-prof` and `w107-ab`, everything else is a claim to A/B.

## Cause of the SEAM_WT stall (w103 side 2: frames stop at 3685 from ~70 s, watchdog `+0x23cf683` 30 s later)

A CPU write to a seam page whose tile is trapped (`PROT_NONE`) runs `sync::on_fault` -> `snapshot_tile_to_read`
(wait for the GPU writers, read the tile back, flip to `PROT_READ`) -> `seam::enter_dirty`. The flip is refused as
"stale" when *any* submission was issued since the wait began (the rearm of that submission ran before the page was
exposed). The title issues the next submission when the GPU finishes the one in flight, and a snapshot of a tile
the in-flight submission may write has to wait for exactly that submission: **the wait ends as the next submission
is issued, so the snapshot is stale nearly every time**. Measured: `snapshot_stale` / `snapshot_reads` = 51,752 /
7,575 (w103 side 2), 82,671 / 19,607 (w109 plain). A guest *read* leaves this loop after one retry (its second fault
demotes the tile: `guest_snapshots`), the seam *write* path had no limit: the faulting title thread re-faulted,
re-waited and re-read for as long as other queues kept submitting. With the writer being the thread that records
the frame, the frame counter stopped (3685), submissions of the other queues went on a few seconds (24
`value wait met later`, last at 09:25:09), then nothing. `devmem-svc` was one thread, so every other thread that
faulted meanwhile (heap publishes, job threads) parked behind it too.

Not proven by a stack (the run left none: the watchdog crash gives no thread dump); the livelock is what the code
does under the measured stale rate. The new `devmem-svc: a fault answer is still running` log line (phase, address,
rip, thread) names the next stall if there is another one.

## Changes (all runtime switches, no warm; `=old` restores the previous behaviour)

| switch | default | effect |
|---|---|---|
| `VICTORY_DEVMEM_SVC_THREADS` | 4 | fault service threads (`devmem-svc`, `-1`..); a slow answer no longer holds every other parked thread; `1` = old |
| `VICTORY_VRAM_TILES_STALE_RETRIES` | 2 | a tile whose snapshot went stale this many times in a row is exposed anyway (the next rearm re-traps it); `inf` = old unbounded loop |
| `VICTORY_VRAM_TILES_FAULT_WAIT_MS` | 4000 | a service thread waits for the GPU at most this long, then reads the tile back anyway (`tiles_wait.fault_wait_timeouts`) |
| `VICTORY_VRAM_TILES_FAULT_GATE_MS` | 3000 | a service thread waits for a tile's gate at most this long, then answers "retry" (`vram_tiles.fault.gate_timeouts`) |
| `VICTORY_VRAM_TILES_READAHEAD` | 16 | a thread faulting on adjacent trapped tiles (two in a row within 100 ms) gets the next 4, 8, then 16 tiles snapshotted in the same batch; `0` = off |
| `VICTORY_VRAM_TILES_READAHEAD_WRITE` | off | the same for a scan of CPU *writes*: the live tiles ahead are demoted in one batch |
| `VICTORY_VRAM_TILES_FAULT_COOLDOWN` / `_FAULT_STRIKES` | 30 / 3 | cooldown (frames, doubling per strike) and strikes before a tile the CPU keeps faulting on is host-pinned for good |
| `VICTORY_DEVMEM_SVC_SLOW_MS` | 1000 | an answer running longer is logged (watcher thread `devmem-svc-watch`) |

Soundness note: the stale bound exposes a snapshot that a submission issued during the wait may have outdated. The
tile is re-trapped by the next rearm (next submission); the window is the same one a normal exposed tile has after
the first rearm that raced it. `VICTORY_VRAM_TILES_STALE_RETRIES=inf` is the strict version (and the stall).

## Counters added (`counters-*.json`)

`devmem.svc.{threads,answers,slow_answers,answer_us_sum,answer_us_max,busy_max,self_faults}`;
`vram_tiles.fault_out.{snapshot,stale_retry,seam_dirty,demote,passed,gate_busy}`;
`vram_tiles.fault.{stale_forced,gate_timeouts,readahead_calls,readahead_tiles,write_ahead_tiles}`;
`vram_tiles.fault_kind.<guest|ours>_<read|write>_<trapped|open>` and the 16 busiest instructions as
`vram_tiles.fault_at.<module+rva>.<kind>` (**which title code faults on promoted tiles**); `tiles_wait.fault_wait_timeouts`.

## Proof on the CPU

`victory-devmem park::multi_tests` (a slow answer holds the other faulter with one server and does not with two; 32
threads x 20 faults over 4 servers are answered once each), `vram_tiles::fault::tests` (stale streak ends after the
limit; the retry loop ends in 3 attempts instead of never; the scan detector), `devmem::svc::tests`.

## A/B (live, windowed, `--ab-live`; all sides are runtime switches, so one warm serves them)

```sh
HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19 ./target/release/victory-soak --ab-live \
  'VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce;VICTORY_DEVMEM_SVC_THREADS=1;VICTORY_VRAM_TILES_STALE_RETRIES=inf;VICTORY_VRAM_TILES_READAHEAD=0,\
VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce,\
VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce;VICTORY_VRAM_TILES_SEAM_WT=1,\
VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce;VICTORY_VRAM_TILES_SEAM_WT=1;VICTORY_VRAM_TILES_READAHEAD_WRITE=1,\
VICTORY_PLACEMENT_KERNELS=fa264909,eed314ce;VICTORY_VRAM_TILES_FAULT_STRIKES=1' \
  <w103 flags: --window --max-rss 20480 --for 100 ...> --out target/loop/tf-ab
```

Sides: `0` old fault path, `1` new defaults (plain), `2` new defaults + SEAM_WT (must not stall: frames keep
advancing past 70 s, `seam_write_faults` > 0, no `+0x23cf683`), `3` + write read-ahead, `4` earlier host-pin.
Read per side: `--profile-threads guest-23,guest-24,guest-25,guest-26,guest-27` (share parked in the fault hook, 17 % in w109), `vram_tiles.readback_submits`,
`snapshot_stale`, `fault_out.*`, `devmem.svc.answer_us_*`, `placement-kernel|` lines for fa264909/eed314ce
(`host.cooling` should drop on side 2), GPU ms/frame.

Expected (a prediction, not a measurement): readback submits 20.9k -> ~12-15k per 64 s and the five job threads'
parked share (17 % in w109) down by a quarter to a third (1-3 ms/frame per thread of title CPU); side 2 should
keep the 6 MB GPU-written UAVs in VRAM (eed314ce 27 ms host -> 0.007 ms VRAM per the g14 gates) without the stall.
