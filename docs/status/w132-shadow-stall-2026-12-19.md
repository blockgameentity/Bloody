# w132: VRAM shadow stall at the title watchdog (CPU-proved only, 2026-12-19)

## What w131 side 3 showed
`VICTORY_VRAM_SHADOW=1` died at `+0x23cf683`: `op="demote" phase=Readback start=0xf5200000 len=182452224` stuck 30 s on
`devmem-svc-2`, `heap-publish` in GateWait on the same shadow, `guest-26` parked on a write fault at `0xf5abfcc0`.
`0xf5200000..0xf6d00000` is the title's CPU-written command-chunk + root-table region (also killed w106 side 2).

## Cause (inferred from log timing; the exact blocking call is NOT named)
1. A dispatch's UAV extent is the whole buffer, so the 174 MiB chunk span became a candidate.
2. `create` protected the pages, then held the shadow's gate through GPU idle + a 174 MiB upload. `guest-26` wrote into it
   ~0.1 s later; the fault service waited on that gate.
3. The shadow went Live, demote read back 174 MiB of unchanged bytes. The Readback phase stalled 29 s with no timeout error
   logged, so it sat in an unbounded call (Vulkan alloc/submit or the memfd map: unproven).
4. Secondary defects: `create` published the window after dropping the gate (racing demote's retract), and did an unbounded
   `gate.lock()` after publish; `range_excluded` ignored `excluded_vas`.

## Changes (`crates/victory-gpu/src/phys/vram_shadow/`)
- `home.rs` (new): lock-free `Life` mirror of the state; a touch during `Creating` **aborts** the creation (no gate wait, no
  readback); the readback runs on a helper thread bounded by `VICTORY_VRAM_SHADOW_HOME_MS` (4000, 0 = unbounded) with an
  abandon flag checked per 16 MiB piece; an abandoned/failed home bans the range. New phases `ReadbackCopy` / `ReadbackWrite`
  so the next log names the blocking call.
- `life.rs`: `create` checks for abort at every step, bounded copy (`VICTORY_VRAM_SHADOW_FILL_MS`, 4000; a slow copy bans),
  edges restored if the creation lost the race, publish only after `go_live()`, bounded post-publish retract.
- `screen.rs` (new) + `vram_tiles_cause::cpu_census`: refuses a candidate whose granules are mostly root-table-excluded or
  host/cooling (`excluded+hostile > 2 + granules/16`); `VICTORY_VRAM_SHADOW_CPU_SCREEN=0` = old. Counter `refused_cpu_written`.
- `VICTORY_VRAM_SHADOW_MAX_MIB` default 256 -> 64 (the 174 MiB chunk is refused by size as well).
- Counters: `vram_shadow.{aborted_creations,abandoned,refused_cpu_written}`.

## Tests
`cargo nextest run -p victory-gpu --no-fail-fast`: 1313 of 1314 pass; the one failure is the known pre-existing SIGSEGV
`heap_sweep::tests::only_views_that_are_not_unordered_access_are_deferrable`. New: `tests_home` (Life transitions, creator vs
touch race x300, touch answers in <100 ms while the creator holds the gate 400 ms, `bounded` done/timeout/inline, `pieces`
tiling, `copy_pieces` abandon/error order, edge restore), `screen` (3), `cpu_census` (1).

## Coverage in the w131 logs (`placement-kernel|`)
Survive the default (256 KiB..64 MiB, CPU screen): GatherCopy `eed314ce` UAV `0x73760bdf00+6 MiB` (host in every side:
13.5 ms in host memory vs 0.006 ms in VRAM, gate G19) and `fa264909`'s two W UAVs `0x734dab6a10` / `0x734e06d210` (5.7 MiB each).
Need `VICTORY_VRAM_SHADOW_SMALL=1` (+ `_MIN_KIB=128`): `fa264909`'s 3 KiB UAV (`0x734dab5310`, the cost of its 4.1 of 4.2 ms)
and 183 KiB UAV. Small R views of CPU constants are CPU-written: never shadowed.
Host traffic removed: ~6.3 MB/frame (GatherCopy) + up to ~12 MB/frame (`fa264909` writes) = ~18 MB/frame of 230 MB/frame
host writes (~8 %). The other not_promoted/mixed host writes (162 / 39 MB/frame) are not these views.
Expected GPU: GatherCopy 6.8-23 ms/frame (side 0 / 5 / 2) + `fa264909` ~4.2 ms (SMALL side only).

## GPU A/B for the orchestrator
- A: `VICTORY_VRAM_SHADOW=1`
- B: `VICTORY_VRAM_SHADOW=1;VICTORY_VRAM_SHADOW_SMALL=1;VICTORY_VRAM_SHADOW_MIN_KIB=128`
- against plain. Read: `vram_shadow.*` counters, `refused_cpu_written`, `abandoned`, watch lines (phase names), `placement-kernel|`
  of `0x73760bdf00`, GatherCopy and `fa264909` ms/bind, no watchdog at `+0x23cf683`.
