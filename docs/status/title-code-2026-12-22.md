# The title's code on the critical path: `CopyPageMappings` mmaps, and how far free hooks would get (2026-12-22)

CPU-only (no GPU run, no game load). Read from `target/loop/w232-pcf-quarantine/`. All runtime switches, nothing keyed.

## Where the title's page maps come from

`xmem.mmap.map_shared` made 255,499 calls; the `xmem.map.shared_over_*` classes, which only the
`XMemMapPhysicalPages*` paths count, add up to 78,134. So most are `map_alias`, the queue's `CopyPageMappingsBatchX`
(found by subtraction, not counted directly). It had none of the XMem paths' cuts, and it held the books' write lock
across every `mmap`. It is not a recorded hook, so `perf crit` charges it to "job title". In `guest-19`'s profile the
`mmap64` leaf is 1.2 % of samples (~0.9 ms/frame), under `alias` from the title's `+0xf2cc86`.

## Change (`alias_map.rs`, `VICTORY_XMEM_ALIAS_RUNS`, default on, `=0` = old)

- A run whose destination already shows exactly those pages (books, then `PROCMAP_QUERY`) is not mapped again.
- An unmap over anonymous memory is `madvise` (read side of the lock).
- Entries of one list that continue each other at both ends are joined (not where the source reaches into the
  destination).
- The books lock is not held across the `mmap`s, as on the XMem path. Consequence: during the `mmap` another thread
  may still read the old books, and two maps of one range are no longer serialised (only the title racing itself).
- `memory_remapped` is told the whole range as before, also for a skipped run.

Tests: `alias_lists_leave_what_the_locked_path_leaves` (600 random lists with overlapping sources, holes and repeats;
memory and books equal to the old path after each), `alias_entries_join_only_where_one_after_the_other_is_the_same`.

Bench (`--release --run-ignored only bench_alias_contended`, one long reader and one writer on the lock, machine
shared), wall of 2,000 lists, old -> new:

| lists that repeat what is mapped | old | new |
|---|---|---|
| 0 % | 644 ms | 364 ms |
| 50 % | 2,179 ms | 606 ms |
| 90 % | 1,844 ms | 121 ms |

The title's repeat share is not known. Expected: 0.3-0.8 ms/frame on `guest-19`; not proven.

Also: `mesh_probe::loop_limit_count` called `getenv` on every pipeline bind; now read once. `getenv` + `strncmp` are
~0.8 % of each job thread in the profile, this is part of it (~0.1 ms/frame, not measured). The rest includes
`victory_shader::emit::mesh_fallback` (translator-hashed, so changing it re-warms: batch it with an emitter change).

## Running time: nothing else of ours found over 0.3 ms/frame

- `clzero` traps: fixed (`clzero.emulated` 5, `patched` 5).
- Huge pages: title memfd has 10-14 MB huge-mapped of ~12 GB; `title-runtime-2026-12-21.md` measured memfd 4 KiB
  against THP at 144 against 141 ns a hop. Not worth the remap and tile-protection risk.
- HLE imports on the path 0.33 ms; `runnable` 0.34 ms; no write-combined title memory.

## If every hook of ours were free

Path, ms/frame: hooks 34.2 + submit 5.6 + **title 21.2 (13.35 run, 0.34 runnable, 7.51 blocked)** + GPU wait 9.0 +
wake 1.7 + other 2.1.

With hooks and GPU wait at zero: 13.35 + 0.34 + 1.7 = **15.4 ms if the title never blocks, ~19 ms with half of
today's blocked time**. So it does not fit 16.7 ms with any margin, and hooks are never zero: the blocked time must
go to about 1 ms and the hooks on the path to a few ms. This is one run's attribution with the recorder and profiler
on; a shorter job graph changes the path.

What limits it:

- Each job thread runs ~9.5 ms/frame of title code (12.4 % of samples), of which the descriptor copy
  `+0x4d9f059`/`+0x4d9f117` is ~7 % of all samples (~5.3 ms): three dependent loads per 32-byte descriptor, the
  title's own algorithm, memory latency. `guest-19` runs ~1.9 ms of title code. The five job threads are parallel;
  the 13.35 ms on the path is the serial chain job -> render thread -> present.
- Blocked: `vm_mmap_pgoff` in stalls of 50 ms and more alone is ~1.1 ms/frame; the rest of the 7.5 ms is not split by
  cause.

## To measure (main agent)

The next critpath load, no warm; A/B with `VICTORY_XMEM_ALIAS_RUNS=0`:

- `counters`: `xmem.map.alias_listed.{calls,pages}`, `alias_joined.calls`, `noop_skipped.calls`,
  `zero_in_place.calls`, `xmem.mmap.map_shared.calls` + `map_zero.calls` (the saving).
- `report.txt`: `perf crit job title ... blocked`, `mmap queued: guest-19 ...`; in `--profile-threads guest-19` the
  `mmap64` leaf.

## Next cuts

1. If `map_shared.calls` stays high: run `CopyPageMappings` on a worker, ordered on the queue (submissions and
   `Signal` wait for it). It is a queue operation, so the title thread need not wait; whether the title's CPU reads
   those addresses before a fence is unproven.
2. Ask the hooks owner to cache the other hot `getenv`s.
