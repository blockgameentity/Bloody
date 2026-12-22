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
- The books lock is not held across the `mmap`s. Readers of the books may see the old pages during an `mmap`.
- Writers are ordered by `dest_lock.rs` (see the section below).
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

## The race the review found, and the fix

9f144105 dropped the books lock without putting anything in its place: two maps of one destination could leave the
books and the kernel showing different pages until the next map (review test: 5,934 of 20,000 rounds for a map
against an unmap). The `XMemMapPhysicalPages*` paths had the same two-step window before this branch.

`dest_lock.rs`: 64 striped locks over 2 MiB units of address, always taken in ascending order. Every writer
(`XMemMapPhysicalPages` map and unmap, both scatter forms, `CopyPageMappings`, old path included) holds its
destination stripes from before the skip decision until the books are told; `CopyPageMappings` holds its source
stripes too. Readers of the books never take them. Not covered: decommit and free.

Tests: the three in `alias_review_tests.rs`, and `overlapping_writers_leave_books_and_kernel_agreeing` (4 threads,
all four writers, 4,000 rounds). With the locks mutated to nothing it reports 2,553 disagreements and the review
test fails.

Same bench, `--stress-count 7`, median wall of 2,000 lists, locked old path / 9f144105 / fixed:

| repeats | old | first | fixed |
|---|---|---|---|
| 0 % | 217 ms | 88 ms | 117 ms |
| 50 % | 109 ms | 27 ms | 31 ms |
| 90 % | 142 ms | 25 ms | 16 ms |

Runs vary by several times, so only old against the other two is a clear difference. The bench has one mapping
thread: it shows the uncontended cost of the lock is inside the noise, not what writers waiting on each other cost.
The times are far below the table above, which was measured once on a different day's load.

Also: `mesh_probe::loop_limit_count` called `getenv` on every pipeline bind; `main` now reads it once (same fix, merged). `getenv` + `strncmp` are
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
