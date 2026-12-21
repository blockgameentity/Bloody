# The compute dispatch hook chain: phase timers, a full-chain bench, five cuts (2026-12-21)

CPU-proved only (unit tests, release micro-bench). No game load, no GPU run, no warm (runtime switches only).
Follows `ei-path-2026-12-21.md`: `t.ei.compute_hooks` was 36 % of `execute_indirect` (11.65 s, ~8 us a call live, 1.43 M dispatch-kind
calls), and the same chain runs on every direct `Dispatch` (`list_record.dispatch`, 3.9 ms/frame).
At ~1,000 calls per thread-frame each microsecond cut is ~1 ms/frame.

## 1. One function, phase timers: `t.ch.*`

The two call sites (`record_call::dispatch`, the dispatch kinds of `execute_indirect`) now call `compute_hooks::run(list, direct)` (same
order as before: audit, devmem (direct only), taint, placement census, skin alloc). `compute_phase.rs` times it:
one call in 16 per thread is timed phase by phase (`VICTORY_CH_PHASES=0` off, `=all` every call; an unsampled call costs one thread-local
bump, a mark one thread-local flag test).

`t.ch.<phase>.{count,sum_us,max_us}` (count and sum scaled by 16), phases in chain order:
`audit`, `devmem`, `walk_roots` (`taint::roots`, the table walk), `walk_extra` (`extra_compute_uavs`, slots past 16), `ledger`,
`shadow` (`scratch::note` + `note_ranges`), `written` (tile demotion notes), `book` (the book lock: drop lookup + count, `any`, `clears`),
`dropped` (the drop path), `clear` (a ready dispatch's clear / keep path), `handoff` (the walk given to the hint), `placement`, `skin`,
and `total` (the whole call: `sum_us / count` is the live ns per call; it is the number `t.ei.compute_hooks` should match for dispatch kinds).
Marks inside the walks charge `walk_*` where the walk happens (it is lazy).

## 2. Bench: `taint/chain_bench.rs`

`compute_hooks::run` on a dispatch of the live shape: two root tables, 10 slots (3 UAV, 5 SRV, 2 CBV) and 4 slots (1 UAV), so 4 UAVs;
tile tracking on; the title's slot counts told every 32 calls as `table_fill` does (the bench arena now lives below 2^40 so `pack` accepts
its tables: before this the counts never applied in the bench and `extra_compute_uavs` walked into the neighbouring tables, 0.5-0.7 us);
the VRAM-shadow book is the real one (the test process opens the device the other `victory-gpu` tests open; nothing is submitted).
A ticker moves the frame every 2 ms (the title: ~75 ms: conservative for the drop memo). Mixes: `hit` (one table content) and `rotate8`.
`policy-skipped` = the list's pipeline is skipped by policy (77 % of the live indirect dispatches), `ready` = a ready pipeline (the rest).

```
VICTORY_CH_PHASES=all cargo nextest run -p victory-gpu --release --run-ignored only bench_chain_phases --no-capture   # per phase
cargo nextest run -p victory-gpu --release --run-ignored only bench_chain_cuts --no-capture                           # every cut off / alone / all
```

### Breakdown (ns per call, `hit`, `VICTORY_CH_PHASES=all`, direct dispatch, load 12 on 28 threads)

| phase | old 1 thr | old 5 thr | new 1 thr | new 5 thr |
|---|---|---|---|---|
| audit | 16 | 16 | 16 | 17 |
| devmem | 20 | 20 | 20 | 21 |
| walk_roots | 494 | 703 | 422 | 612 |
| walk_extra | 219 | 383 | 29 | 33 |
| shadow | 64 | 75 | 63 | 71 |
| written | 38 | 42 | 38 | 43 |
| book | 134 | 371 | 90 | 348 |
| dropped | 52 | 60 | 58 | 67 |
| handoff | 86 | 93 | 63 | 67 |
| placement | 29 | 35 | 34 | 36 |
| skin | 20 | 20 | 20 | 21 |
| **total (policy-skipped)** | **1190** | **1838** | **870** | **1355** |

What is left, in order: `walk_roots` (47 %: `parameters_in`, one `readable_end` a table, 16 `record_at` a table, the memo compare and copy;
`readable_end` is 90-300 ns a call in `bench_walk_pieces`, behind the title's readable probe and the `t.readable` stage timer), the book lock
at 5 threads (350 ns while five threads hammer it; live the duty cycle is far lower), the memo-hit shadow / tile notes (~100 ns together).

## 3. The cuts (each: runtime switch, `=0` = old; no translation key, no warm)

| switch | what | pure overhead because |
|---|---|---|
| `VICTORY_CH_EXTRA_COUNT_FIRST` | `extra_compute_uavs` asks a table's told slot count (`count_at`) before its readable end; a count <= 16 skips the table | the old code probed `readable_end` and then discarded the table for the same count |
| `VICTORY_CH_ROOTS_POOL` | a dispatch's walk result (`Roots`, 7 vectors) is built in a recycled one (per-thread pool of 4; given back by the handoff replacement, `Cache` drop/forget, `dispatch_writes`) | 3-6 allocations and frees a hook |
| `VICTORY_CH_PARAMS_ONCE` | the two table walks of a hook share one `parameters_in` (shard lock + `Vec`) | read twice a hook, same answer (a demotion forgets it) |
| `VICTORY_CH_BOOK_FX` | the book's maps (`pipelines`, `infos`, `drops`, `accumulating`) hash with Fx; a map keeps the hasher it was made with | 4 SipHash probes under the global lock |
| `VICTORY_CH_BOOK_LEAN` | a dropped dispatch does not ask `any` / `clears` (only a ready one reads them; the drop's notes roll the book themselves) | two probes under the lock |
| `VICTORY_CH_SKIP_EMPTY` | no tile / shadow / scratch note of an empty range list (`taint/notes.rs`, moved out of `taint.rs`) | a note of no range changes no book; it only probed its repeat memo (the `note_repeat.skipped` counter now counts fewer) |

### Numbers: whole chain, ns per call, best of 9 interleaved rounds (median in the raw output), load 20

| mix | thr | old | skip_empty | extra_count | roots_pool | book_fx | book_lean | params_once | **all on** |
|---|---|---|---|---|---|---|---|---|---|
| policy-skipped hit | 1 | 986 | 920 | 863 | 830 | 940 | 955 | 919 | **584 (-41 %)** |
| policy-skipped rotate8 | 1 | 1155 | 1135 | 1146 | 993 | 1115 | 1121 | 1090 | **861 (-25 %)** |
| policy-skipped hit | 5 | 1811 | 1804 | 1617 | 1695 | 1619 | 1749 | 1706 | **1298 (-28 %)** |
| policy-skipped rotate8 | 5 | 1826 | 1935 | 1896 | 1835 | 1836 | 1857 | 1849 | **1528 (-16 %)** |
| ready hit | 1 | 904 | 899 | 770 | 763 | 924 | 909 | 815 | **557 (-38 %)** |
| ready rotate8 | 1 | 1025 | 1011 | 1014 | 875 | 1037 | 1024 | 966 | **787 (-23 %)** |
| ready hit | 5 | 1387 | 1338 | 994 | 1219 | 1394 | 1450 | 1382 | **863 (-38 %)** |
| ready rotate8 | 5 | 1539 | 1510 | 1537 | 1528 | 1637 | 1523 | 1514 | **1395 (-9 %)** |

Weighted 77 % policy-skipped / 23 % ready: `hit` 1 thr 967 -> 578 ns (-40 %), 5 thr 1713 -> 1198 (-30 %); `rotate8` 1 thr 1125 -> 844 (-25 %),
5 thr 1760 -> 1498 (-15 %). `rotate8` is the harder case (eight table contents in turn: the walk memo and the drop memo miss more).
Single cuts are 0-170 ns each and compound (the single columns do not add up to `all on`: the pool and the shared parameters save
allocator and lock traffic the others also touch). Machine load was 12-20 while measuring: only best-of is comparable, and 5 threads here
hammer the book lock at 100 % duty, live it is ~5 % (1,000 calls a thread-frame of 75 ms).

**Expected on the path: 0.3-0.5 us a call hot, so 0.3-0.5 ms/frame over ~1,000 calls a thread-frame for the indirect + direct dispatch
kinds together** (more if the live cache-cold factor of the earlier rounds, 3-4x the bench, applies to the removed loads and allocations; I
cannot measure that on the CPU). Not the 3 ms of `compute_hooks`: most of it is the per-call work every call needs (`parameters_in`, the
readable probe, the record reads, the memo compare).

## 4. Tests (`taint/ch_tests.rs`, `compute_phase`)

`cargo nextest run -p victory-gpu --release`: 1781 passed, 65 skipped.

* `every_cut_leaves_the_book_the_tiles_and_the_hint_the_old_chain_leaves`: a scripted run (6 lists: 2+1 policy skips, 1 pending, 2 ready; tables of
  16 / 20 / 12 / 6 slots with a UAV at slot 16 no other slot names; slot counts told for the even lists only; 4 frames x 300 random hooks, direct
  and indirect) once with every switch off and then with each switch alone and all on, each in a fresh thread. Compared: the `dispatch_writes` the hint is
  given after every hook, the book and summary probes after every frame (`hit` / `extra` / `policy` / `nothing`), the drop counters, the per-label drop
  counts, and the tile book (marked pages and the mark / skip / demote counters). Mutation-checked: a count threshold of 24 instead of 16 in
  `extra_count_first` fails it on the tile book.
* `a_recycled_walk_result_holds_only_the_next_walk`: 200 random walks of four table shapes through the pool equal the pool-off walks field by
  field (mutation-checked: removing `clear` fails it).
* `a_tile_note_of_no_range_changes_nothing` (the claim behind `SKIP_EMPTY` for the tile book), `the_book_answers_the_same_under_either_hasher`
  (a switch flipped after a book was made does not change that book's maps).
* Not provable on the CPU: the shadow book's `note_ranges(&[])` (the loop body does not run; only its repeat memo is touched), and
  `VICTORY_VRAM_SHADOW`'s worker. `SKIP_EMPTY` leaves them alone by construction.

## 5. What to read in the next load

* `t.ch.total.sum_us / count` (live ns per hook) and each `t.ch.<phase>` row: the split this note could only guess. **Read with
  `VICTORY_STAGE_TIMERS=cpu`** for the other `t.*` rows (wall clock over-reads under load). `t.ch.*` is wall clock too.
* `t.ei.compute_hooks.sum_us` against the earlier 11.65 s, and `perf crit` `list_record.dispatch` / `.execute_indirect` ms/frame.
* A/B (runtime switches, no warm): `--ab-live 'plain,VICTORY_CH_EXTRA_COUNT_FIRST=0;VICTORY_CH_ROOTS_POOL=0;VICTORY_CH_PARAMS_ONCE=0;VICTORY_CH_BOOK_FX=0;VICTORY_CH_BOOK_LEAN=0;VICTORY_CH_SKIP_EMPTY=0'`.
* If `t.ch.walk_roots` is still >= half of `total`: the next cut is the per-table `readable_end` (a per-thread answer keyed by the XMem books'
  generation; the books have none yet) and `parameters_in`'s shard lock.
* `note_repeat.skipped` falls with `SKIP_EMPTY` (fewer empty calls counted); `taint.*` counters are unchanged.

## 6. Not done

* A memo of the whole UAV range set keyed by the root slice bytes: the cost is not the walk's result but reading the tables (`record_at` x16, the
  readable probe) that any key must read too; `walk_memo` already keeps each table's answer.
* Skipping the write-notes of a policy-dropped dispatch (the `VICTORY_TAINT_DROP_NOWRITE` idea of the last note): it changes tile and shadow state
  for a dispatch the host drops, which needs a live A/B; left alone.
* A lock-free thread memo of the book's per-list drop facts (would remove the book lock from a repeating drop): needs a per-list pipeline
  epoch that every bind of a list bumps; without a live hit-rate measurement it may never hit. `t.ch.book` will say whether it is worth it.
