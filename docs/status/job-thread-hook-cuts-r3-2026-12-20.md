# Job-thread hook cuts, round 3 (2026-12-20, CPU-proved only)

Source run: `target/loop/w198-plain-warm` (10.9 fps, frame 93.8 ms, GPU busy 56 %), profile of `guest-23`
(`profile-guest-23.folded`, 6494 samples at 199 Hz). Rounds 1 and 2 are not repeated here.

## Profile attribution (guest-23)

4609 samples are waits (`syscall` leaf). **1885 are busy = 29 % of the thread = ~27 ms of the 93.8 ms frame.**
Frames are scan-derived (ptrace stack scan, no unwinder): outer frames are reliable, inner ones are often stale
(`enabled`, `record`, `event`, `__clock_gettime` show up where nothing calls them). So the table goes to *hook*
granularity, not line granularity.

| Outermost our-frame | % of busy | note |
|---|---|---|
| (none) leaf in title code (RVA 0x4d9f059/0x4d9f117, a 32-byte `vmovups ymm` descriptor copy into our memory) | 13 | not ours |
| (none), other frames | 20 | scan lost the hook |
| stamping (`stamp_slot_with` / `stamp_table_with` / `stage_*`), all hooks | 29.5 (~8 ms) | flat inside, max leaf 6 % |
| `compute_constants` + `graphics_constants` | 7.0 | **cut 2** (global constants mutex) |
| `execute_indirect` | 4.8 | **cut 1** (taint book) |
| `dispatch` | 4.2 | **cut 1** |
| `create_cbv` | 5.3 | CBV lean stamp, inherent (9.57M witness refusals = per-draw unique records) |
| `root_table` / `root_table_c` | 6.9 + 2.1 stamp | |
| `create_placed_srv` | 3.4 | |
| `set_pipeline` (stamp) | 3.8 | |
| `dispatch_mesh`, `copy_simple` | 1.5 each | |

Leaves under those hooks: parking_lot `lock` 45 + `unlock` 24 + `__sched_yield` 11 (~3.7 % of busy, contended
mutexes), `any` 26 and `{closure#0}` 69 (slice scans), `mi_page_malloc_zero` 35-41 (per-call allocations),
`getenv` 14 + `__strncmp` 13.

What the counters of the same run say about those leaves:

* `taint.dropped_dispatches` = `taint.dropped_by_policy` = 412,140 (~75 % of dispatches, all policy skips: the BVH
  builder / RT programs) and `taint.ranges` 4.68M (~11 ranges added per dropped dispatch). A policy skip taints
  nothing, but `add_extra` still recorded ranges for the *diagnostic* would-skip counters, so the book's `extra`
  list sits at its 4096 cap for most of the frame, and **every `execute_indirect` (1.42M calls, ~660 per job
  thread per frame) scanned all 4096 entries under the one global book mutex** (`taint.would_skip_*` are 817 and 9:
  the scan answers "no" almost always). Each dropped dispatch also built the label (`format!`), the drop key
  (`format!`), a temp `Vec` and one `String` per range, and lowercased the label in `args_producer`.
* `read.descriptor.wc` 63M reads are the console's cache class, not a host write-combined mapping (see
  `counters/memory.rs`); Linux pages are ordinary cached mmap. Ruled out as a cost.
* Witness refusals 9.57M = the CBV run-stamped slots (unique per-draw records handled before the memo): no twin
  by bytes exists, inherent (~100 ns each).

### Not resolved from the profile (and what will name it)

* ~65 `getenv` samples (3.4 % of busy, ~0.9 ms) under `execute_indirect > flush_roots > record`. No uncached
  `std::env::var` was found on that path by an audit of every `env::var` in `victory-gpu` (the two per-submission
  `VICTORY_SLICE_TRACE` reads are 31/frame). The frame is probably stale; the call is in a callee the scan does
  not name. Next load: profile with `--profile-threads guest-23` again, or `ltrace`-free: `VICTORY_STAGE_TIMERS=cpu`.
* The "~14 ms outside every stage timer": the profile cannot see it below hook level. Of it, this round
  accounts for taint (cut 1) and the constants view (cut 2). The rest is spread flat (no leaf above 6 %).

## What was cut

### Cut 1: taint book (`VICTORY_TAINT_FAST`, default on, `=0` = old linear lists, no warm needed)

`taint/index.rs`, `taint/book.rs`, `names::loaded()`.

* `extra` (diagnostic "what the old rules would have tainted") is an index of its *unique* `(start, end)` ranges in
  insertion order behind four page filters (4 KiB, 2 MiB, 1 GiB, 512 GiB; a range sits in the first level where it
  covers < 64 pages). A query that shares no page with any entry is a few bit reads; one that might is an exact scan
  of the unique entries returning the first overlap, i.e. the same entry the old scan found. The old cap (4096
  entries, duplicates counted) and the per-call dedupe are reproduced, and once the cap is hit `add_extra` returns
  at once (the old code built and threw away its `Vec` and `String`s). `any_for_draws` is "policy index non-empty".
* Labels, `args_producer` and the drop key are cached per hash (`Info`; re-made once when the name table finishes
  loading, so counter keys stay exactly the old ones). `count_dropped` is one map lookup, no `format!`.
* `top_drops` reads the clock every 64th drop instead of every drop.
* `taint.rs` lost its `accumulates*` helpers to `taint/accumulates.rs` (line cap).

Proof: `taint::fast_tests::indexed_extra_lists_answer_like_the_linear_ones` runs 4 seeds x 6000 random ops (add_extra
of 0/1/3/11/40/5000 ranges of title-like sizes incl. 16 MiB and 174 MB, `add`, `clear`, frame rolls, repeats) on an old
and a new `Book` and asserts `extra_hit`, `policy_hit`, `hit`, `any_for_draws` equal after every query (hits and
misses both > 100). `cached_labels_and_drop_counts_match_the_formatted_ones` compares `Dropped` (label, args flag,
policy, key) and `top_drops` over 2000 random binds.

Bench (`bench_taint_book`, release, 5 threads on one lock, live shape: 192 dropped dispatches x 11 ranges and
~660 indirect queries (hit + wild + extra_hit) per thread per frame, a frame barrier so the book rolls once a frame;
machine load ~15; 6 alternating runs, median ms of book work per thread-frame):

| distinct buffers | old | new | |
|---|---|---|---|
| 300 (adversarial: thousands of distinct ranges) | 14.2 | 3.0 | x4.7 |
| 40 (the title reuses buffers) | 13.4 | 1.57 | x8.5 |

(runs old 13.8-14.3, new 2.9-3.2 at 300; old 13.1-13.9, new 1.37-1.59 at 40.) The bench includes ~0.1 ms of range
generation and ~1000 lock round trips per thread-frame; the remaining 1.5-3 ms is lock contention that is still there.

### Cut 2: process-wide "last constants" view (`VICTORY_LAST_CONSTANTS_SHARDED`, default on, `=0` = old mutex)

`list/roots/last_constants.rs`, hooked from `store::{set_last_constants,last_constants}`.

Every `Set*RootConstants` upserted its slot into one `Mutex<[ConstantList; 2]>`; the only readers are the
submission's `publish` (~31 a frame). Now each thread writes its own table (an uncontended lock) with a stamp (TSC on
x86-64, kept strictly increasing per table; one shared counter elsewhere) and a reader merges: per slot the
highest-stamp value, slots ordered by their lowest first stamp (= the order they pack in a slice, as before).

Proof: `last_constants::tests::the_merged_tables_answer_like_the_shared_one`: 5 emulated threads, 4 seeds x 4000 random
writes, snapshots against random root signatures equal to the old table's `snapshot_constants` (values and order).

Bench (`bench_root_constants_threads`, release, `set_constants_for` slots 6-8, changing value, each thread its own list):

| | old | new |
|---|---|---|
| 1 thread | 44 ns/call | 60 ns/call |
| 5 threads | **822 ns/call** | **68 ns/call** |

Two threads setting the same slot within a few cycles have no true order either (the old order was the lock race).

## Expected effect per job thread

* Cut 1: the profile puts `execute_indirect` + `dispatch` at ~9 % of busy (~2.5 ms) and the lock/yield/alloc leaves
  add to it; expect **~2-4 ms per job thread per frame** (the bench's 10-12 ms saving is an upper bound for a
  frame whose book is full of distinct ranges, with all five threads contending).
* Cut 2: `compute_constants` + `graphics_constants` are 7 % of busy (~1.9 ms); at 822 -> 68 ns expect **~1.5-1.8 ms
  per job thread per frame**.
* Together ~3.5-5.5 ms of ~25 ms CPU per job thread; ~14 % of the frame's critical chain if the job threads are on it.
  Not measured live.

## Next plain load: what to read

* `taint.extra_filtered` / `taint.extra_scanned` (new): queries answered by the filters vs needing an exact scan.
  Expect filtered >> scanned (`would_skip_*` are ~800 of 1.4M). A high scanned rate means big ranges dominate: raise
  the number of levels or sort the huge list.
* `perf` rows: `execute_indirect`/`dispatch` hook time, `t.compute_constants` rows, the busy % of `guest-23..27`
  (was 26 % of a core, ~25 ms), and `lock`/`unlock`/`__sched_yield` leaves in `--profile-threads guest-23`.
* A/B on the runner (never run here): `scripts/gpu` with `--ab-live 'plain,VICTORY_TAINT_FAST=0;VICTORY_LAST_CONSTANTS_SHARDED=0'`
  (both are runtime switches, no warm; the picture must be unchanged, 0 px).
* Still open: the `getenv` leaf, `create_cbv` (5.3 %), and the 20 % of samples the scan attributes to no hook.

## Tests

`cargo nextest run -p victory-gpu`: 1575 passed, 42 skipped (the two known flakes did not fire this run).
Benches: `-E 'test(bench_taint_book) | test(bench_root_constants_threads)' --release --run-ignored only --no-capture`
(`BENCH_POOL=<n>` sets the distinct-buffer count).
