# w135: where `table_stamp` goes with `TABLE_TRANSIENT`, and the shared witness level (2026-12-19, CPU-proved only)

Read from `target/loop/w132-ab` (0-plain, 5-table_transient-1, 6-plain) and `w134-shadow` (0-plain, 3-plain). The machine was at
load 20-30 in all of them, so every `t.*` timer is wall time with preemption in it (`VICTORY_STAGE_TIMERS=cpu` fixes that).

## 1. Per table, from the counters (job threads guest-23..27; a table = `t.table_stamp.all.count`)

| per table | w132 side 0 plain | w132 side 6 plain | w132 side 5 `TABLE_TRANSIENT=1` |
|---|---|---|---|
| tables | 1.594M | 1.379M | 1.189M |
| `t.table_stamp` | **21.7 us** | 22.3 us | **14.6 us** (x1.5) |
| of it whole stamps (`t.stamp` on the 5 threads) | 5.2 us x 0.97 | | 3.4 us x 0.97 = **23 %** |
| of it everything else (the 10.7 slots' scan) | 16.7 us | | **11.2 us = 77 %** |
| memo hits (`stamp_memo.hit`) | 10.2 | 10.6 | 6.6 |
| whole stamps (`stamp_memo.fill`) | 1.03 | 1.07 | 0.97 (placed 0.7, constant 0.21) |
| `stamp_index` slot notes (heap path) | 823k slots | 802k | **96k** |
| witness `skip` / `miss` | 0 / 9.2 (record 0) | 0 / 9.8 | **2.76 / 7.57** (record 4.14, refused 0.48, **not recorded 2.95**) |
| `stamp_memo.unwritten` (title copied a stamped heap record) | 7.3 | 7.5 | 3.6 |
| `table_stamp` ms/frame (report) | 146.7 | 118.7 | **82.3** |
| lit / final at 66 s | 91 / 69 % | 95 / 89 % | 98 / 88 % |

- **TRANSIENT works live and the witnesses run for the first time** (`record` 0 -> 4.9M). `jobs_dropped` is 0 (the heap scan never
  had a job for a slot a table fill covered, so what that switch gives up was never exercised in this run).
- **What is left is the slot scan, 77 %**: 7.6 of 10.7 slots a table are not answered by a witness; each is a memo hit's chain of
  dependent loads and then a `record` (a second memo lookup `peek`, `stamp_cas::holds`, a 64-byte write) whose witness is read
  back 0.67 times (4.9M recorded, 3.3M skips). The whole stamps are 23 %: 0.7 a table are *placed* views the memo never saw
  (`miss_absent` 1.08 a table), 0.2 the per-draw constant view.
- Skip rate 27 % live against 91 % in the old bench. Why is not in the counters: either the records of a frame are mostly distinct
  per thread (a record every draw of a material copies is a first sight once per *thread*, five times what it needs: that is
  what the shared level answers), or the 16k-entry per-thread table thrashes (a frame has ~12.5k slots a thread; the knob below).
  `stamp_witness.retry` (new) says whether the 2.95 unrecorded a table are `Stamp::Retry` slots.

## 2. What was built (all runtime switches, no warm)

- `VICTORY_WITNESS_SHARED=1` (**off**; `list/stamp_witness_shared.rs`): a second witness level every thread reads on a miss of its
  own table and fills when it records (2^15 sets x 2 x 64 B = 4 MiB, `VICTORY_WITNESS_SHARED_LOG2`; a seqlock per line, a writer that
  loses the CAS gives up, a write is skipped when the line already holds the witness). A hit is checked exactly as a local one
  (frame, `gens_now`, key epochs, dirty marks, entry frees: all global state) and promoted into the thread's table. Prefetched in
  stage A with the local lines.
- `VICTORY_SLOT_WITNESS_LOG2` (default 13): the per-thread table's sets (14-15 = 2-4 MiB a thread).
- Counters `stamp_witness.{shared_hit,shared_put,retry,indexed}`: shared hits, shared line writes, slots whose stamp did not settle
  (no witness possible), heap-path slots refused a witness.
- Tests (`list::stamp_witness::tests`): a second thread skips exactly what the first recorded (16 skips, 7 shared hits, 0 misses;
  without the level 7 misses), a witness of an old generation answers on no thread, **the page holds the same bytes with the
  level off / per-thread / shared** over 3 frames x 3 threads with a mid-run import move, the shared table returns a witness whole.
  Existing witness, transient and memo tests pass (the one SIGSEGV, `heap_sweep::...deferrable`, is the known unrelated one).

## 3. Bench in the live shape (`bench_witness_shared`, release, 5 threads, tables in the heap range, TRANSIENT on, 8 frames x 1,200 tables, 4 MiB cold read before each table)

A slot is 9 % a fresh record (per-draw constant view: a whole stamp), a share from `hot_n` records all threads draw from, the rest
from a per-thread recurring set that comes back every frame. ns/slot, best of 5 alternated runs, slowest 1 % of tables left out,
two full runs agree within 3 %:

| hot share / records / recurring | witness off | per thread (skip) | + shared (skip) | shared vs per thread | shared vs off |
|---|---|---|---|---|---|
| 15 % / 1500 / 14k | 298-314 | 311-353 (57 %) | 305-340 (69 %) | x1.02-1.04 | x0.92-0.98 |
| 15 % **private** / 1500 / 14k | 307-315 | 316-345 (57 %) | 330-354 (67 %) | **x0.96-0.97** | x0.89-0.94 |
| 25 % / 3000 / 14k | 299-312 | 322-325 (55 %) | 295-299 (70 %) | x1.05-1.09 | x1.00-1.04 |
| 40 % / 1500 / 8k | 247-255 | 253-259 (69 %) | 231-241 (78 %) | x1.07-1.10 | x1.05-1.07 |
| 60 % / 1000 / 8k | 202-209 | 201-203 (78 %) | 188-194 (82 %) | x1.05-1.07 | x1.07-1.08 |
| 10 % / 1500 / 30k | 333-363 | 356-372 (48 %) | 355-369 (62 %) | x1.00-1.01 | x0.94-0.98 |

Read, without flattering it:
- The shared level is worth **0 to 10 %** of a table scan, more the more records the threads share, and **-3 % where nothing repeats
  across threads** (the private row). It is not the factor the job needs.
- **The per-thread witness itself is break-even or a few percent *slower than witnesses off* at every skip rate here** (x0.93-1.02):
  at 27 % live skip it very likely is not a win (the old benches' 91 % skip and x1.3-1.4 were a shape no run has). The first thing to
  read live is the side `TRANSIENT=1;SLOT_WITNESS=0`.
- A whole stamp of an unseen constant view is 254 ns (1 thread) / 440 ns (4 threads) here (`bench_whole_stamp`), and `bench_stamp`
  says 70-90 ns for a hit, against live means of 3.4 us and ~1.5 us. The model's ns/slot (200-350) is 4-7x below live (1.4 us
  a slot): the gap is the machine (load 20-30 on 28 threads: preemption, cold lines), which no bench here reproduces. **Only a
  live CPU-time reading can rank the layers.**

## 4. Should `VICTORY_TABLE_TRANSIENT=1` be the default? Yes, after one more live side

Evidence for: the counters above (`table_stamp` per table 21.7/22.3 -> 14.6 us, 119-147 -> 82 ms/frame, `stamp_index.slots`
823k -> 96k, witnesses live), the 5-thread bench (`bench_transient_threads`, tables in the heap range, this tree: heap slots with
witness 836-1156 ns/slot, transient + witness 134-161, **x6.2-7.2**), the 1-thread cold benches (x1.5-2.5), picture parity
(lit 98 %, final 88 % against 91-95 / 69-89), the `heap_transient` and `heap_stamp` unit tests (identical page bytes on/off among them). Evidence against: none; what it
gives up (persistent descriptors in a slot that once held a table fill are not restamped by the heap scan after a retire) was
exercised 0 times (`jobs_dropped` 0). What is missing is a second side to rule out the machine's noise: its fps (4.85) sat between
two plain sides (4.18, 5.92). Flip it with the second live side below; the shared level and witnesses off/on follow from the same run.

## 5. For the GPU runner (windowed, one load per side, runtime switches only: one shared warm / `--ab-skip-warm`)

Set `VICTORY_STAGE_TIMERS=cpu` for every side (a syscall per timer; `t.*` become this thread's CPU time, which a loaded machine
does not inflate):

```
VICTORY_STAGE_TIMERS=cpu scripts/gpu victory-soak ... --ab-live 'plain,VICTORY_TABLE_TRANSIENT=1,VICTORY_TABLE_TRANSIENT=1;VICTORY_SLOT_WITNESS=0,VICTORY_TABLE_TRANSIENT=1;VICTORY_WITNESS_SHARED=1,VICTORY_TABLE_TRANSIENT=1;VICTORY_WITNESS_SHARED=1;VICTORY_SLOT_WITNESS_LOG2=15;VICTORY_WITNESS_SHARED_LOG2=17,plain' --ab-skip-warm ...
```

Read per side (`counters-*.json`, `perf frame`): `t.table_stamp.guest-23..27` (CPU now) per `table_stamp.count`, `t.stamp.guest-2x`,
`stamp_witness.{skip,miss,record,shared_hit,shared_put,retry,indexed,refused}`, `stamp_index.slots`, `heap_transient.*`, null binds
and `lit-world`. Decisions: side 1 vs 0 and 5 = TRANSIENT default; side 2 (witness off) vs 1 = whether the per-thread layer pays
(if it does not, make `VICTORY_SLOT_WITNESS` default off with TRANSIENT); side 3 vs 1 = whether the shared level pays
(`shared_hit / (skip + miss)` is the cross-thread repeat rate the bench had to guess; under ~10 % it cannot pay); side 4 = table
sizes. For where a thread's CPU goes, add `--profile-threads guest-23,guest-24,heap-scan-0` on side 1.
Expected: nothing in fps beyond what the job threads' share of the critical path is (a few ms of frame, as `docs/status/w132`).
