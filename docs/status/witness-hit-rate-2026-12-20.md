# Slot witness hit rate: why 37 % live, and what changed (2026-12-20)

CPU-proved only (unit tests + bench), no GPU or game run. Branch `t3/d740f6f4`. Runtime switches, no warm needed.

## 1. Miss breakdown of w199 (`/home/desu/proj/Bloody/target/loop/w199-plain`)

The live "37 %" is skip against skip + miss (8.18M / 21.8M); the real denominator is every slot visit (~30.0M), because
refused indexed slots are neither. `indexed` (16.38M) is counted twice per visit (once at `skip`, once at `record`).

| bucket | count | share of ~30.0M slot visits |
|---|---|---|
| skip (witness answered) | 8.18M | 27 % |
| refused at `skip`: indexed heap slot (`indexed` / 2) | ~8.19M | 27 % |
| miss, no witness could be made: run-stamped view (`refused`, no memo entry) | 10.49M | 35 % |
| miss, witness recorded (first sight of the bytes on this thread) | 3.14M | 10.5 % |

Cross-checks: `cbv_fast.run_hit` 4.06M + `placed_run_hit` 6.88M = 10.93M run-stamped (matches `refused` 10.49M);
`stamp.calls` 22.35M ~ the non-skipped visits 21.8M; memo hits 9.9M = kind-0 4.81M + placed 4.65M + const 0.43M.

Among the slots a bytes-keyed witness can serve at all (not indexed, not run-stamped) the skip rate is already
8.18M / (8.18M + 3.14M) = **72 %**. So the low live rate is mostly the denominator:

* **27 % indexed heap slots**: refused by design since `13e37dfb` (they owe `stamp_index::note_dev` and `heap_owners::note`
  to their own address, which a bytes-keyed witness cannot pay). 80,739 distinct indexed slots (`stamp_index.slots`), revisited
  every frame by the same tables. This is fixable and is the main change.
* **35 % run-stamped views** (`stamp_cbv::run_stamp`, `Mode::Front`): per-draw constant/placed buffer views. They have no memo
  entry on the thread (`peek` -> `NoMemo`), so no witness is ever made, and the per-draw CBV is new every time, so a witness would
  never hit either. Cost ~100-150 ns each. Inherent, left alone. The new counters split it (`nomemo_const`, `nomemo_placed`).
* **10.5 % first sight per thread per frame**: ~1.16k records per thread-frame (3.14M / (5 threads x ~540 frames)). Only a shared level
  (`VICTORY_WITNESS_SHARED=1`, off; `shared_hit`/`shared_put` = 0 live because it is opt-in) can serve those.
* **Frame rule**: a witness with a texture key was only valid in the frame it was made. `miss_frame` memo-side 632k vs
  `frame_refresh` 153k: kind-0 volatile textures cannot be refreshed, others could be touched instead of stamped again. Smaller
  than the two above but it is what made a persistent texture slot a miss once per frame.
* **Generation moves**: `stamp_memo.readdress` 3.04M (2.5M from generation moves) suggests `gens_now` moves about once a frame and
  invalidates every witness. Not proved, now counted (`world_moves` vs `scans`).

Live estimate of the distinct-record shape (used by the bench): scale = 5460 tables per frame / 2.95M tables in the run -> per frame
~55.5k slot visits, skip 15.1k, miss 25.2k, record 5.8k, refused 19.4k, indexed ~15.2k per side; per thread-frame (5 threads) visits
~11.1k, skip 3.0k, record 1.16k (the recurring distinct records), refused 3.9k, indexed 3.0k.

## 2. What changed

* **`VICTORY_WITNESS_INDEXED`** (default on, `=0` old): an indexed heap slot gets an **address-keyed** witness (digest of the slot's
  bytes mixed with its own address, plus the low 16 bits of `heap_transient::epoch()`). A hit means: same bytes, at the same
  address, same `gens_now`, same texture-key epochs/dirty marks/kind-0 free counts, same heap epoch. Every way a `note_dev` /
  `heap_owners` note can disappear bumps one of those: import retire/move (`gens_now`), texture eviction (key epoch), heap replace
  (`heap_transient::reset`, new epoch), or the slot's words changing (digest). A skip still calls `note_texture`.
* **`VICTORY_WITNESS_REFRESH`** (default on, `=0` old): a witness made in an earlier frame for a non-volatile texture record is
  answered by touching its texture (`stamp_memo_policy::refresh_keys`, the same touch the memo's `refresh_frame` does) instead of
  being a frame miss. Volatile, dirty or retired keys still miss.
* `stamp_memo_policy::peek` returns `Result<Peek, NoPeek>` (`NoMemo` / `Stale`); `refresh_frame` delegates to `refresh_keys`.
* New counters `stamp_witness.*`: `addr_skip`, `addr_record`, `refreshed`, `refresh_failed`, `miss_absent`, `miss_absent_full`
  (set was full of live witnesses), `miss_frame`, `miss_world`, `miss_holds`, `nomemo_entry`, `nomemo_const`, `nomemo_placed`,
  `refused_stale`, `refused_cas`, `world_moves`, `scans`.

Tests (`stamp_witness_addr_tests.rs`, `stamp_witness_tests.rs`, `heap_transient_tests.rs`): byte identity of slots **and**
`stamp_index::target_of` notes, per frame, on/off over a random multi-frame run with import move, retire, slot rewrite and heap
reset; moved import makes indexed witnesses miss; wrong address / wrong heap epoch never answers; texture witnesses of an earlier
frame are touched, and miss when refresh is off or the key is volatile/dirty/retired; each refusal cause is counted
(`the_causes_of_a_refusal_are_told_apart`). Mutation check: disabling the world check for address witnesses fails 2 tests.
Full `cargo nextest run -p victory-gpu`: 1593 passed, 0 failed (the two known flakes did not fire).

## 3. Bench (`bench_witness_live`, ignored, release; `list/stamp_witness_live_bench.rs`)

Shape: 5 threads, 1100 tables per thread-frame (`BENCH_TABLES`), 6..15 slots a table, 8 frames (timed from 4), 6 alternations of the
sides (median | best of ns/slot, "all" = every slot). 27 % persistent tables of 10 indexed slots (pool `BENCH_POOL`, never marked
transient); transient tables go through `table_fill::note_count`: 48 % unique run-stamped constants, the rest recurring placed
textures (30 % from a hot shared set of 600, the rest the thread's own 1200 replayed each frame). `touch` answers true. Model
limits: the bench replays persistent tables every frame, so the indexed gain assumes the live revisit rate is high (it is
unknown, see section 5); the machine was at load 5-10 from other builds, runs vary +-10 %.

Median ns/slot, all slots (skip rate in brackets):

| pool (slots) / cold | off | old (w199) | +refresh | +indexed only | new (both) |
|---|---|---|---|---|---|
| 40 (400), warm | 204 | 198 (18.8 %) | 154 (28.5 %) | 190 (40.7 %) | **147 (55.1 %)** |
| 400 (4000), warm | 190 | 217 (18.8 %) | 153 (28.5 %) | 216 (29.1 %) | **130 (51.9 %)** |
| 4000 (40k), warm | 193 | 204 (18.8 %) | 155 (28.5 %) | 227 (24.2 %) | **127 (50.4 %)** |
| 8000 (80k = live `stamp_index.slots`), warm | 218 | 235 (18.8 %) | 182 (28.5 %) | 261 (23.9 %) | **140 (50.4 %)** |
| 400, cold 4 MiB | 190 | 209 (18.8 %) | 162 (28.5 %) | 221 (29.1 %) | **132 (51.9 %)** |
| 400, cold 48 MiB (300 tables) | 212 | 243 (7.9 %) | 167 (26.1 %) | 263 (12.4 %) | **140 (49.6 %)** |

Reading: old (w199) is **slower than no witness at all** here (+4 to +15 %): 40 % of slots are looked up, missed and recorded for
nothing. Refresh alone fixes the frame misses and is a clear win. Indexed alone is a loss at large pools (the records evict each other
before the revisit: `addr` skip 0.3 % at 80k slots) -- the two together are what pays, because a persistent texture slot needs both the
address key and the frame refresh. New vs old: x0.60-0.68 warm, x0.58 at 48 MiB cold; vs witness off x0.64-0.72. The skip rate goes
18.8 % -> 50-55 % (addr 15-19 %, refreshed 14-37 %), the bench's ceiling being the 48 % unique run-stamped slots.

## 4. Expected live effect

Bench ns/slot is ~200 against ~700 ns/slot live CPU (w200: 7.6 us / 10.7 slots), so absolute bench figures do not transfer; the
ratio and the avoided work do. Per table: ~10.7 slots x (old -> new ~ -70 to -90 ns in the bench, more live where each avoided
slot is a chain of cold loads, ~1.5 us per memo hit measured in w103) means roughly **-0.8 to -2 us per table**.
Expected live `table_stamp` CPU 7.6 -> ~5.5-6.8 us per table (wall 10.1 -> ~8-9 us), i.e. 5460 tables/frame x ~1.5 us / 5 threads
= ~1.6 ms per job thread per frame of ~46. Hedges: the indexed part only pays if persistent indexed tables are revisited each
frame (live `indexed` 16.4M per 2.95M tables suggests ~5.5 per table, all of them repeat tables); if the live addr skip rate comes
back near 0 the cost is the record on first sight (~+10 % on those slots at 80k pools) and `VICTORY_WITNESS_INDEXED=0` is the answer.

## 5. Read on the next single plain load

From `counters-*.json`:

* `stamp_witness.addr_skip` / `addr_record`: indexed revisit rate (expect addr_skip >> addr_record; if not, indexed is a loss).
* `stamp_witness.refreshed` vs `refresh_failed`; `miss_frame` should be ~0 (volatile ones are still a memo-side whole stamp).
* `miss_absent`, `miss_absent_full` (set pressure: raise `VICTORY_SLOT_WITNESS_LOG2` if full is large), `miss_world`, `miss_holds`.
* `world_moves` / `scans`: how often `gens_now` moves between scans. If it is ~1 per frame, every witness dies each frame; the next
  step would be a witness world scoped per range instead of the global generation.
* `nomemo_const`, `nomemo_placed`, `nomemo_entry`, `refused_stale`, `refused_cas`: what the run-stamped refusals really are. A
  large recurring `nomemo_placed` would justify a probation-filtered witness for recurring run-stamped views.
* `t.table_stamp` with `VICTORY_STAGE_TIMERS=cpu` (compare to w200's 7.6 us per table).

A/B (one plain load per side, `--ab-live`, runtime switches, no warm): `plain` vs `VICTORY_WITNESS_INDEXED=0;VICTORY_WITNESS_REFRESH=0`,
and `plain` vs `VICTORY_WITNESS_SHARED=1` (the only thing that can serve the first-sight 10.5 %).

## w201 live (2026-12-20, single plain load; not an A/B)

9.19 fps, frame 113 ms, GPU busy 49 %, table_stamp **12.3 us/call** (w199 10.1). `addr_record` 4.35M against
`addr_skip` 1.64M: the title revisits too few indexed heap slots, so address-keyed witnesses mostly cost a record and an
eviction. `VICTORY_WITNESS_INDEXED` is now **off** (`=1` opts in). `VICTORY_WITNESS_REFRESH` stays on. Host load
13.6 -> 19.2, mode `mid`, so part of the drop is the host; the record/skip ratio is not.
