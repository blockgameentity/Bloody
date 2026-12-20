# Table stamping, round 7 (2026-12-20): why witnesses miss, and what is cheap and safe

CPU-proved only. Read from `target/loop/w219-critpath-census/counters-1-1.json` (123 s, 10.8 fps, 6,917 tables/frame).
Branch `t3/cache-table-stamp-witnesses`. Nothing here was measured live: every gain below is an estimate from the w219 counters until a
load reads the new counters (recipe at the end).

## 1. Why witnesses miss

`t.table_stamp.all` is 7.53 M scans, 67.1 s (p50 2 us, mean 9 us, p99 81 us): the tail is wall-clock waiting to run,
not code. Job-thread whole stamps are only ~8.6 s of it; the 12.6 s of `stamp_cbv` is mostly the heap-publish / heap-scan
threads. So ~55 s of the job threads' `table_stamp` is memo hits, witness checks, the scan and cold loads.

Slot visits, 75.7 M:

| bucket | visits | why |
|---|---|---|
| `indexed` | 34.2 M (45 %) | heap slots that are not transient get no witness (`VICTORY_WITNESS_INDEXED` is off since w201: `addr_record` 4.35 M against `addr_skip` 1.64 M, a net loss) |
| `miss` | 31.7 M | `miss_absent` 28.1 M, `miss_world` 3.55 M |
| `skip` | 9.84 M | |

The 31.7 M misses made 6.64 M `record`s (reuse ~1.5 skips per record) and 25.06 M `refused`:

| refusal | count | cause |
|---|---|---|
| `nomemo_placed` | 12.0 M | lean run-stamped placed buffer views (`stamp_cbv_placed`): answered from the thread's runs, **no memo entry**, so `peek` has nothing to make a witness from |
| `nomemo_const` | 6.7 M | run-stamped constant views, same |
| `nomemo_entry` | 0.87 M | kind-0 records the memo does not hold on this thread |
| `refused_stale` | 5.47 M | memo entry exists but is not usable (now split, below) |

### The two cheap-looking options, and why neither is worth doing

1. **A witness made from the whole-stamp result (run-stamped views).** A witness skips a slot whose 32 bytes were already
   stamped. For the per-draw constant view the bytes are new every time (a different CBV address per draw), so no witness
   ever hits it. For run-stamped placed views the lean stamp already costs 100-150 ns warm
   (`cbv_fast.placed_run_hit` 15.85 M, `run_hit` 9.15 M); a witness lookup is a cold dependent load of the same order, plus a
   second-way eviction. Reuse per record in the memo-made case is only ~1.5, so a witness for these views would pay its
   record (digest, 64-byte line, eviction) about as often as it saves a stamp. Equivalence is fine (the coarse
   `UNINDEXED` note is keyed by the target's 4 KiB granule, not by the slot, so a skip in another slot owes no new note); the
   gain is not there. **Not built.** `VICTORY_WITNESS_RUN_PROBE=1` (new, off, diagnostic) counts first and repeated sights of
   the same 32 bytes per frame per thread (`run_seen`, `run_repeat`): if `run_repeat` is not a large share of
   `nomemo_const + nomemo_placed` live, the witness can never pay.
2. **A constant witness keyed by bytes plus generation.** Same argument; plus a constant view's bytes are the *address and
   size* of a buffer range, whose device address depends on the import tables (`gens_now`, 50,432 world moves a run), so
   the generation would invalidate it about as often as it is reused. **Not built.**

### The real limits

- **45 % indexed visits.** Hypothesis (consistent with the numbers, not proven): tables the title's fill hook never announced.
  `table_fill.absent` is 3.36 M calls and `table_shared.slot_no_digests` is 4.14 M of 4.96 M `miss_content`: digests are kept only when
  `fill_gen_at(table)` is `Some`. Only an announced table's slots are marked transient (`heap_transient::mark` is called from
  `table_fill::note_count`), so the slots of an unannounced table that lies inside the heap range stay indexed heap slots with
  no witness. `VICTORY_WITNESS_CENSUS=1` (new, off) counts `fill_tables`, `nofill_tables` and `nofill_indexed`: if
  `nofill_indexed` is most of `indexed`, the lever is the fill hook's coverage, not the witness.
- **World moves.** `gens_now()` moves 50,432 times in a run (~410/s). Each move makes every witness and memo entry of a thread
  a miss or readdress once (`miss_world` 3.55 M, `readdress` 7.79 M). A range-scoped retire generation (a retire of one import
  invalidating only entries whose range it touches) could remove most of that (est. ~6 % of `table_stamp`). **Not done:** the
  tile and mirror retire paths are GPU-hang-sensitive (a stale address is a driver fault, Xid 31) and cannot be proved without a
  device. It is the biggest remaining structural item.
- **`refused_stale` 5.47 M** is most likely memo entries with `gens == u64::MAX` (tile-window or uncovered addresses): the same
  population as `readdress_unfixed`. Now split (`stale_frame`, `stale_unfixed`, `stale_world`, `stale_other`; the sum is
  `refused_stale`) so a load names it.

## 2. `readdress_unfixed` 1.99 M, `unfixed_tile` 1.94 M

A tile-backed answer already is cacheable under the tile-map generation (`Tile{generation, mirrors}`,
`stamp_memo_address.rs`), but the proof is short-lived: `tile_reuse` 2.37 M against `tile_proved` 2.02 M, because ~12 tile-map
publishes a frame each bump `TILES_GEN` twice, expiring every proof, and each expired hit then asks the whole resolve chain again
(`stamp_device_address`, `stamped_len`, `settle`).

**New: `VICTORY_STAMP_MEMO_TILE_REVALIDATE` (default on, `=0` = old).** An expired proof is renewed from the tile map alone
(`address::revalidate`), only when every ingredient of the original proof still holds:

- the entry holds a proof (`tile` is `Some`) and the view is whole (`size == full`, the extent the proof covered);
- the mirror/import tables generation is unchanged since the proof (`Tile.mirrors`), and the tile generation is even before and
  after the lookup (`Tile::begin`, `current`);
- `vram_tiles::device_address_for(target, full)` still answers exactly the entry's `dev` (contiguous coverage of the whole extent).

Then the entry's proof is replaced by the current one and `dev` is reused; `settle`'s room clamp is skipped because the proof's
own condition (`size == full`, the tile covering all of it) already implies it, as for a fresh proof. `placement::note_stamp`
and the observe path (`coherent::observing`) are unchanged: the revalidation lives in the dev branch of `hit()`, and the
observing case never reaches a witness or proof in the first place. It skips the promotion request the old resolve issued
(`stamp_device_address` -> `request_promote`): a view already in a tile needs none, and requests are idempotent and ring-deduplicated.
Counter: `stamp_memo.tile_revalidated`; expect `readdress_unfixed` / `unfixed_tile` to fall by about that much.
Estimate: 1-2 % of `table_stamp`. Risk: moderate-low; this is the same trust as the proof, re-asked more often.
Proof status: guard tests only (a unit test has no tile map: `a_tile_proof_is_never_renewed_without_a_tile_map`); the positive path
needs a device and is **unproven live**.

## 3. `owed_tables` (1.62 M deferred, 1.62 M forgotten, 0 paid): not overhead, it is the saving

`list/roots/owed.rs` defers the stamp of a table set under a *dead compute bind* (a null pipeline whose dispatches are dropped) and
stamps it only if a live bind later reads it. `paid` 0 and `forgotten` = `deferred` mean: every deferred table's dispatch
was dropped and the table was set again or cleared before any live dispatch read it. That is the model working exactly: ~17.7 % of
table sets (~14 s of stamping) skipped for dispatches that never ran. The only cost is two shared relaxed atomics per deferred
table (3.2 M adds on one line from five threads). Now batched per thread and added every 256 (`bump`, `counts()` includes the local part;
the total is exact when threads flush, off by < 256 per thread otherwise). Bench, debug build, ns per counted table:

| threads | shared atomic | batched |
|---|---|---|
| 1 | 5.0 | 0.6-0.8 |
| 5 | 10.5 | 0.2 |

At 3.2 M adds that is ~0.03-0.15 s over the 123 s run: real but tiny.

**Do not extend `owed` to graphics.** `pipeline/inject.rs::bind_in_at_submission` replaces a recorded graphics null bind with a live
pipeline at submission, so a draw recorded under a dead bind can still run and read unstamped tables. The other graphics rebind
paths (`rebind_in_force`, topology rebinds, `waiting` binds) do the same. A compute dispatch is dropped at record time and
never revived; a graphics draw is not.

## 4. Changes (all runtime switches, no warm needed)

| switch | default | what |
|---|---|---|
| `VICTORY_STAMP_MEMO_TILE_REVALIDATE` | on (`=0` old) | renew an expired tile proof from the tile map alone |
| `VICTORY_WITNESS_RUN_PROBE` | off | probe: repeat rate of run-stamped views (`run_seen`, `run_repeat`) |
| `VICTORY_WITNESS_CENSUS` | off | probe: fill-hook coverage (`fill_tables`, `nofill_tables`, `nofill_indexed`) |
| (counters only) | on | `stamp_witness.stale_{frame,unfixed,world,other}`, `stamp_memo.tile_revalidated`, batched `owed_tables.*` |

## 5. Tests and bench

- `peek_names_why_a_memo_entry_is_not_usable` (`stamp_memo_stale_tests.rs`): no entry, older world generation, unfixed entry each name
  their cause.
- `a_tile_proof_is_never_renewed_without_a_tile_map`: with no tile map, `revalidate` never renews.
- `batched_counters_total_exactly`: four threads, totals exact after flush.
- `probe::tests::a_repeat_is_seen_in_its_frame_only`.
- The existing equivalence tests (`stamp_witness_tests`, `stamp_memo` readdress/tile tests, the `owed` same-stamped-set-on/off
  property test) pass unchanged: the whole `victory-gpu` suite is 1695 passed. `ei_phase::...stall` can flake when the suite runs
  parallel under load (timing).
- Bench: `bench_owed_counters` (above). The slot-visit path (`bench_witness_live`, w199 shape, 5 threads) was rerun after the change to
  show the witness path did not regress (see below). No CPU bench can show the tile revalidation (it needs a tile map).

## 6. Live read and A/B

```
scripts/gpu ./target/release/victory-soak ... --out target/loop/w2xx   # plain
VICTORY_WITNESS_RUN_PROBE=1 VICTORY_WITNESS_CENSUS=1                    # probes, runtime only
--ab-live 'plain,VICTORY_STAMP_MEMO_TILE_REVALIDATE=0'                  # no warm needed, runtime switch
```

Read in `counters-*.json`: `stamp_witness.stale_*` (sum = `refused_stale`; `stale_unfixed` confirms the tile-window population),
`stamp_witness.run_repeat / (run_seen + run_repeat)`, `stamp_witness.nofill_indexed / indexed`, `stamp_memo.tile_revalidated`
against `readdress_unfixed`, `owed_tables.*` totals.

Next, in order of value: (1) the range-scoped retire generation (biggest, ~6 %, needs a design that keeps the hang-sensitive paths
conservative); (2) whatever `nofill_indexed` says about the fill hook's coverage (a table the hook never sees cannot be marked
transient or digested); (3) only if `run_repeat` is a large share, a witness for run-stamped views.

## 7. Bench result: `bench_witness_live` (release, 5 threads, w199 shape, cold 4 MiB), run on this branch

ns/slot, "all" classes, median, witness off -> current (`new`) default: persistent pool 40 tables 175 -> 128; 400 tables 208 -> 133;
4,000 tables 214 -> 135; 8,000 tables 220 -> 133 (skip 50-55 %, refused `nomemo_placed` ~160-196 k per run, `stale` 0 in this
shape: it has no world moves, no tile windows). The witness path did not regress from this round's counter and probe edits
(the earlier docs read the same x1.4-1.65 for this bench). This bench cannot show the tile revalidation, the stale
causes (they need world moves and tile-window records) or the owed counters; those are the live reads in section 6. 1 thread and warm
variants were not rerun (`BENCH_COLD_MIB=0`, 1 thread): the changed code is off the hot path except one `OnceLock` load on the
refused path.
