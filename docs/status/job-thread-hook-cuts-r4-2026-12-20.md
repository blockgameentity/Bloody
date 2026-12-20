# Job-thread hook cuts, round 4 (2026-12-20, CPU-proved only)

Source run: `target/loop/w207-critpath-pdefer` (12.2 fps, frame 81.2 ms, GPU 51 ms, busy 63 %; present defer on).
Critical path 82.3 ms/frame: job hooks 33.6 ms (`table_stamp` 15.4, `list_record.execute_indirect` 6.3,
`list_record.other` 4.6, `set_pipeline` 3.5, `dispatch` 2.7). Rounds 1-3 (taint book, constants mutex, shape/entry caches,
walk handoff, probe memo, tex-prep filter) are not repeated.

**Honest result first: this round cuts an expected 3-5 ms/frame on the path, not the 10 ms asked for.** The cheap per-call
costs of the hook families were already taken in rounds 1-3; what is left per call is the walk and the stamps themselves.
The one structural cut (owed tables) removes a share of `table_stamp` that I can bound only from counters (30 % of
dispatches are dead), not measure; the live number decides. What each cut is worth and what to read next is at the end.

## Counts and per-call costs (w207, whole run, recorder on)

`victory-soak --critpath` on a scratchpad copy of the w207 trace, summed per family (calls are per world frame over all
job threads, ~620 world frames in the run; per-call is the recorder's busy ns, so it includes the recorder's own ~100 ns).

| hook family | calls / world frame | ns / call | thread-ms / frame | on the path (ms) |
|---|---|---|---|---|
| `table_stamp` (a table the title filled) | 5,700 | 11,643 (p50 2,000, p99 81,000) | 66 | 15.4 |
| `list_record.execute_indirect` | ~2,900 | 6,282 | 18 | 6.3 |
| `list_record.dispatch` | ~1,570 | 8,849 | 14 | 2.7 |
| `list_record.set_pipeline` | ~2,680 (guest-19: 14.4 us) | 5,474 | 14.7 | 3.5 |
| `list_record.other` (root setters, constants, ...) | ~15,600 (guest-19: 4.9 us) | 1,760 | 27 | 4.6 |
| `list_record.draw*` | ~666 | 2,694 | 1.8 | - |

Counters of the same run: `indirect.mesh` 961k calls, `indirect.dispatch` 660k, draw 154k, indexed 35k;
`taint.dropped_dispatches` = `taint.dropped_by_policy` **491k of ~1.6M dispatches (30 %)**; `table_shared` hit 1.58M,
`fill_hit` 274k, `miss_new` 1.35M, `miss_content` 2.17M (= the 3.54M `table_stamp` calls); `table_slots` digests useful for
~1 % of tables (`slot_tables` 33.5k); `stamp_witness` skip 9.9M / miss 16.2M; `stamp_memo.hit` 10.7M (91 % `unwritten`).
A table is ~9.8 slot visits: 3.6 run-stamped CBVs, 2.4 indexed, 2.8 witness skips, 1.0 witness record.

### Where a table's time goes (new benches, release, quiet machine)

`bench_table_fixed` (refilled tables, 1 new CBV + copies of stamped heap records, through `table_shared::ensure`):
1 slot 1,061 ns/table, 4 slots 1,520, 12 slots 2,203 warm; 1,939 / 2,487 / 3,228 with 4 MiB of cold memory between tables.
So ~100 ns/slot and ~1.0 us (warm) / 1.7 us (cold) per table regardless of slots; the live cost is ~4x the bench (cold dependent
loads of memo/witness/entry lines; `VICTORY_STAGE_TIMERS=cpu` w200: 7.6 us CPU/table).
`bench_table_pieces` (ns per call, warm): `fill_gen_at` 3.6, `count_at` 2.8, `write_gen_for` 2.0, **`max_slots_at` (a
`readable_end`) 427**, xxh3 of 12 slots 21, `table_slots::digests` 25 (+put+take 54), `table_store::get_with_fill` 24,
`counters::time(TableStamp)` 58 (two `Instant::now` = 28), `meaning_untouched` 0.5, `Scan::begin` 5. Nothing there but
`readable_end` is large, and it is 5 % of a table live (2.25M calls, 0.32 s of guest-23's 6.59 s `table_stamp`).
`guest-23`: 85 % of `table_stamp` is scan/bookkeeping, not whole stamps (whole stamp 0.59 s, `stamp_cbv` 0.09 s of 6.59 s).

Existing benches re-run: `bench_hook_and_hint` 10.7 us per dispatch with the walk handed off, the taint walk ~55 ns/slot
dominates a dispatch; `bench_root_pieces` import hit 299 ns, `device_address_of` 428, `write_parameters` 225.

## What was cut

### Cut 1: owed tables (`VICTORY_OWED_TABLES`, default on, `=0` = stamp at every set; runtime, no warm)

`list/roots/owed.rs` (+ `store.rs`, `roots.rs`), tests `owed_tests.rs`, bench `bench_owed_tables` (in `table_fixed_bench.rs`).

* **Finding.** 30 % of the run's dispatches are of pipelines that bind nothing (policy skips with ray tracing off, 491k, plus
  compiles still pending): the stream gets `Command::unbind(compute)`, the dispatch is refused at recording, and **no GPU
  command reads the tables the title set for it**. Each of those tables still took the whole `table_stamp`.
* **Cut.** A list entry knows whether its compute bind point is dead (`set_compute_state(list, command.is_none())` from both
  compute `set_pipeline` paths). A compute table set under a dead bind point (shared-table path only) is *owed*: its slot's bit
  goes in `ListRoots::owed` and nothing is stamped. The flush before a dispatch (`flush_if_dirty(compute)`, called by `Dispatch`
  and the indirect dispatch) stamps every owed slot that still names a table, in slot order, once the bind point is live
  (`take_due`). A pipeline bind's own publish does not pay (`flush_inner(.., pay=false)`): the title sets its tables after the
  bind, so paying there stamped the previous dispatch's stale tables (the first version of this did, and the bench showed no gain).
  Setting a slot again, `SetComputeRootSignature` with a new signature, `clear_kind` and a list reset drop the debt.
  Graphics tables are untouched (a graphics `none` bind can still be filled in at submission, `bind_in_at_submission`).
* **Why it is safe.** A recorded stream's compute bind in force at a dispatch is the last bind command: a dead one is an
  unbind and the dispatch never executes, a live one came from `set_pipeline` with a command, and every dispatch flushes the
  roots first, so every table it can name is stamped before it is recorded. What a dropped dispatch's hooks read
  (`taint::on_dispatch`, `dispatch_hint`, `dispatch_access`) comes from `descriptor::record_at/view`, i.e. the title's
  `[tag, index, generation]` words, not from the stamp words. The commands pushed are unchanged (hints, sets, the refused
  dispatch).
* **Proof (CPU).** `owed_tests`: dead set -> nothing stamped; a bind does not pay; the flush pays in slot order; a re-set slot,
  a signature change, a non-table root, graphics tables and the switch off behave as stated; and a 300-recording random
  property test (60 ops: table sets, plain sets, dead/live binds, signature changes, dispatches) that, with the switch on and
  off, checks at every live dispatch that every table the roots name has been stamped, that the switch-on run only stamps
  tables the switch-off run stamps too, and never more of them.
* **Bench** (`bench_owed_tables`, release, best of 10 alternating rounds, 3 root tables of 12 slots per dispatch, 3 in 10
  dispatches dead, the cost of bind state + sets + flush per dispatch): quiet machine 6,271 -> 4,388 ns/dispatch (-30 %);
  best-of-10 under load 30-50 (other agents' builds): 10,812 -> 7,301 warm, 9,856 -> 8,900 with 4 MiB cold between
  dispatches. The load makes absolute numbers useless (the same code ran 6.3-19 us); the ratio matches the dead share.
* **Expected on the path.** `table_stamp` is 15.4 ms on the path. Compute tables are the larger part of those stamps (2.6k
  of ~7k dispatches+draws a frame record roots), 30 % of them are owed: **-1.5 to -4.6 ms, central ~2.8 ms.** It scales with
  how many tables a dead dispatch sets (RT resolve kernels set several). Counters to read: `owed_tables.deferred` (stamps
  skipped), `owed_tables.paid` (a later live dispatch needed them), `owed_tables.forgotten` (slot set again/cleared first:
  what the old path stamped for nothing); `table_stamp.count` per frame should fall by about `deferred - paid`.

### Cut 2: bind facts (`VICTORY_BIND_FACTS`, default on, `=0` = ask as before; runtime, no warm)

`pipeline/bind_facts.rs`, `pipeline/compute_slot.rs`, `list/compute_bind.rs`; `taint::set_pipeline_facts`,
`dispatch_hint::{bind_parts, set_bound}`.

A compute `SetPipelineState` copied the hash into a `String` five times, took the `MADE`, `taint::accumulates`,
`dispatch_hint::CLASSES` maps' locks, ran `skipped_among` (name-table lookups building a `String`) three times, ran
`effective_shaders` and the pixel/vertex-only `screen::note_bind`/`settled_movie` scans. All of it is a function of the
container: it is read once per `Pipeline` object (`OnceLock`, one load per bind): the shared `Arc<str>` hash (the book of the
taint and of `dispatch_hint` now hold it instead of a `String` each), the `MADE` slot, `dispatch_hint`'s class/program, the
`accumulates` answer (lazily) and `skipped`/`skip_reason` **per ray-tracing gate value** (the only gate a compute skip depends
on that can change at run time; the facts are only used once the name table has loaded, otherwise a bind asks as before).
A bind whose pipeline is not made yet (`SlotHandle::made() == None`) takes the old `bind_command` (starts the compile exactly as
before). A pipeline with a mesh/pixel/vertex stage has no facts.
`pipeline::bound` (first-bind logging) now loads before it swaps: the swap wrote the pipeline's shared line on every bind from
every thread.
* **Proof (CPU).** `taint` tests (`a_bind_from_facts_files_what_a_plain_bind_files`: book state `dropped`/`clears`/`bound_name`
  for ready/pending/policy; accumulating program does not clear), `bind_facts` tests (hash, the skip answer equals
  `is_skipped`/`skip_reason` under both ray-tracing gates, a pixel/mesh stage has none, a hint filed from the parts equals the hint
  of a plain bind).
* **Bench** (`bench_compute_bind`, the real `set_pipeline` extern, 400 pipelines, lists of their own, alternating facts off/on
  6x; pipelines not made (no device), so the live ready path's `ensure_published`/sets cost is not in it and is equal in both):
  1 thread 704 -> 478 ns/bind (-226), 5 threads 1,610 -> 1,063 ns (-547; the global maps' contention is the difference).
* **Expected on the path.** ~2,680 binds/frame x 0.23-0.55 us = 0.6-1.5 thread-ms; `set_pipeline` is 24 % of its thread time on
  the path: **-0.3 ms.** (The live 5.5 us per bind is mostly what the bench cannot reach: the ready path's `ensure_published`
  publish and the sets command.)

### Cut 3 (small): `root_kinds::note`

A load before the `fetch_or`/`fetch_and`: the word is one line all job threads write on every root setter (~15k/frame), and
almost every set leaves its bit unchanged. Same state. **~0.1-0.3 ms**, unmeasured (no per-line bench on a loaded machine).

## Not done, and why

* **Skipping slots no draw reads (`bound_slots`)**: `bound_slots` names texture heap slots, not root-table slots; and a table
  is stamped when the title *sets* it, before the pipeline of the dispatch that reads it is necessarily known. The owed-table cut
  is the sound form of it (dead pipelines only).
* **Stamping once per distinct table per frame across threads**: already true. `miss_new`/`miss_content` are tables with new
  content (the per-draw CBV record differs every time); `table_shared` hits are the repeats.
* **Walk/flush of a dead dispatch** (`taint::on_dispatch` ~55 ns/slot, `device_words` ~300 ns/root address, a ring slice and a
  sets command nobody reads): the taint walk is needed (a dropped dispatch taints what it should have written); the publish is
  not read by the GPU, but the stream's shape (sets + hint + refused dispatch, `dispatches`/`dispatched` counters, `first_refused`)
  is what other code reads, so eliding it needs its own proof. Worth ~1 ms on the path (790 dead dispatches/frame x ~3 us
  of `device_words`/ring/carry, x 24 %...), next candidate.
* **Per-dispatch `count_draw`/`count_dispatch`/`saw_pipeline` RMWs** on shared lines (2-3 per hook): sharding them is mechanical
  and worth ~0.1 ms each; left.
* **`readable_end` per table** (~0.5 us live of ~10): a thread-local last-interval cache needs an epoch that every hole/unmap
  bumps; not found in time.
* **EI mesh/dispatch preamble** (`signature::layout`, two `device_span_for`, `vram_tiles::keep_whole`, four `written::note`
  thread-local hash sets): each is already memoised per thread; no unmeasured fat found by reading.

## Verification

* `CARGO_BUILD_JOBS=8 nice -n 19 scripts/shell cargo nextest run -p victory-gpu`: 1607 passed, 47 skipped (the two known flakes did not fire).
* Not run: anything on the GPU or the title.

## Read next (critpath / counters of the next live run)

1. `owed_tables.{deferred,paid,forgotten}` in `counters-*.json`: `deferred` should be ~1/3 of compute table sets; `paid`
   small. If `paid` ~ `deferred`, dead binds are followed by dispatches that read the same tables and nothing is saved.
2. `list_record.table_stamp` calls/frame and its busy ms/frame on the path (`victory-soak --critpath DIR`): expect 5,700 ->
   ~4,500 calls/frame; `t.table_stamp.guest-2x.count`.
3. `list_record.set_pipeline` ms/frame (3.5 before) and its p50 per call (5.5 us before).
4. `table_shared.miss_new`/`miss_content` (3.54M before): fall by `deferred - paid`.
5. To size the dead-dispatch publish (not done): count `flush_inner` publishes whose bind is dead and
   `device_words` ns for them (needs a counter next to `taint.dropped_dispatches`).
