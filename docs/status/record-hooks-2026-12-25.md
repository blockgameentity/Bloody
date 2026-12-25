# record-hooks hot path (2026-12-25)

Branch: `t3/record-hooks-hot-path` (no push, no PR). Goal context: `w254` 57.0 ms/frame -> 8.5 ms/frame (`docs/status/w256-w258-2026-12-25.md`).

## What changed
All changes are **on by default** (no new env switches) and strictly preserve existing behavior:
- **Sharded counters**: replaced adjacent global `AtomicU64`s `DRAWS`, `DRAWS_EVER`, `DISPATCHES`, `INDIRECT` in `list.rs` with `Sharded` (`sharded.rs`), and sharded pure telemetry counters in `barrier_ask.rs` (16 cache-line-aligned shards).
- **Lock-free `list::reset` fast paths**: added per-list `has_uploads`, `has_value_wait`, `has_diag_event` (`AtomicBool`) on `List`, global `VALUE_WAITS_COUNT: AtomicUsize`, and `EVENTS_NONEMPTY: AtomicBool` guards in `value_wait_diag.rs` and `skin_order.rs`.
- **In-place `ListRoots` / `ListMeta` reuse on `reset`**: added `History::clear`, `ListMeta::reset`, and `roots::reset_list` (reuses `entry.meta` when `Arc::strong_count == 1`). Added `pristine: bool` to `ListRoots` (caught by randomized test!) so retained reset entries behave identically to absent entries across `flush_slow`, `publish_for`, `set_root_signature(null)`, `owed::pay_for`, `owed::set_compute_state(false)`, and `mesh::publish_with`.
- **Zero-alloc `enhanced_read`**: replaced `Vec<[u32; 4]>` with `SmallVec<[[u32; 4]; 8]>` and inline split-begin filtering, preserving `SPLIT_DROPPED` via `title_barrier::note_split_dropped`.
- **Root / view / EI micro-opts**: skipped `invalidate_tables_for` when `table_shared::enabled()`; guarded `meta.clean[w]` release store with `!entry.dirty[w]`; guarded `owed::forget` with `entry.owed != 0`; avoided empty inserts on `set_root_signature(null)` / `owed::set_compute_state(false)`; read-before-write in `list/views.rs`; skipped `memo_key` when `address == 0` in `list/ei_notes.rs`.

## Files
Inside area: `crates/victory-gpu/src/list.rs`, `list/{ei_notes,roots,value_wait_diag,views}.rs`, `list/roots/{carry,mesh,owed,set,store}.rs`, plus new `list/hook_benches.rs` and `list/hook_opt_tests.rs`. Did not touch `stamp*`, `table*`, or `defer.rs`.
Minimal external edits (4 files):
- `crates/victory-gpu/src/sharded.rs` (+19/-2: `shard_index`, `add_at`, `take`).
- `crates/victory-gpu/src/skin_order.rs` (+19/-2: `EVENTS_NONEMPTY` guard on `record`/`forget`/`take`).
- `crates/victory-vulkan/src/title_barrier.rs` (+9/-1: `note_split_dropped`).
- `crates/victory-vulkan/src/barrier_ask.rs` (sharded pure telemetry counters).

## Microbench before -> after (ns/call) and derived ms/frame
Benchmarks in `list/hook_benches.rs` (5T = 5 recording threads in parallel; `ms/frame` = delta_ns * calls/frame on a single critical thread, showing w254 counts and 8.5 ms target counts in parens where applicable):

| Hook | Before 1T | Before 5T | After 1T | After 5T | 5T delta | Derived ms/frame saved |
|---|---:|---:|---:|---:|---:|---:|
| `reset (clean)` | 64.7 | 294.2 | 43.7 | 43.5 | -85% | -0.013 (50 calls) |
| `reset (with roots)` | 189.7 | 308.9 | 108.7 | 109.4 | -65% | -0.010 (50 calls) |
| `reset (other list has wait)` | 71.2 | 657.5 | 43.4 | 43.8 | -93% | -0.031 (50 calls) |
| `ei flush (compute, clean)` | 41.3 | 46.4 | 41.1 | 41.4 | -11% | -0.006 (-0.017 @3.3k) |
| `ei flush (compute, dirty 1 cbv)` | 153.5 | 240.8 | 159.5 | 221.9 | -8% | -0.022 (-0.062 @3.3k) |
| `ei flush (graphics, dirty 1 cbv)` | 143.1 | 211.8 | 149.6 | 218.6 | ~flat | 0 |
| `execute_indirect (dispatch, clean)` | 690.9 | 3435.2 | 731.5 | 3592.0 | ext-bound | — |
| `execute_indirect (dispatch, dirty)` | 987.9 | 2975.7 | 1070.0 | 3439.8 | ext-bound | — |
| `render_targets (no device)` / `pass-open` | 12.0 / 46.2 | 10.6 / 42.3 | 10.6 / 45.7 | 11.0 / 44.5 | ~flat | 0 |
| `barrier (legacy UAV)` | 37.3 | 146.5 | 38.2 | 38.6 | -74% | -0.156 (1,450 barriers) |
| `barrier_groups (1 global)` | 55.7 | 159.9 | 54.4 | 55.2 | -65% | -0.152 (1,450 barriers) |
| `set_pipeline (compute)` | 101.1 | 782.5 | 107.2 | 857.4 | ext-bound | — |
| `viewports` / `scissors` / `stencil_ref` (same) | 41.8 / 41.4 / 15.2 | 41.9 / 42.0 / 15.3 | 48.7 / 44.2 / 16.6 | 49.5 / 45.0 / 16.3 | ~flat | 0 |
| `root_cbv (same)` | 23.0 | 55.3 | 23.9 | 24.1 | -56% | -0.110 (-0.312 @10k) |
| `root_cbv (moving)` | 23.4 | 57.7 | 24.1 | 24.2 | -58% | -0.118 (-0.335 @10k) |
| `count_draw` | 6.6 | 57.0 | 6.8 | 6.9 | -88% | -0.065 (-0.172 @3.4k) |
| `count_dispatch` | 3.3 | 28.5 | 3.4 | 3.4 | -88% | -0.010 (-0.044 @1.8k) |

Also in Batch 1: `bench_root_parts` (1T) flush `167 -> 144 ns`, `bench_bind_hook_parts` (5T) `draw_state edit` `28 -> 21 ns`, `snapshot` `49 -> 39 ns`.
Estimated total in-scope saving: **~0.36–0.44 ms/frame** at `w254` call counts, **~0.6–0.8 ms/frame** at 8.5 ms target counts (upper bound under full 5T contention).

## External blockers dominating 5T cost (not edited)
Every list-side piece now scales 1T == 5T (`ei` list pieces total 43.8 ns 5T). Remaining 5T cost sits outside `list/`:
1. `crates/victory-gpu/src/compute_hooks.rs:69` (`compute_hooks::run`): **522 ns 1T -> 2,948 ns 5T** (82% of `execute_indirect`; `w254` `dispatch.hooks` 1.15 ms + `ei.hooks` 1.27 ms).
2. `crates/victory-gpu/src/dispatch_hint.rs:128,140-146,226` (`dispatch_hint::hint`): **54 ns 1T -> 1,189 ns 5T** (22x contention: single `Mutex` `BY_HASH`, `Arc<str>` clones, 7 unsharded global `AtomicU64`s).
3. `crates/victory-gpu/src/taint.rs:133,257` (`taint::set_pipeline_facts`): **24 ns 1T -> 381 ns 5T** (16x contention on `BOOK` `Mutex`).
4. `victory-vulkan::stream::Command::{SetViewport, SetScissor, Barrier}` take `Vec` (~20 ns alloc/call in `viewports`/`scissors`).
5. `pipeline::vulkan::bind_command`: 97–130 ns 1T -> 193–197 ns 5T.

## Tests & what is not proved
- `victory-gpu` `list::`: **388 / 388 passed** (including `hook_opt_tests`: randomized `reset_list` vs `clear_list`, `VALUE_WAITS_COUNT` + reset flags, `enhanced_read` `SmallVec` vs `Vec`, 5T `Sharded::take()` exactness, root sig/constants reset).
- `victory-vulkan` `barrier_ask | title_barrier`: **65 / 65 passed**.
- **Not proved**: live frame timing, `render_targets` with a real Vulkan device (`w254`: 23.9 us/call, 0.45 ms/frame), real title thread contention pattern, and `list/roots/store.rs` `pristine` bench delta (not re-benched after adding the 1-byte bool check inside the already-locked entry).
- **One game load check**: read `perf crit job hook` rows for `list_record.{reset,other,execute_indirect,set_pipeline}` and compare against `w254-wave30-quiet/report.txt`; expect smaller `other.reset`, `other.root_argument.{lock,exclude}`, and barrier overhead, while `execute_indirect.hooks`, `dispatch.hooks`, and `set_pipeline` remain bound by the external blockers above.
