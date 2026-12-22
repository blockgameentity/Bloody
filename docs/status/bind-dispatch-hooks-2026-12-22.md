# Bind, dispatch and "other" hooks on the title's job threads (2026-12-22)

CPU only: nothing here ran on a GPU or in the game. Data: `target/loop/w232-pcf-quarantine` (critical path per frame:
`set_pipeline` 3.6 ms, `dispatch` 3.9 ms, `other` 4.2 ms).

## What "other" is

`list_record.other` is every hook that records under `FAM_RECORD_OTHER`: `Reset`, `IASetVertexBuffers`,
`IASetIndexBuffer`, `IASetPrimitiveTopology`, `OMSetRenderTargets`, root constants and root arguments. The recorder
stores the family only, and the w232 folded profiles are stack scans with impossible chains (`blend_factor;topology`),
so **w232 gives no split of those 4.2 ms by hook**. `OMSetBlendFactor` records under no family at all.

## Cuts

Both are runtime switches (no translator source changed, no warm), default on, `=0` old.

| switch | what was repeated | cut |
|---|---|---|
| `VICTORY_DRAW_STATE_SHARDS` | one process-wide `Mutex<HashMap>` held for every list's draw state: a graphics bind takes it five times, every vertex/index/topology/blend change one or more. And every list shared the two empty `Arc`s of `Draw::default()`, so each `snapshot` wrote a refcount line all threads write | 64 shards on separate lines, a list's own empty `Arc`s |
| `VICTORY_MESH_FALLBACK_MEMO` | `std::env::var("VICTORY_MESH_FALLBACK")` on every compute bind and mesh draw (std's env lock and a scan of the environment) | read once |

## Bench: five threads, thread CPU ns per call, old -> new

Two runs on a loaded machine (load 70-120). They disagree, and both are here.

| call | run A | run B (committed code) |
|---|---|---|
| draw state `edit` | 304 -> 22 | 29 -> 23 |
| draw state `snapshot` | 608 -> 71 | 102 -> 47 |
| `set_pipeline` vertex+pixel | 4457 -> 2435 | 2195 -> 1983 |
| `set_pipeline` mesh+pixel | 5323 -> 2627 | 1798 -> 1906 |
| topology flip | 3961 -> 1758 | 1216 -> 1300 |
| blend factor flip | 2744 -> 792 | 743 -> 725 |
| `mesh_fallback::enabled` | - | 200 -> 1 |

The reading: the lock costs when the five threads run at the same time, as in run A, and little when the loaded machine
hardly overlaps them, as in run B. One thread alone pays nothing either way (old and new within noise in both runs).
Run A's "new" side also had the two cuts since removed (below), which measured nothing by themselves.

## Expected gain (not measured in a run)

- Shards: **0 to 0.5 ms/frame** of the critical path; my guess is 0.2-0.5. A live frame takes the lock some 8-9k times
  over five threads (call counts from `w207`); if most of those find the line on another core (~100 ns), that is
  1-2 thread-ms, about a quarter of it on the path. How much the job threads overlap in draw state is not known.
- Fallback memo: **0.1-0.2 ms/frame** (some 3.4k asks a frame, 140-250 ns each). Alone this is under the 0.3 ms bar;
  it is kept because it is ten lines and it lets the test below forbid environment reads on these paths.

## Tried and removed

- A per-thread memo of the dynamic-state block for mesh pipelines: `delta` with nothing changed took 316 ns without it
  and 317 ns with it on one thread. Building the block is not the cost.
- A thread-local front for the "vertex input logged once" set (a global lock and a `String` per vertex-pipeline
  `delta`): under 0.1 ms by call count, nothing on one thread.

## Proof

- `list::compute_bind::bind_hooks_tests`: eight random sequences of 600 hooks over four lists record the same
  streams and draw state with both switches off and on.
- `list::compute_bind::hook_env_probe`: the test binary's own `getenv` shows no environment read in warm recording
  hooks. (`VICTORY_LOOP_LIMIT_COUNT`, read three times per graphics `set_pipeline` in w232, is cached on `main` since
  `t3/defer-command-list-work`.)
- Bench: `cargo nextest run -p victory-gpu --release bench_bind_hook_parts --run-ignored only --no-capture`
  (thread CPU time, best of 6, old and new in turn).

## Test runs (`main` at the merge `b43156ef`, no Vulkan device)

- `cargo nextest run -p victory-gpu` (debug): 1808 passed, 3 failed, 67 skipped. The three are wall-clock tests
  (`fence::…wakes_in_microseconds…`, `ei_phase::…counted_as_a_stall`, `xqueue::label_join_tests::width::a_32_bit_write…`)
  at load ~60; run again alone with `-j 1`, all three pass.
- The same with `--release`: 1809 passed, 2 failed: the `ei_phase` one, and
  `list::free_hooks::tests::every_replaced_slot_holds_the_original_it_stands_for`, which compares function addresses
  and passes in debug (it fails only in release; not touched here).

## Not proved

Any live number. That the game's job threads contend the draw-state lock as much as the estimate assumes.

To prove it, two loads of one binary, then compare `perf crit job hook list_record.set_pipeline` / `.other`:

    scripts/load w-bind VICTORY_CRIT_PATH=1
    scripts/load w-bind-old VICTORY_CRIT_PATH=1 VICTORY_DRAW_STATE_SHARDS=0 VICTORY_MESH_FALLBACK_MEMO=0

## Seen and left

- `list.rs` `set_pipeline`: `d.writes = writes_of(pipeline).into()` allocates an `Arc<[u8]>` on every graphics bind,
  and `ensure_published` follows it. Both are in files other branches own.
- `dispatch`: what is left in this area is `dispatch_hint`'s two global locks (about 0.1 ms, under the bar). The rest
  of the hook is the compute chain cut on 2026-12-21 (still not measured live) and root publishing.
- Vertex/index binds look up `resource::MIRRORS` (a shared `RwLock`): not measured.
