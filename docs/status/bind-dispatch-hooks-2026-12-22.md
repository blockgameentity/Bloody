# Bind, dispatch and "other" hooks on the title's job threads (2026-12-22)

CPU only: nothing here ran on a GPU or in the game. Data: `target/loop/w232-pcf-quarantine` (critical path per frame:
`set_pipeline` 3.6 ms, `dispatch` 3.9 ms, `other` 4.2 ms).

## What "other" is

`list_record.other` is every hook that records under `FAM_RECORD_OTHER`: `Reset`, `IASetVertexBuffers`,
`IASetIndexBuffer`, `IASetPrimitiveTopology`, `OMSetRenderTargets`, root constants and root arguments. The recorder
stores the family only, and the w232 folded profiles are stack scans with impossible chains (`blend_factor;topology`),
so **w232 gives no split of those 4.2 ms by hook**; a recording made with the families below does.
`OMSetBlendFactor` records under no family at all (it is counted as title code).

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

- `set_pipeline`'s allocation per graphics bind: measured in the second pass below, and left.
- `dispatch`: what is left in this area is `dispatch_hint`'s two global locks (about 0.1 ms, under the bar). The rest
  of the hook is the compute chain cut on 2026-12-21 (still not measured live) and root publishing.
- Vertex/index binds look up `resource::MIRRORS` (a shared `RwLock`): not measured.

# Second pass: the next recording names what is inside the hooks

## What the recorder writes now

One family a hook and one a part (`victory-core/src/critpath/event.rs`, `OWN_FAMILIES`); cuts by `record_part`.

- `other` is split by method: `reset`, `vertex_buffers`, `index_buffer`, `root_constants`, `root_argument`,
  `render_targets`, `topology`.
- `set_pipeline.books` (shader list, skip/vignette check, bind notes, per-pipeline books), `.key` (the pipeline's
  command), `.state` (list draw state), `.alloc` (the write-mask slice), `.delta` (dynamic state), `.roots` (root-table
  publish), `(rest)` (stream push and everything between).
- `dispatch.hooks` (devmem, taint, census, skin), `.roots`, `.hint`, `(rest)` (record, image dump).

A part's time is taken out of the hook's, and both are written over the hook's own interval, so the walk charges a
hook the same total as before. Stage spans and lock waits inside a part stay their own rows (`table_stamp` under
`.roots`). `perf crit` and `victory-soak --critpath DIR` print `job hook list_record.<hook> ms (calls, us each)` and
one `job hook   <name>` row a part; the headline keeps one term a hook. The file format did not change: w232's
recording parses and gives the hook rows, without parts.

## Cost

Release, load ~24, `cargo bench -p victory-core --bench critpath`:

| | recorder off | on |
|---|---|---|
| hook guard | 2.9 ns | 30 ns |
| hook guard + 4 parts | 7.2 ns | 101 ns (about 18 ns a part) |
| ring push (the event itself, 64 B) | - | 4.7 ns |

- Time added while on: about 23k cuts a frame (w232 counts) x 18 ns = 0.4 ms of thread time over five threads, about
  0.1 ms on the path. The guards were there before.
- Events are one a family a burst, not one a call. w232's steady window has 7,511 events/frame over all threads (455 a
  job thread). The new families add **at most 5,800 a frame** (every family active in every burst), so at most ~1,650 a
  job thread.
- The ring holds 16k events a thread and is now drained every 200 ms (was 500), so 80k events/s a thread. w232 lost
  393k events, none on a `guest-23..27` thread (313k on `guest-20`). The file grows at most 1.8x (763 MB there; the cap
  is 3 GiB).

## The allocation in `set_pipeline`

`d.writes = writes_of(pipeline).into()` is the one allocation a graphics bind makes. Five-thread bench, release: a new
slice each bind 55.2 ns, the list's slice kept when equal 29.4 ns (one thread: 54.4 -> 29.8). **25 ns a bind**, times at
most 2,928 binds a frame = 0.07 ms of thread time, about 0.03 ms on the path. **Under the 0.3 ms bar: left as it is.**
(The test binary allocates with glibc, the game with mimalloc; several times the figure would still be under.) The
`.alloc` row of the next load gives the live figure.

The same run is a third reading of the first pass's table: at this load five threads show draw state `edit` 29 -> 29 ns
and `snapshot` 62 -> 61 ns. The shards' gain depends on how much the job threads overlap, and only a live A/B says.

## The next load

In the main checkout, after the merge. This branch changes no translator source, but `main` since `e367afcc`
(`VICTORY_BUILT_STRIDE`, `VICTORY_LITERAL_MASK`, on and keyed) needs a warm, so the load warms first:

    scripts/shell cargo build --release -p victory -p victory-harness
    scripts/load --warm w-hooks
    target/release/victory-soak --critpath target/loop/w-hooks | rg 'job hook'

`scripts/load` records the critical path by default, and `target/loop/w-hooks/report.txt` holds the same rows.

## Proof

- `victory-core`: a hook's parts and what is left add up to its time, stage spans excluded; a cut outside a hook writes
  nothing; a hook inside a hook leaves the outer parts alone; every hook family has its own burst slot.
- `victory-gpu` `each_recording_hook_and_each_part_writes_its_own_family`: the hooks, run with the recorder on, write
  each of the names above (not `render_targets`, which would open a Vulkan device).
- `victory-harness`: the rows from a made-up frame, and from one without parts.
- Not proved: any live number, and that a game run's event volume stays inside the bound above.

## Test runs of the second pass (`main` at the merge of `bcc48281`, debug, no Vulkan device, load 30-38)

`cargo nextest run -p victory-core -p victory-harness -p victory-gpu --no-fail-fast`: 2391 passed, 3 failed, 70 skipped.
The three assert CPU or elapsed time of a spin or a child: `critpath::tests::an_exact_span_carries_the_cpu_it_ran…`,
`critpath::tests_hle::a_wait_leaves_a_checkpoint_pair…` (both passed in two earlier runs of this code),
`run::grace_tests::a_child_that_handles_sigterm…` (not touched). The known `xqueue` width test failed in the run before
and passed in this one.
