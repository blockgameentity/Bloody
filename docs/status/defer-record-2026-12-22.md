# Thin command-list recording (2026-12-22)

CPU-proved only. No game load, no GPU run, no warm (runtime switch only).
Switch: `VICTORY_DEFER_RECORD=1`, **off by default**. `VICTORY_DEFER_WORKERS` (default 4 on >= 16 CPUs, 2 on 8..15,
0 = feature off below 8).

## What it does

A title job thread appends a by-value record (`list/defer.rs`, `Op`) to the list's queue and returns. `rec-defer-N`
workers run the same functions, in call order, later. `Close`, `Reset`, `Release`, every call that is not deferred and
every reader of the recording (`vulkan(this)`) first run what is left, on the calling thread. The submit thread gets no
new work: a closed list is finished. A list stays on one worker; workers are unpinned from the title's P-core mask.

It is switched off when a diagnostic reads memory at the call: frame dump, image dump, frame capture, args log,
texture trace, descriptor trace, `VICTORY_STAMP_VERIFY`.

## What must be read at the call, and what can wait

| work | when | how |
|---|---|---|
| root constants (words), vertex and index views, viewports, scissor, blend factor | call | copied into the record |
| legacy barrier array; enhanced barrier groups and their arrays (also the depth-twin list) | call | copied / parsed at the call |
| `barrier_ask` counters | call | counted once, at the call |
| render targets, clear RTV/DSV, copies, `SetDescriptorHeaps` | call | not deferred (CPU descriptors may be rewritten right after) |
| value writes and waits, queries, `Reset`, `Close` | call | not deferred; they drain first |
| pipeline lookup, hazard, taint, placement, census, page notes, root-slice publish, stream append | can wait | run by the worker |
| root tables and descriptors (stamping inside `root`) | can wait | the console reads them at execution |
| indirect arguments and counts | can wait | GPU data; the CPU reads them only for a log sample and `indirect_stats` |
| stamping in the table-fill hook | call | unchanged, stays on the title thread (not part of this work) |

## Evidence

Tests (`list::defer::tests`, 4 + 1 bench):

- Randomised equivalence: 199 seeds x 600 calls, direct against queued. Every pointer argument is overwritten with
  junk right after its call. Compared: the recorded stream (incl. vertex/index binds and indirect draws, dispatches
  and mesh draws with and without a count buffer), both `parameters_in` results, and the published root words.
- The same with running workers on several title threads (stream and parameters).
- A reader finishes a queued list; reset and release behaviour.
- Mutation check: running a batch in reverse order failed 2 of the 4 tests.

Suites on the branch merged with `main`: `victory-gpu` + `victory-vulkan` 2737 passed, 1 failed, 80 skipped. The
failure is `desc_trace::tests::recording_a_stamp_is_cheaper_than_the_sip_map_it_replaced`, a timing assertion in an
untouched file, on a loaded machine. An earlier run failed `ei_phase`'s wall-clock test the same way; it passed here.

Bench (`bench_defer`, release, lists of 600 back-to-back calls, **load average 53-72 on 28 threads**):

| | ns/call on the recording thread (5 rounds) | `Close` per list |
|---|---|---|
| off | 2578, 3540, 4350, 4711, 5104 | 0 |
| on | 157, 222, 247, 271, 496 | 1.2 - 8.8 ms |

So the recording thread's cost per call falls about 10x or more, **but the work does not disappear**: with nothing
between the calls the worker falls behind and `Close` waits for or runs the rest. In this run calls + `Close` with the
switch on was not faster than off (600 calls off = 1.5 - 3.1 ms). The gain needs the title's own work between calls
to overlap with the worker.

## Expected ms/frame

**Not established.** w232 has these hooks at 8.4 (`execute_indirect`) + 4.2 (other) + 3.9 (dispatch) + 3.6
(set_pipeline) = 20.1 ms/frame on the critical path. That is the ceiling, not a forecast. The result can be zero or
negative if drains dominate. The asked 5x on the path is not shown.

Known reasons it would fall short:

- Render-target and clear calls drain, so a graphics list runs its queue on the title thread at each pass boundary.
  The bench script has no such calls, so it flatters graphics lists.
- `set_pipeline` is cheap to queue but the next drain still pays for it if the worker is behind.
- On a 4-core part the feature is off.

## Not proved

- Anything live: speed, picture, stability.
- Equivalence for `set_pipeline`, root signatures, `SetPipelineState`-dependent draw setup, `dispatch_x`,
  `dispatch_mesh_x`, sample mask: the random script binds no pipeline (none can be built without a device).
  They replay the same functions with copied scalar arguments.
- Root tables in the test hold zeros, so descriptor stamping from a worker thread is not exercised.
- Thread-local state inside replayed functions: not audited beyond the tests.

## GPU run that would decide it

`victory-soak --ab-live 'plain,VICTORY_DEFER_RECORD=1'` with `VICTORY_CRIT_PATH=1` on both sides. Read fps,
`perf crit` `list_record.*` and `wait.defer_drain`, and the counters `defer.deferred`, `defer.worker_run`,
`defer.caller_run`, `defer.drains`, `defer.drain_us`. A high `caller_run` share means drains dominate. Compare the
picture and `gpu-stats` draw counts too.

## Next cut

Defer render targets and clears by copying their CPU descriptors at the call, so graphics lists stop draining
mid-list. Do it only if the live `defer.caller_run` share says drains are the problem.

File sizes: `list.rs` (> 2000) and `list/state.rs` (> 700) were over the 600-line cap before this work and grew a
little; splitting them was left alone.
