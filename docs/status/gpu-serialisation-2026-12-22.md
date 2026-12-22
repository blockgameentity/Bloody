# What the recorder serialises around the GPU tail, a plain-load GPU time mode, and clamp hoisting (2026-12-22, CPU only)

Data: `target/loop/w232-pcf-quarantine` (`gpu-stats-1-1.json`, `report.txt`). Nothing here ran on a GPU.

## 1. What is recorded per world frame

Whole-run counters divided by about 1,360 world-frame equivalents (3.14M timestamp marks / 2,306 marks a frame).
`barriers 112/frame` in the report divides by all presents, loading screen included. Treat these as +-20 %.

| item | run total | per world frame |
|---|---:|---:|
| `vkCmdPipelineBarrier2` calls | 1.98M | ~1,450 |
| memory / image entries | 1.65M / 1.07M | ~1,200 / ~780 |
| calls with an `ALL_COMMANDS` scope | 50k | ~37 |
| title barrier commands (all recorded, none narrowed away) | 1.09M | ~800 |
| indirect clamp: pre + post barriers | 284k + 284k | ~210 + ~210 |
| indirect clamp: its own 1-group dispatches | 3.04M | ~2,200 |
| render passes ended early: title barrier / clamp / dispatch / clear | 121k / 64k / 7.7k / 3.5k | ~89 / ~47 / ~6 / ~3 |
| layout moves to `GENERAL` / to attachment / same layout | 441k / 440k / 186k | ~320 / ~320 / ~140 |
| timestamp marks (profiling only) | 3.14M | 2,306 (steady window) |

* **The title's barriers are the largest source** (~800 of ~1,450 calls). They reach the recorder as generic or
  scoped barriers built from the title's own `D3D12_BARRIER_SYNC` bits; the run did not record what those bits
  were. `barrier_ask_*` (new, in `gpu-stats`) does: global/texture/buffer, split halves, `SYNC_ALL`,
  compute-only, UAV->UAV, read->read, and pipeline syncs by `(flags, control)`. `sync()` ignores both words and
  records a full barrier.
* **Ours**: ~420 clamp barriers, ~47 pass break-ups for the clamp, one drain per timestamp mark.
* **How much of the tail is real shader work cannot be said from this run**: every bind was preceded by an
  `ALL_COMMANDS` mark, so no two dispatches with different pipelines overlapped while being measured. 1,424 of
  2,306 intervals are under 6 us (1.17 ms in all). The 59.5 ms is an upper bound.

## 2. `VICTORY_GPU_TIMESTAMPS=submit`: the GPU frame of a plain load

Two marks per command buffer (`TOP_OF_PIPE` first, `BOTTOM_OF_PIPE` last), nothing between, so nothing inside a
buffer waits for the profiler. Overlap between consecutive buffers of a queue is counted once
(`timestamps::union_ns`). The `perf` GPU ms/frame and `perf queue GPU in submissions` then read the frame as run.
There is no time by pipeline in this mode. With `VICTORY_ASYNC_COMPUTE=1` the two lanes are summed separately.
A few hundred marks a frame remain (one pair per list). Time between buffers is not counted.

## 3. `VICTORY_CLAMP_HOIST` (default on, `=0` old; runtime, no warm)

The clamp batch of a mesh-task or vertex-draw run sat in front of the run's first indirect draw, usually inside
an open pass: end pass, attachments to `GENERAL`, barrier, clamp, barrier, attachments back, reopen with `LOAD`.
It now goes back over draws, state, clears and queries to just after the last other command, or in front of the
`BeginTarget` (`indirect_clamp/hoist.rs`). It never crosses a barrier, dispatch, copy, pass end or conditional
edge. A UAV write by a draw can reach a record only through a title barrier, which stops the move.
Dispatch batches are unchanged.

Proof on the command stream (`indirect_clamp/tests_hoist.rs`): 4,000 random streams, redirects identical with the
switch off and on, every moved batch crosses only transparent commands. Three targeted cases. The layout trace
reads the same plan.

**Expected: 0.2-0.6 ms/frame** (~47 pass break-ups and ~95 barrier calls a frame; unmeasured, the per-break cost
is an assumption).

## 4. Not done, in order of likely value

1. Read `barrier_ask_*` from one run. If split halves are common, drop the begin half (the end half already waits
   for `ALL_COMMANDS`). If `sync()` is common, decode its flags instead of a full barrier.
2. `VICTORY_BARRIER_RANGES=census` (never run live): how many title barriers separate disjoint dispatches.
3. `VICTORY_CLAMP_PRE=scoped`: the clamp's pre-barrier often repeats what the title's barrier just ordered,
   because `dirty` is only cleared by generic barriers.
4. ~~The clamp's ~2,200 one-group dispatches a frame~~ **Done: `VICTORY_CLAMP_TABLE` (default on, `=0` old;
   runtime, no warm), CPU-proved only.** A batch's ranges are named in one 248-byte push block (13 slots; a
   `*Count` range takes two) and dispatched together (`indirect_clamp/table.rs`, `table_shader.rs`); a longer
   batch takes one dispatch per full table. No table memory: the table lives in the command buffer, so the ring
   depth (up to 8) cannot touch it. No new extension; a device with less than 248 bytes of push constants keeps
   the old form (Pascal has 256). Plan, hoisting, barriers, ring layout, redirects and the conditional-edge rules
   are unchanged. On the same recording path:
   * the statistics heap is in cached system memory: the recorder reads 4 counter words a batch (~208 a frame),
     which were uncached reads across the bus; the shader adds to them only when it zeroes or cuts;
   * a buffer's device address is asked once per run of ranges, and the log's `args_read` text is formatted only
     when it is printed (both are host-only and also apply with `=0`);
   * correctness, also with `=0`: the title's compute pushes re-recorded after a batch keep an earlier push
     unless a later one covers all of it (a shorter push at the same offset used to drop the rest).

   Proof (`indirect_clamp/tests_table.rs`): both forms of a batch, from the function the recorder calls, run
   through the compiled SPIR-V on equal memory and must leave every word equal (ring records, count words,
   statistics, samples, title buffers), over 60 random command streams (and every batch they plan) planned in `precise`, `title` and `all`
   (overlapping source ranges, count words past the maximum, zero and huge records, 3/4/5-word records) and
   directed cases (table capacity, a counted range at the boundary, group limit of one dispatch); `spirv-val`
   and GLSL-equals-SPIR-V on the new module.

   **Expected (estimates, nothing measured): CPU 0.5-1.2 ms/frame on the recording thread** (about 1,900 fewer
   push + dispatch + address calls, ~0.2-0.5 ms; the uncached counter reads, ~0.3-0.7 ms), **GPU 0.1-0.5
   ms/frame** (about 1,900 fewer one-group launches, which already overlapped: no barrier between them).

   Read on one live A/B (section 5): `indirect.clamp_dispatches` per frame (old form: equal to
   `indirect.clamp_groups`; new: near `indirect.clamp_batches`), `indirect.clamp_table_dispatches` (equal to
   `clamp_dispatches`, else the table form is not in use; the log's `indirect clamp ready ... table=true`),
   `indirect.zeroed*` and pictures unchanged, `perf crit` `submit hooks` / `execute` and `perf steady` GPU ms.

## 5. For the GPU runner

```
--ab-live 'VICTORY_GPU_TIMESTAMPS=submit,VICTORY_GPU_TIMESTAMPS=submit;VICTORY_CLAMP_HOIST=0,plain,VICTORY_BARRIER_RANGES=census' --ab-skip-warm
--ab-live 'VICTORY_GPU_TIMESTAMPS=submit,VICTORY_GPU_TIMESTAMPS=submit;VICTORY_CLAMP_TABLE=0' --ab-skip-warm
```

* Side 1 against `plain`: `perf steady` GPU ms/frame and fps. The difference is the profiler's own cost.
* Side 1 against side 2: the hoist. `gpu-stats` `barrier_pass_closed_clamp` should drop to about 0, GPU ms/frame
  should fall, pictures unchanged, `indirect.zeroed*` unchanged.
* Any side: `barrier_ask_*` in `gpu-stats-*.json`.
