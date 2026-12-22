# The `execute_indirect` hook: is there a structural cut? (2026-12-22)

**No. Nothing was built.** Analysis only, no code changed, nothing run on a GPU.

Data: `target/loop/w232-pcf-quarantine/` (build `b8a0cfa65`: 13.5 fps, GPU busy 75 %, `perf crit` 73.8 ms/frame over
799 frames, of which `list_record.execute_indirect` 8.4). Phase table and its sources: `ei-path-2026-12-21.md` section 1.

## 1. The numbers

- **Calls:** 4,152,576 over the run (mesh 55.6 %, dispatch 34.5 %, draw 8.1 %, indexed 1.8 %). Calls per frame are
  not recorded: earlier notes use ~2,900 (w214) and ~5,100 (whole-run calls over ~820 frames, an upper bound).
- **Per call:** 7.29 us mean, wall clock (`t.ei.hook` 30.27 s). 759 calls over 1 ms, max 85.6 ms.
- **Phases (share of the 8.4):** `compute_hooks` 36 % (dispatch kinds only), root-slice publish 35 % (`flush_words` 14,
  `flush_lists` 9, `flush_bind` 8, `flush_slice` 3), `record` 7, `spans` 6, `notes` 5, `stats` 4, `keep_whole` 3,
  `skip`/`sig`/`after`/rest 4.
- **Run, blocked, runnable: not recorded for hooks.** A hook's critpath figure is wall time apportioned over a burst.
  What is known: exact wait spans on the job threads' path are 2.4 ms/frame for *all* job hooks together, 1.27 of it
  `lock.reg.remap` (1.20 blocked), and the report does not say which hook held it. Runnable in those spans is 0.01-0.05,
  so oversubscription does not show. `execute_indirect` has one stall class of its own: 3 futex waits, 202 ms in 3
  frames. The folded profiles are scan-derived and cannot split this (ei-path section 1).
- **Table stamping inside the hook:** only `flush_words` (`device_words`: root addresses, stamps, heap index), at most
  ~1.2 ms of the 8.4, and it is the stamping owner's code. `table_stamp` (11.2) is a separate hook, not nested here.
- **So the CPU/wait split the question asked for is only partly answerable.** It would take per-thread CPU time:
  `VICTORY_STAGE_TIMERS=cpu` on the next load, read on `t.ei.*`.

## 2. Structural candidates

**Defer `execute_indirect` alone.** Does not work as a separate switch. The hook reads the list's live root state,
constants and pipeline. With only it queued, the next `set_pipeline` / root set on that list must drain first, and that
call comes within microseconds, so the title thread runs the queued work itself or waits for the worker (waking one
costs microseconds; `WAKE_AT`, `defer.rs`). Overlap needs the following state calls queued too, which is
`VICTORY_DEFER_RECORD=1`, already in the tree. Its `Close` cost comes from that whole design, not from queuing calls
other than `execute_indirect`. This is read from the code, not measured.

**Do it once per (pipeline, signature, table contents) and replay.** Three problems:
- finding the key means walking the roots and tables, which is what `flush_words` already does;
- `compute_hooks` must run for every call: taint, written notes and hazard depend on the book at that moment;
- what a memo could skip (`flush_slice` + `flush_bind`, ~11 %, ~0.9 ms) needs a reused ring offset, so the recorded
  commands differ from the old path. That fails the "provably identical" bar, and it is under 1 ms anyway.

**Drop what the title's thread does not need.** Only `stats` (diagnostic counters, ~0.3 ms) is that, and
`VICTORY_INDIRECT_STATS=0` already turns it off. `notes`, `keep_whole`, `skip` and `spans` are correctness.

## 3. Already landed after w232 (not in the 8.4)

Compute-hook cuts (`VICTORY_CH_*`), `VICTORY_TAINT_DROP_FAST`, the memoised mesh-fallback switch (the `getenv` samples).
Their own notes expect roughly 0.3-0.8 ms/frame across `execute_indirect` and `dispatch`; none is measured live.

## 4. Next

1. The next load, no new code: `--ab-live 'plain,VICTORY_DEFER_RECORD=1'` with `VICTORY_CRIT_PATH=1`
   (`defer-record-2026-12-22.md`). It is the only built thing that can move more than 1 ms of this hook.
2. On the same load, `VICTORY_STAGE_TIMERS=cpu`: if the `t.ei.*` CPU sums are far below the wall sums, the 7 us a call
   is waiting or preemption, and the work is in thread placement, not in this hook.
3. If it is CPU time, the largest required rows are `compute_hooks` (re-measure after the cuts) and the root publish
   (stamping owner).
