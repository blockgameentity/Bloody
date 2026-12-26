# Draws lost on a warm cache: late pipelines and moved arguments (2026-12-26, read from w355; CPU-proved, not loaded yet)

w355 lost 1,092 draws and 10 dispatches with no pipeline, and 350 indirect mesh draws with bad arguments.

## 1. No pipeline yet

All of them were in the cache: the store had 2,892 hits and 3 misses. 910 graphics and 40 compute pipelines were bound before they were made;
5,709 graphics binds were recorded without one, and 1,092 draws were still without one at the submission.

| bind to made, ms | p10 | p50 | p75 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|
| all | 9 | 48 | 145 | 426 | 760 | 1,282 | 3,011 |
| in a queue | 0 | 27 | 108 | 301 | 678 | 1,002 | 2,382 |
| the cached make itself | 5 | 14 | 22 | 39 | 61 | 568 | 748 |

503 of the 910 were first bound in two seconds (18 and 19 s, the start of the world).

* **Cause A: the boot prefetch imported nothing.** `scripts/load` set `VICTORY_STORE_PREFETCH_MAX_PSS_MIB=1536`; the process was at 1,859 MiB when
  the import was to start (`stopped before import ... at_entry=0`). The line is gone: the default, 9,216, applies. In w354, where the
  cap was reached later, 265 entries took 0.46 s. 887 of the 940 pipelines w355 waited for were in the waited list of w353, so the prefetch (1,024 entries) can
  know most of them. Cost: at most about 1.2 GiB of driver host memory (measured in b18 for 1,972 imports); what a run binds it pays anyway.
* **Cause B: the submission did not wait for queued makes.** 20 ms for a make a worker was on, 0.5 ms for a queued one. Now
  `VICTORY_DRAW_BIND_WAIT_MS` (50; `0` = old; `pipeline/draw_wait.rs`): the submissions of one frame may wait that long *together*, or a tenth of
  the frame before (at most 400 ms), for pipelines of the warm book.
* The 10 dispatches: four compute makes took 428-580 ms, over the 400 ms a compute bind waits. The time was work, not queue. Not changed.

## 2. Bad arguments

The records were `[0xf2ede8e3, 0xe6e1fcf7, 0xfaf5f0eb]`: the poison we write over a shadow's edge (`coherence::poison_bytes`). The range is
`0x732d501c20+32768`, filled by the meshlet culling programs. The producer ran. The range moved into VRAM at 24.054 s, in the middle of the recording of
frame 15985 (issued at 25.86 s): the producer's table slots were turned to the shadow at issue, the draws' argument addresses were not.
w320, w326, w335, w340, w342, w348 and w352 logged the same records.

Now `VICTORY_SHADOW_ARGS_REPAIR` (default on, `=0` = old; `phys/vram_shadow/args.rs`) turns both, and the move of a range that holds
arguments is sealed.

## What the next load should show

* `store prefetch: finished ... imported=` near 1,000; far fewer `pipeline-wait|` lines at the start of the world.
* `draw_bind_wait.{made,late,longest_us,no_share}`: `late` small, `longest_us` at most 400,000. Lost draws in the `work` lines far under 1,092.
* `vram_shadow.args.repaired` > 0 when a move falls into a recording, and no `0xf2ede8e3` in the log. `vram_shadow.seal.late` 0, `seal.broken` small.
* The peak of `pss` against w355's 14.5 GiB.
