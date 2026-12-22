# Paired A/B inside one load (branch `t3/paired-soak-measurements`)

Flags and how to read the output: AGENTS.md, soak flags table (`--ab-variants`, `--ab-switches`). Off by
default; off costs one atomic or `OnceLock` load at each hook. No ms/frame change by itself: it replaces
separate loads (which differ 10-50 %) with pairs a few seconds apart.

## How the pairing holds

- Schedule: `0 1..n n..1 0` in blocks, so drift of the scene cancels within a cycle. Statistics: `ln(b/a)` per
  cycle, Student t 95 % interval, 8 pairs minimum.
- Variants: the arm is chosen by frame (blocks of 4 frames), fixed per command list from its first compute
  bind to its reset. Labels are exact (one pipeline handle per arm). The cycle of a timestamp is found from the
  record-time frame walking back to the last frame that had the arm: right while recording lags the bind by
  under 2 blocks (8 frames).
- Switches: flipped at a present; each recording thread takes the value at its next list reset (submission
  threads at a submission) and holds it. Frames around a flip can be mixed; the 5 settle frames are not measured.
- Keyed variants are warmed per side before the load; an unwarmed arm runs the base and is named in a note.

## CPU-proved (unit tests)

Scheduler balance; paired statistics on synthetic data (a 5 % difference found, none claimed for none); list
latch and thread latch; fallback counting; interval tagging including a late record; refusal of unsafe and
unkeyed switches; report section, json, `--vs`.

## Not proved: the first live run must confirm

1. `ab            v1 ...` rows appear with both interval counts non-zero and about equal; no "not warmed" note.
2. `in-run A/B: a variant pipeline was refused` is absent from the log.
3. Variant driver compiles run on a worker during the load: check they end before the measured part.
4. Switch rows: `frame` present, `pairs` >= 8, `crit *` rows present with `VICTORY_CRIT_PATH=1`.
5. A null run (a switch set to its own default) reads `not told apart`. Do this once: it is the noise floor
   and would show a bias of the schedule.
6. Each listed switch is safe to flip live: an audit by reading, not by a run.

## Limits

- Compute pipelines only; no graphics variants. `VICTORY_WG_FOLD` sibling handles are not tagged. The
  non-async compile path (`VICTORY_ASYNC_PIPELINES=0`) has no variants.
- A list recorded by another thread than the one that reset it reads the newest switch value.
- A switch that only matters on threads that never reset a list flips at once (stamp workers).

Next: graphics (pixel) variants, the same plan on the graphics pipeline cache.
