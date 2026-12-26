# `VICTORY_RESOLVE_BATCH=auto`: no rule found, not built (2026-12-26, w354-batch, no device run)

Asked: a structural rule that keeps the kernels `=all` makes faster and leaves the slower ones alone. **None the emitter can evaluate
holds up on shader files it was not fitted on.** No switch was added; `VICTORY_RESOLVE_BATCH=all` became the default the same day, for its net gain.

## What was read

- SPIR-V of both arms from the translator cache, and the driver's own machine code of both arms from the binary store. The store has no
  hash -> file index: files were matched by compile time in the logs and by the module's constants found as immediates (`317/m.pl`,
  `id.pl`). 250 of 283 pairs have a plausible match (similar size and load count); the others were left out of the machine-code rows.
- Grouping facts of `batch` from a translation with the flat guard. Those modules are not byte-identical to the run's (the
  test process has other device switches), so the facts are near, not exact.

## Why some kernels lose

- **Not all of it is in the code.** `30c0886e` (-10 %) and `390928c0` (+12 %) have the same machine code but for one instruction, in both arms.
  An interval runs from one completion to the next, so time moves between overlapping neighbours: judge sums, not kernels. `e484f336`
  (-96 %) is probably this too, not a speed-up; its pictures were not compared.
- **The first exit comes later** (seen in the listings). Instructions before it: `0ec65b01` 101 -> 548, `f8e9acf4` 87 -> 241, `02e29c34` 100 -> 228,
  `b2c93c42` 137 -> 337, `af31d0ca` 64 -> 83 and one more load round. But `1436802b` (147 -> 310) and `b03a7fc0` (320 -> 477) have
  the same shape and win. Inferred: it costs where most lanes take the exit, which is data.
- **More registers** (`8c496945` 93 -> 105, `4de1ae26` 69 -> 77, `edd83d08` 125 -> 165). The only machine-code fact that follows the change: rank
  correlation +0.38 over the 97 matched kernels above 0.04 ms, +0.10 over all. Growth of load rounds: +0.24. No sign of an effect (within 0.1): loads or
  instructions before the exit, loads removed, module size, spills.

## Rules

One threshold a fact, fitted by summed ms. "Other half": fitted on half of the shader files, scored on the rest against batching all of
them, mean of 200 splits; negative is better than `=all`. All 283 batched: -0.214 ms/frame [-0.272, -0.157] by cycle sums.

| rule (best fit on all) | kernels batched | net ms/frame, cycle sums, same data as the fit | other half against `=all` | better in |
|---|---:|---:|---:|---:|
| driver's register growth <= 2 (not known to the emitter) | 194 | -0.372 | -0.027 | 75 % |
| calls <= 8 | 148 | -0.249 | +0.007 | 34 % |
| calls from other blocks <= 6 | 203 | -0.301 | +0.009 | 32 % |
| dwords fetched <= 77 | 224 | -0.304 | +0.010 | 35 % |
| dwords some way out never uses <= 24 | 211 | -0.296 | +0.011 | 38 % |
| our estimate of register growth (`block_peaks`) <= 19 | 267 | -0.270 | +0.037 | 36 % |

The fourteen others tried (rounds saved, single calls, distance moved, calls in loops, size, ...) score +0.016 to +0.068. The
in-sample column picks the best of up to 42 thresholds and must not be read as a prediction. `block_peaks` does not follow the
driver's count (correlation with the change -0.02), so a better estimate, not another threshold, would be needed.

## What is left

- `=all` as it is: -0.214 ms/frame over these kernels, with indirect_diffuse_lighting +0.084 as its largest loss.
- Choosing by the driver's register count when the pipelines are warmed (both modules compiled, the smaller kept). In-sample at most
  ~0.16 ms better than `=all`; ~0.03 on a held-out half. Weak evidence for twice the compile time: not recommended on this data.
- Not tried: moving no call past an early exit. That is a different module from the one measured and needs its own paired load.
