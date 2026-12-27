# kmeans

k-means clustering over row-major `f32` or `f64` samples, in pure Blood: no FFI, no `unsafe`. The
work is spread over `std.tasks.Tasks`, so the package declares `caps: [.Scheduler]`. It covers what
the Rust [`kmeans`](https://docs.rs/kmeans/2.0.2/kmeans/) crate (v2.0.2) does — Lloyd and
mini-batch, k-means++ / random sample / random partition / given initial centroids, squared
Euclidean and histogram distance, the crate's two stop rules — with validated input and results
that do not depend on the thread count.

```blood
let m = provide { std.tasks.PoolTasks } {
    kmeans.fit(values, dims, kmeans.Options { k: 8, seed: 42 })?
}
// m.centroids (k * dims), m.labels, m.counts, m.distances, m.inertia, m.iterations, m.history
let a = provide { std.tasks.PoolTasks } { kmeans.predict(m, more_values)? }
```

| Entry | Does |
|---|---|
| `fit` / `fit_f32` | `opts.init` picks the first centroids |
| `fit_from` / `fit_from_f32` | as `fit`, and `Init.Given` reads the `k * dims` centroids passed in |
| `fit_replay` / `fit_replay_f32` | mini-batch over a recorded shuffle and window starts (to replay another implementation's schedule) |
| `predict` / `predict_f32` | nearest centroid per row, lowest index on a tie |

`Options`: `k`, `algorithm` (`Lloyd`, `MiniBatch { batch }`), `init` (`PlusPlus`,
`RandomSample`, `RandomPartition`, `Given`), `metric` (`Euclidean`, `Histogram { pad_to }`),
`max_iter` (100), `stop` (`NoImprovement { threshold: 0.0005 }`, `NoImprovementFor { x,
threshold, abort_on_negative }`, `Never`), `seed`, `threads` (`0` = the whole pool). Defaults
follow the crate's `KMeansConfig::default()`.

## Contract

- **Validation.** `Error.Shape` (`dims == 0`, empty, or a length that is not `rows * dims`),
  `BadK` (`k == 0`, `k > rows`, `k >= 2^32`), `BadBatch` (`batch` outside `1..=rows`),
  `NonFinite { index }` (a NaN or infinity in the samples), `BadCentroids` (given centroids of the
  wrong length or not finite), `BadOption` (including `pad_to` outside 1..64, non-finite or
  negative threshold, zero patience or `max_iter == u64.MAX`), and `Overflow { iteration }` when a distance or
  centroid leaves the finite range (values near `1e154` for `f64`). Nothing is returned half-done.
- **Ties.** A sample equally close to two centroids takes the lower index.
- **Empty clusters (Lloyd).** After each assignment, each empty cluster, lowest first, takes the
  row farthest from its centroid among rows whose cluster keeps another row; equal distances go to
  the highest row index. The sums of the clusters involved are recomputed from their rows.
- **Lloyd's result** keeps the last assignment's labels; the centroids are those labels' means;
  `distances` are measured to the final centroids (the crate's semantics). With `max_iter: 0`,
  Blood assigns to the initial centers and reports their counts. Mini-batch reassigns
  every row to its final centroids.
- **Determinism.** Every random choice comes from `seed` (SplitMix64, separate streams for the
  init and the mini-batch schedule). Rows are cut into blocks whose bounds depend only on the
  shape, and partial sums reduce in block order, so one thread and the whole pool give the same
  bits.
- **Precision.** `f32` fits compute distances in `f32`. All accumulation, block reductions,
  means and stopping decisions use `f64`; centers round back to `f32`.
- **Exact pruning.** For wide rows, if the previous center is closer than a conservative
  fraction of its nearest neighbor gap, the triangle inequality rules out every other center.
  The dense path scores five samples against 16 centers at a time (8 for `f64`) using dot products.
  It only accepts a unique winner separated by a conservative bound on rounding error.
  Near ties, large offsets and extreme scales fall back to direct comparisons. Reported
  distances always come from the direct squared-difference kernel.

## Differences from the Rust crate

| Topic | Rust `kmeans` 2.0.2 | `pkg/kmeans` |
|---|---|---|
| Random source | `StdRng` (ChaCha12) through `rand` 0.8 | SplitMix64 (`std.rand`); same seed, different draws |
| k-means++ when every distance is 0 | panics (`WeightedIndex` error) | draws uniformly |
| Random sample order | reservoir (`choose_multiple`) | Floyd's algorithm, draw order |
| Empty-cluster tie | unspecified (`sort_unstable_by`) | highest row index |
| Empty-cluster sums | subtracts the moved row (cancels catastrophically next to an outlier) | recomputes the touched clusters' sums |
| `f32` accumulation | `f32` sums: the stop rule can stall when the sum's ulp exceeds the threshold | `f64` reductions: may run more iterations on the same `f32` data |
| Squared difference | `mul` then `add` | fused multiply-add (one rounding) |
| Mini-batch window start | `0..rows - batch` (never the last window; panics when `batch == rows`) | `0..=rows - batch` |
| Mini-batch distance sum | re-sums all `rows` distances each iteration | updates the running sum by the window's change, re-summing in block order on cancellation, overflow or drift |
| Histogram distance | pads rows to the SIMD lane count and counts the last cumulative difference once per padding slot | plain by default; `pad_to: LANES` reproduces the crate |
| NaN / infinite input, overflow | panic in `partial_cmp().unwrap()` or garbage | `Error.NonFinite` / `Error.Overflow` |
| Progress callbacks | `init_done`, `iteration_done` | `Model.history` (one distance sum per iteration) and `Stop.Never` |

`kmeans.oracle` (`oracle_ref_tests.blood`, test-only, not part of the published `kmeans` API) is an
independent double-double reference; `kmeans.oracle.run(seed, count)` runs the seeded property
cases the tests use.
