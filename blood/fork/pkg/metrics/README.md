# metrics

Thread-safe Prometheus-compatible counters, gauges, histograms, labeled metric families, registries, and Prometheus (`0.0.4`) / OpenMetrics (`1.0.0`) text exposition in pure Blood (`caps: []`, zero FFI, zero `unsafe`).

## Primitives

| Type | Kind | Semantics |
| --- | --- | --- |
| `Counter` | `counter` (`u64`) | Monotonic lock-free integer counter (`inc`, `add`, `get`). Standalone and hot labeled series use 32 inline cache-line-padded atomic stripes; high-cardinality `*Vec` series switch to compact 16-byte single-atomic storage. |
| `FloatCounter` | `counter` (`f64`) | Monotonic lock-free floating-point counter (`inc`, `add`, `get`). Rejects negative deltas (`Error.NegativeCounterDelta`) and `NaN` (`Error.InvalidCounterDelta`); `+Inf` and `0.0`/`-0.0` are accepted without flipping zero sign. |
| `Gauge` | `gauge` (`i64`) | Linearizable lock-free signed integer gauge (`set`, `inc`, `dec`, `add`, `sub`, `get`). |
| `FloatGauge` | `gauge` (`f64`) | Linearizable lock-free floating-point gauge supporting negative values, `-0.0`, `+Inf`, `-Inf`, and `NaN`. |
| `Histogram` | `histogram` (`f64`) | Lock-free histogram with finite strictly increasing upper bounds plus implicit `+Inf` (`observe`, `count`, `sum`, `bounds`, `snapshot`). Stores non-cumulative per-bucket counts and computes prefix sums at scrape time so cumulative buckets are always monotonically non-decreasing and `le="+Inf"` always equals `_count`, even under concurrent observations. |
| `CounterVec`, `FloatCounterVec`, `GaugeVec`, `FloatGaugeVec`, `HistogramVec` | Labeled families | Dynamic label-value series (`inc`/`add`/`set`/`dec`/`sub`/`observe`, `get`, `get_or_create`, `remove`, `clear`, `len`, `label_names`). Flat open-addressed `[str]` lookup table over a contiguous label pool (zero per-series `Vec<str>` allocations), 16-byte flattened metric slots, adaptive 64-stripe per-thread reader caches activated automatically on mutex contention (`gen`-versioned for linearizable `remove`/`clear` invalidation), lazily cached Prometheus label strings, and dirty-tracked deterministic sorted export order. |
| `Registry` | Registry & exporter | Thread-safe collection with optional `<prefix>_` name prefix and constant labels (`new`, `with_prefix`, `with_const_labels`, `with_config`, `register_*`, `register_*_with_labels`, convenience constructors, `unregister`, `contains`, `len`, `gather`, `export_prometheus`, `export_prometheus_into`, `export_openmetrics`, `export_openmetrics_into`). |

## Validation & Exposition Compliance

- Metric names must match `[a-zA-Z_:][a-zA-Z0-9_:]*` (`is_valid_metric_name`, `validate_metric_name`).
- Label names must match `[a-zA-Z_][a-zA-Z0-9_]*`, must not start with `__`, must be unique across registry constant labels, per-metric constant labels, and dynamic label names, and histograms reject `"le"`.
- Registry registration rejects duplicate names, collisions with implicit histogram sample suffixes (`_bucket`, `_sum`, `_count`), and collisions with counter OpenMetrics `_total` counterparts (both `hits` and `hits_total`, with `_total` stripped only when a non-empty base remains so literal `_total` reserves `_total_total`) in both registration orders; `unregister` releases those reservations.
- Bucket helpers: `default_buckets`, `linear_buckets`, `exponential_buckets`, and `exponential_buckets_range`.
- Exposition (`CONTENT_TYPE_PROMETHEUS = "text/plain; version=0.0.4; charset=utf-8"`):
  - Emits families sorted by metric name and labeled series sorted lexicographically by label values.
  - Omits `# HELP` when empty and omits labeled families with zero recorded series.
  - Escapes `\` and `\n` in `# HELP`, and `\`, `"`, and `\n` in label values; formats IEEE specials as `+Inf`, `-Inf`, and `NaN`.
  - Streams directly into `std.text.Builder` (`export_prometheus_into` / `export_openmetrics_into`) without allocating an intermediate `MetricFamily` tree.
- OpenMetrics `1.0.0` (`CONTENT_TYPE_OPENMETRICS = "application/openmetrics-text; version=1.0.0; charset=utf-8"`): normalizes counter family/sample `_total` suffixes, escapes `"` in `# HELP`, omits `_sum` on histograms with negative bounds or negative/NaN sum, and appends `# EOF\n`.

## Ownership & Concurrency

All metric handles and `Registry` are structurally linear (`Portable + Shareable`):

- Pass handles by read borrow directly into scoped parallel workers (`scope { fork { c.inc() } }`).
- Call `.share()` to create an additional reference-counted handle for unstructured sharing or registration, and `.close()` (typically via `defer`) to release each handle cleanly with zero leaks.

## Scope & Limitations

- Supports Prometheus text `0.0.4` and OpenMetrics `1.0.0` text exposition (no `_created` / exemplars, no protobuf exposition, no native/exponential histograms, no `Summary` quantile estimator).
- `Histogram.observe` updates the bucket count before publishing `sum` with `Release` ordering (`Acquire` on read); concurrent scrapes always observe monotonically non-decreasing cumulative buckets with `le="+Inf" == _count` and never observe `count == 0 && sum != 0`, while `sum` may transiently lag an in-flight bucket increment by +/-1 sample (quiescent scrapes are exact).
- `FloatCounter` and `Histogram` striped accumulators sum per-stripe `f64` totals on read; single-threaded addition order is deterministic, while concurrent floating-point sums may differ by normal IEEE-754 rounding order.

## Commands

```sh
blood check pkg/metrics/
blood lint pkg/metrics/
blood test pkg/metrics/
blood test --release pkg/metrics/
```