# Changelog

## Unreleased

Statistics and baseline comparison, so a number without an error bar is no longer possible:

- Report the full distribution per command: median ± MAD, 95% bootstrap CI, mean ± σ,
  IQR (p25–p75), p95, min … max, and CV%, plus Peak RSS.
- Print a **NOISY** warning when `CV > 10%` or a run lands beyond `Q3 + 3×IQR`, instead of
  quietly reporting a number the host cannot reproduce.
- Two-sided **Welch's t-test** (exact Student-t p-value) against the baseline for every candidate:
  multi-command terminal summaries print `1.84x faster than … (95% CI: …, Welch p < 0.001)` or
  `judged inconclusive (<reason>) against … (95% CI: …, Welch p = 0.42)`, while `--compare`
  baseline verdicts print `1.84x faster (p < 0.001)` or `no significant diff (p = 0.42)`.
- `--compare <baseline.json>` judges a run against a saved `--export-json` report with an
  independent-samples median-ratio bootstrap, Welch p-value, and percent change.
- `--fail-on-regression <pct>` exits `1` only when a slowdown is significant (`p < 0.05`), the
  Welch mean sign says slower, **and** the median delta says slower — larger than `pct`%, so CI
  gates on real regressions rather than noise. A skewed series whose mean and median disagree is
  reported as `mixed / inconclusive` and can never fail the gate.
- Every comparison row's bootstrap interval brackets its own ratio (`ci_lo <= ratio <= ci_hi`),
  including a row with too few samples to resample.
- Windows no longer reports its total page-fault count as minor faults or zeros for counters it
  cannot measure: the minor/major split and both context-switch counts print `n/a` and are
  `null` in `bbench.v1` JSON, and the total is a new `page_faults` sample field and
  `page_faults_median` resource field (Unix reports minor + major). Ingested JSONL has no such counters:
  the split and context switches are `null`. Both total fields are omitted when unmeasured.
- JSON export gains `median_s`, `mean_s`, `stddev_s`, `iqr_s`, `p95_s`, `cv_pct`, `samples_s`, and
  `max_rss_kb`; wall statistics are seconds end to end.
## 0.1.0 — 2026-12-10

First public release.

- Benchmarks several commands in one run with every child's stdout hashed by BLAKE3, so a
  candidate that prints different bytes or exits differently is disqualified instead of scored.
- ABBA-interleaved scheduling by default (`--order abba`), with `sequential` and seeded `random`
  (`--seed`) for drift-free, reproducible comparisons.
- Native per-child resource telemetry: wall time plus `wait4`/`rusage` CPU, peak RSS and
  context switches on Unix, and job-object accounting on Windows.
- Robust statistics via `std.perf.stats`: odd/even median, exact MAD, Bessel-corrected standard
  deviation, Tukey/MAD outlier flags, and bootstrap confidence intervals on the median.
- Speedup verdicts that say whether a difference is real, instead of reporting a ratio with no
  error bar.
- Binary inspection (`--bin`) reports stripped size and linkage (ELF, Mach-O, PE) per candidate.
- Three reports from one run: a terminal table, canonical `bbench.v1` JSON (`--json`) and an
  HN/GitHub-ready Markdown table (`--markdown`), each written atomically.
- Pure safe Blood: zero `unsafe`, zero C, zero external crates.