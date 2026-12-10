//! Did a side's warm serve its run? The hand-made B/C diagnosis of the live A/Bs, per side:
//! translations the run had to make at first bind (cache misses) and how long a bind waited for its
//! pipeline. A side whose warm did not serve it is INVALID: its frames pay compile time the other
//! side did not, so a delta against it measures the cache, not the change.
//!
//! - graphics: the pipeline-library counters (`gpl_pre_raster` / `gpl_fragment` against their
//!   `_cached`), from `VICTORY_PIPELINE_STATS`;
//! - compute: the log's `a title compute pipeline is now a Vulkan pipeline hash=H ms=.. cached=..`
//!   (a compile of at least `COLD_MS` = a real driver compile; the `cached=` flag is not used) and the time from the `first bind .. hash=H` line to it.

use std::collections::HashMap;

use crate::perf_log::parse_ts;

/// A compile this slow (ms) went to the driver compiler; cache hits take well under 150 ms (ab5 max 135, p90 4).
pub const COLD_MS: f64 = 250.0;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Misses {
    pub gfx_libraries: u64,
    pub gfx_misses: u64,
    pub compute_pipelines: u64,
    pub compute_misses: u64,
    /// Seconds from a compute's first bind to it being a Vulkan pipeline (sorted).
    pub latency_s: Vec<f64>,
    /// Slowest compile of the run: `(hash, ms)`.
    pub slowest: Option<(String, f64)>,
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let at = line.find(key)? + key.len();
    let rest = &line[at..];
    Some(rest.split(|c: char| c.is_whitespace() || c == '\u{1b}').next().unwrap_or(""))
}

impl Misses {
    /// `stats`: the run's pipeline counters (`PipelineStats::get`), when it wrote them.
    pub fn parse(log: &str, stats: Option<&crate::report_pipelines::PipelineStats>) -> Misses {
        let mut m = Misses::default();
        if let Some(s) = stats {
            let (pre, frag) = (s.get("gpl_pre_raster"), s.get("gpl_fragment"));
            m.gfx_libraries = pre + frag;
            m.gfx_misses = pre.saturating_sub(s.get("gpl_pre_raster_cached")) + frag.saturating_sub(s.get("gpl_fragment_cached"));
        }
        let mut first: HashMap<&str, f64> = HashMap::new();
        for l in log.lines() {
            if l.contains("first bind") && l.contains("stage=\"compute\"") {
                if let (Some(t), Some(h)) = (parse_ts(l), field(l, "hash=")) {
                    first.entry(h).or_insert(t);
                }
            } else if l.contains("a title compute pipeline is now a Vulkan pipeline") {
                m.compute_pipelines += 1;
                let ms = field(l, "ms=").and_then(|v| v.parse::<f64>().ok());
                // A miss is a real driver compile: `cached=false` only means "not in our in-process
                // map", and a driver pipeline-cache hit also logs it (ab5: 737 of 1044 lines, p90 4 ms).
                if ms.is_some_and(|ms| ms >= COLD_MS) {
                    m.compute_misses += 1;
                }
                let hash = field(l, "hash=");
                if let (Some(ms), Some(h)) = (ms, hash)
                    && m.slowest.as_ref().is_none_or(|(_, s)| ms > *s)
                {
                    m.slowest = Some((h.to_owned(), ms));
                }
                if let (Some(h), Some(t)) = (hash, parse_ts(l))
                    && let Some(t0) = first.remove(h)
                {
                    m.latency_s.push((t - t0).max(0.0));
                }
            }
        }
        m.latency_s.sort_by(f64::total_cmp);
        m
    }

    pub fn load(out: &std::path::Path, stats: Option<&crate::report_pipelines::PipelineStats>) -> Option<Misses> {
        let log = std::fs::read_dir(out)
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("run-") && n.ends_with(".log")))
            .max()?;
        Some(Misses::parse(&std::fs::read_to_string(log).ok()?, stats))
    }

    pub fn total(&self) -> u64 {
        self.gfx_misses + self.compute_misses
    }

    /// Why the side is INVALID (more than `max` first-bind translations), or `None`.
    pub fn invalid(&self, max: u64) -> Option<String> {
        (self.total() > max).then(|| {
            format!(
                "its warm did not serve it: {} first-bind translations ({} graphics library, {} compute) > {max}",
                self.total(),
                self.gfx_misses,
                self.compute_misses
            )
        })
    }

    fn pct(&self, p: f64) -> Option<f64> {
        let n = self.latency_s.len();
        (n > 0).then(|| self.latency_s[(((n - 1) as f64) * p).round() as usize])
    }

    pub fn line(&self) -> String {
        let l = |p| self.pct(p).map_or("?".to_owned(), |v| format!("{v:.2}"));
        format!(
            "{} misses (graphics libs {}/{} uncached, compute {}/{} compiled), bind->compile p50 {} s p99 {} s max {} s over {} computes{}",
            self.total(),
            self.gfx_misses,
            self.gfx_libraries,
            self.compute_misses,
            self.compute_pipelines,
            l(0.5),
            l(0.99),
            l(1.0),
            self.latency_s.len(),
            self.slowest.as_ref().map_or(String::new(), |(h, ms)| format!(", slowest compile {h} {ms:.0} ms"))
        )
    }

    pub fn json(&self, invalid: bool) -> String {
        let n = |v: Option<f64>| v.map_or("null".to_owned(), |v| format!("{v:.3}"));
        format!(
            "{{\"misses\":{},\"gfx_libraries\":{},\"gfx_misses\":{},\"compute_pipelines\":{},\"compute_misses\":{},\"latency_p50_s\":{},\"latency_p99_s\":{},\"latency_max_s\":{},\"invalid\":{}}}",
            self.total(),
            self.gfx_libraries,
            self.gfx_misses,
            self.compute_pipelines,
            self.compute_misses,
            n(self.pct(0.5)),
            n(self.pct(0.99)),
            n(self.pct(1.0)),
            invalid
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "\
2026-12-10T05:00:00.000000Z  INFO victory_gpu::pipeline: first bind pipeline=0x1 frame=1 stage=\"compute\" size=1 hash=aa
2026-12-10T05:00:00.500000Z  INFO victory_gpu::pipeline: first bind pipeline=0x2 frame=1 stage=\"compute\" size=1 hash=bb
2026-12-10T05:00:00.600000Z  INFO victory_gpu::pipeline::compute: a title compute pipeline is now a Vulkan pipeline hash=aa ms=12.5 cached=true
2026-12-10T05:00:09.500000Z  INFO victory_gpu::pipeline::compute: a title compute pipeline is now a Vulkan pipeline hash=bb ms=9000.0 cached=false
";

    #[test]
    fn counts_compiles_and_bind_to_compile_latency() {
        let m = Misses::parse(LOG, None);
        assert_eq!((m.compute_pipelines, m.compute_misses), (2, 1));
        assert_eq!(m.latency_s.len(), 2);
        assert!((m.latency_s[0] - 0.6).abs() < 1e-6 && (m.latency_s[1] - 9.0).abs() < 1e-6);
        assert_eq!(m.slowest, Some(("bb".to_owned(), 9000.0)));
        assert!(m.invalid(0).is_some());
        assert!(m.invalid(1).is_none());
        assert!(m.line().contains("1 misses"));
    }

    #[test]
    fn graphics_libraries_come_from_the_counters() {
        let stats = crate::report_pipelines::PipelineStats {
            fields: vec![("gpl_pre_raster".into(), 100), ("gpl_pre_raster_cached".into(), 90), ("gpl_fragment".into(), 50), ("gpl_fragment_cached".into(), 50)],
            null_binds: None,
        };
        let m = Misses::parse("", Some(&stats));
        assert_eq!((m.gfx_libraries, m.gfx_misses), (150, 10));
        assert!(m.json(true).contains("\"invalid\":true"));
    }
}

#[cfg(test)]
mod ab5_tests {
    use super::*;

    #[test]
    fn cached_false_cache_hits_are_not_misses() {
        // `cached=false` with a sub-millisecond compile is a driver pipeline-cache hit.
        let log = "2026-12-10T09:31:27.495201Z  INFO a title compute pipeline is now a Vulkan pipeline hash=aa ms=0.278 cached=false\n\
                   2026-12-10T09:31:27.495247Z  INFO a title compute pipeline is now a Vulkan pipeline hash=bb ms=104.0 cached=false\n";
        let m = Misses::parse(log, None);
        assert_eq!((m.compute_pipelines, m.compute_misses), (2, 0));
        assert!(m.invalid(0).is_none());
    }

    /// ab5's real logs (the replay worktree), when they are on this machine: no side may be INVALID.
    #[test]
    fn ab5_logs_have_no_cold_compiles() {
        let dir = std::path::Path::new("/home/desu/proj/Bloody/.claude/worktrees/replay/target/loop/ab5");
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut seen = 0;
        for side in rd.filter_map(Result::ok).filter(|e| e.path().is_dir()) {
            let Some(m) = Misses::load(&side.path(), None) else { continue };
            seen += 1;
            assert!(m.compute_pipelines > 500, "{:?}", side.path());
            // A few real cold compiles (lds_exact changes the translation) are fine; 737 was the bug.
            assert!(m.compute_misses <= 20, "{:?}: {}", side.path(), m.line());
            assert!(m.invalid(50).is_none());
        }
        assert!(seen > 0);
    }
}
