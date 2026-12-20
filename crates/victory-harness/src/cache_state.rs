//! The `cache` line under the two `score` lines: was the SPIR-V cache warm for this run?
//!
//! A load on a half-warm cache (the translator build hash changed, `scripts/warmd` not run
//! with the load's own `VICTORY_CACHE_DIR`/`VICTORY_PIPELINE_STORE`/`VICTORY_RAYTRACING`)
//! translates the missing containers during play: the in-process book warmer
//! (`Lane::Warm`, thread `pipeline-warm-0`) at 83-93 % of a core, binds that compile on a
//! miss (`cached=false`), `shader translation time` lines in the log. w194-w196 ran like
//! that and their reports looked like an ordinary perf run. This reads the evidence from the
//! run's log and `perf` thread table and says so ([`CacheState::cold_reason`]); the score
//! line gets `(cold cache)` and `history.tsv` leaves the run out of best / baseline.

use std::io::BufRead;

use serde_json::{Value, json};

use crate::perf_log::parse_ts;

/// Warmer ledger lines (`warm_book.rs`): `warm book started|progress|finished done=.. total=..`.
const WARM_BOOK: &str = "warm book ";
/// Thread-name prefix of the book warmer (`Lane::Warm`).
const WARM_THREAD: &str = "pipeline-warm";

/// The in-process book warmer as its last log line left it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Warmer {
    pub done: u64,
    pub total: u64,
    /// Containers it translated (cache miss) / found cached, as `precompile_container` answered.
    pub translated: u64,
    pub cached: u64,
    pub refused: u64,
    /// A `warm book finished` line was logged.
    pub finished: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CacheState {
    /// The SPIR-V cache folder of this translator build (its last path component).
    pub folder: Option<String>,
    /// `shader translation time` lines of the whole run: count and summed `translate_ms`.
    pub translations: u64,
    pub translation_ms: f64,
    /// The same inside the steady window (`None`: the report has no steady window).
    pub steady: Option<(u64, f64)>,
    /// Compute binds that compiled on a cache miss (`cached=false`).
    pub cached_false: u64,
    /// `None`: the log has no warmer line (older build, `VICTORY_PIPELINE_BOOK=0`, or it never ran).
    pub warmer: Option<Warmer>,
    /// `pipeline-warm-*` CPU: ms/frame and % of a core, summed over the threads, from `perf`.
    pub warm_cpu: Option<(f64, f64)>,
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_ascii_whitespace().find_map(|s| s.strip_prefix(key))
}

fn num(line: &str, key: &str) -> Option<f64> {
    field(line, key)?.trim_matches('"').parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0)
}

impl CacheState {
    /// From a run's log (streamed: logs reach hundreds of MB) and its `perf` object.
    pub fn from_reader(log: impl BufRead, perf: Option<&Value>) -> CacheState {
        let mut s = CacheState::default();
        // `(timestamp, ms)` of every translation, sorted into the steady window afterwards.
        let mut stamped: Vec<(f64, f64)> = Vec::new();
        let mut last_ts: Option<f64> = None;
        let mut log = log;
        let mut buf = Vec::new();
        loop {
            buf.clear();
            if !log.read_until(b'\n', &mut buf).is_ok_and(|n| n > 0) {
                break;
            }
            let line = String::from_utf8_lossy(&buf);
            let line = line.trim_end();
            if let Some(t) = parse_ts(line) {
                last_ts = Some(t);
            }
            if line.contains("shader translation time ") {
                let ms = num(line, "translate_ms=").unwrap_or(0.0);
                s.translations += 1;
                s.translation_ms += ms;
                if let Some(t) = parse_ts(line) {
                    stamped.push((t, ms));
                }
            } else if line.contains(" cached=false") {
                s.cached_false += 1;
            } else if let Some((_, tail)) = line.split_once(WARM_BOOK)
                && let Some(w) = Warmer::from_line(tail)
            {
                s.warmer = Some(w);
            } else if line.contains("the SPIR-V cache of this translator build")
                && let Some(dir) = field(line, "dir=")
            {
                s.folder = dir.trim_end_matches('/').rsplit('/').next().map(str::to_owned);
            }
        }
        let steady_s = perf.and_then(|p| p.get("steady_s")).and_then(Value::as_f64).filter(|v| *v > 0.0);
        if let (Some(end), Some(secs)) = (last_ts, steady_s) {
            let from = end - secs;
            let inside = stamped.iter().filter(|(t, _)| *t >= from);
            s.steady = Some((inside.clone().count() as u64, inside.map(|(_, ms)| ms).sum()));
        }
        s.warm_cpu = perf.and_then(warm_cpu);
        s
    }

    /// Why this run's perf numbers include translation (`None`: the cache served the run).
    pub fn cold_reason(&self) -> Option<String> {
        let mut why = Vec::new();
        if let Some((n, ms)) = self.steady.filter(|(n, _)| *n > 0) {
            why.push(format!("{n} translations ({:.1} s) in the steady window", ms / 1000.0));
        }
        if let Some(w) = self.warmer.as_ref().filter(|w| !w.finished && w.translated > 0) {
            why.push(format!("the book warmer was still translating at the end ({}/{} records, {} translated)", w.done, w.total, w.translated));
        }
        (!why.is_empty()).then(|| why.join("; "))
    }

    pub fn is_cold(&self) -> bool {
        self.cold_reason().is_some()
    }

    fn warmer_text(&self) -> String {
        match &self.warmer {
            Some(w) => format!(
                "warm book {}/{} records {} ({} translated, {} cached, {} refused)",
                w.done,
                w.total,
                if w.finished { "finished" } else { "STILL RUNNING" },
                w.translated,
                w.cached,
                w.refused
            ),
            None => "warm book: no log lines (older build, or it never ran)".to_owned(),
        }
    }

    /// The `cache` line of `report.txt`.
    pub fn line(&self) -> String {
        let steady = self.steady.map_or(String::new(), |(n, ms)| format!(", {n} ({:.1} s) in the steady window", ms / 1000.0));
        let cpu = self.warm_cpu.map_or(String::new(), |(ms, core)| format!(", {WARM_THREAD}-* {ms:.1} ms/frame ({core:.0}% of a core)"));
        let facts = format!(
            "{} translations ({:.1} s) in the run{steady}; {} compute binds compiled on a cache miss (cached=false); {}{cpu}",
            self.translations,
            self.translation_ms / 1000.0,
            self.cached_false,
            self.warmer_text()
        );
        match self.cold_reason() {
            Some(_) => format!(
                "cache         NOT WARM: {facts} (perf numbers include translation; warm with scripts/warmd using the load's VICTORY_CACHE_DIR/VICTORY_PIPELINE_STORE/VICTORY_RAYTRACING first)"
            ),
            None => format!("cache         warm: {facts}"),
        }
    }

    pub fn json(&self) -> Value {
        let w = self.warmer.as_ref().map(|w| {
            json!({"done": w.done, "total": w.total, "translated": w.translated, "cached": w.cached, "refused": w.refused, "finished": w.finished})
        });
        json!({
            "folder": self.folder,
            "translations": self.translations,
            "translation_ms": round1(self.translation_ms),
            "steady_translations": self.steady.map(|s| s.0),
            "steady_translation_ms": self.steady.map(|s| round1(s.1)),
            "cached_false": self.cached_false,
            "warmer": w,
            "warm_cpu_ms_frame": self.warm_cpu.map(|c| round1(c.0)),
            "warm_cpu_core_pct": self.warm_cpu.map(|c| round1(c.1)),
            "cold": self.is_cold(),
            "cold_reason": self.cold_reason(),
        })
    }

    /// Back from [`CacheState::json`] (`None`: not an object, e.g. an older report's `null`).
    pub fn from_json(v: &Value) -> Option<CacheState> {
        let o = v.as_object().filter(|o| o.contains_key("translations"))?;
        let u = |k: &str| o.get(k).and_then(Value::as_u64).unwrap_or(0);
        let f = |k: &str| o.get(k).and_then(Value::as_f64);
        let warmer = o.get("warmer").filter(|w| w.is_object()).map(|w| {
            let g = |k: &str| w.get(k).and_then(Value::as_u64).unwrap_or(0);
            Warmer {
                done: g("done"),
                total: g("total"),
                translated: g("translated"),
                cached: g("cached"),
                refused: g("refused"),
                finished: w.get("finished").and_then(Value::as_bool).unwrap_or(false),
            }
        });
        Some(CacheState {
            folder: o.get("folder").and_then(Value::as_str).map(str::to_owned),
            translations: u("translations"),
            translation_ms: f("translation_ms").unwrap_or(0.0),
            steady: o.get("steady_translations").and_then(Value::as_u64).map(|n| (n, f("steady_translation_ms").unwrap_or(0.0))),
            cached_false: u("cached_false"),
            warmer,
            warm_cpu: f("warm_cpu_ms_frame").map(|ms| (ms, f("warm_cpu_core_pct").unwrap_or(0.0))),
        })
    }
}

impl Warmer {
    /// The words after `warm book `: `started|progress|finished done=.. total=.. translated=..`.
    fn from_line(tail: &str) -> Option<Warmer> {
        let kind = tail.split_ascii_whitespace().next()?;
        if !matches!(kind, "started" | "progress" | "finished") {
            return None;
        }
        let n = |k: &str| num(tail, k).map_or(0, |v| v as u64);
        Some(Warmer {
            done: n("done="),
            total: n("total="),
            translated: n("translated="),
            cached: n("cached="),
            refused: n("refused="),
            finished: kind == "finished",
        })
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// `pipeline-warm-*` threads of `perf.threads`: ms/frame and % of a core, summed.
fn warm_cpu(perf: &Value) -> Option<(f64, f64)> {
    let rows: Vec<&Value> = perf.get("threads")?.as_array()?.iter().filter(|t| t["name"].as_str().is_some_and(|n| n.starts_with(WARM_THREAD))).collect();
    if rows.is_empty() {
        return None;
    }
    let sum = |k: &str| rows.iter().filter_map(|t| t.get(k)?.as_f64()).sum::<f64>();
    Some((sum("ms_frame"), sum("core_pct")))
}

#[cfg(test)]
#[path = "cache_state_tests.rs"]
mod tests;
