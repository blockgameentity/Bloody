//! The `score` lines at the top of `report.txt`: the FPS race in two lines.
//!
//! Steady fps and how far 300 fps is, what bounds the frame (GPU busy under
//! [`GPU_BOUND_PCT`] = CPU-bound) and the culprit: the biggest CPU bucket of the
//! `perf frame` stage timers when CPU-bound (waits left out: a thread waiting
//! on the GPU or on a job is not the CPU cost), the biggest `perf gpu`
//! pipeline when GPU-bound. Also the critical-path CPU thread (the submit
//! thread, else the busiest title thread) and GPU ms/frame.
//!
//! Built from the `perf` object of a `report.json` (this run's, or any older
//! one), so `--vs`, `--history` and `--rereport` read old runs the same way.

use serde_json::Value;

/// The goal: frames per second on the RTX 4090.
pub const TARGET_FPS: f64 = 300.0;
/// GPU busy (% of the frame's wall time) at or above which a frame is GPU-bound.
pub const GPU_BOUND_PCT: f64 = 80.0;
/// Stage timers that time a wait, not CPU work.
const WAITS: &[&str] = &["submit_lock", "slot_wait", "timeline_wait", "fence_block", "pipe_wait", "guest_wait"];
/// Stages timed inside another (`perf_frame`): the culprit names the inner one too.
const NESTED: &[(&str, &[&str])] = &[
    ("bind_placed", &["stamp", "texture"]),
    ("texture", &["image_create", "upload"]),
    ("table_stamp", &["stamp", "stamp_cbv", "readable"]),
    ("stamp", &["readable"]),
];
/// Thread names of the title's own threads (the critical path's candidates).
const TITLE_THREADS: &[&str] = &["guest-", "title-"];

#[derive(Clone, Debug, PartialEq)]
pub struct Bucket {
    pub stage: String,
    pub ms: f64,
    /// The thread with most of it, when the report says.
    pub top: Option<(String, f64)>,
    /// Its biggest nested stage when that holds half of it or more (`bind_placed` -> `stamp`).
    pub inner: Option<(String, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    Cpu,
    Gpu,
    Unknown,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scoreboard {
    pub fps: Option<f64>,
    pub frame_ms: Option<f64>,
    /// Critical-path thread: name, ms/frame of CPU, % of a core.
    pub cpu_thread: Option<(String, f64, f64)>,
    pub gpu_ms: Option<f64>,
    pub gpu_busy: Option<f64>,
    pub cpu_top: Option<Bucket>,
    /// Biggest GPU pipeline: label, ms/frame.
    pub gpu_top: Option<(String, f64)>,
    /// Why there is no GPU time (`no VICTORY_GPU_TIMESTAMPS`), when there is none.
    pub gpu_why: Option<String>,
    /// Run validity (lit world, pipeline coverage, verdict) for win guarding.
    pub health: crate::score_valid::RunHealth,
    /// Was the SPIR-V cache warm (`cache_state`): the `cache` line and the `(cold cache)` mark.
    pub cache: Option<crate::cache_state::CacheState>,
}

/// Why a report has no GPU ms/frame: `perf.gpu_blocks_all` (newer reports) and the overrides banner.
fn gpu_why(root: &Value, perf: &Value) -> String {
    let timestamps_on = root
        .get("overrides")
        .and_then(Value::as_array)
        .is_some_and(|l| l.iter().any(|e| e.as_str() == Some("VICTORY_GPU_TIMESTAMPS=1")));
    if perf.get("gpu_blocks_all").and_then(Value::as_u64).is_some_and(|n| n > 0) {
        "no timestamp window inside the steady window".to_owned()
    } else if timestamps_on {
        "VICTORY_GPU_TIMESTAMPS=1 but the log has no timestamp window".to_owned()
    } else {
        "no VICTORY_GPU_TIMESTAMPS".to_owned()
    }
}

fn f(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64).filter(|x| x.is_finite())
}

fn biggest_cpu_bucket(frame: &Value) -> Option<Bucket> {
    let stages = frame.get("stages")?.as_array()?;
    let ms = |name: &str| stages.iter().find(|s| s["stage"] == name).and_then(|s| f(s, "ms_frame")).unwrap_or(0.0);
    stages
        .iter()
        .filter_map(|s| {
            let stage = s.get("stage")?.as_str()?;
            if WAITS.contains(&stage) {
                return None;
            }
            let top = s.get("top").and_then(Value::as_str).map(|t| (t.to_owned(), f(s, "top_ms").unwrap_or(f64::NAN)));
            let (stage, v) = if stage == "submit" {
                ("submit (own)", (ms("submit") - ms("submit_lock") - ms("slot_wait") - ms("execute")).max(0.0))
            } else {
                (stage, f(s, "ms_frame")?)
            };
            Some(Bucket { stage: stage.to_owned(), ms: v, top, inner: None })
        })
        .max_by(|a, b| a.ms.total_cmp(&b.ms))
        .map(|mut b| {
            let kids = NESTED.iter().find(|(p, _)| *p == b.stage).map_or(&[][..], |(_, k)| *k);
            b.inner = kids.iter().map(|k| ((*k).to_owned(), ms(k))).filter(|(_, v)| *v >= 0.5 * b.ms).max_by(|a, c| a.1.total_cmp(&c.1));
            b
        })
}

fn critical_thread(perf: &Value) -> Option<(String, f64, f64)> {
    let threads = perf.get("threads")?.as_array()?;
    let submit_top = perf
        .pointer("/frame/stages")
        .and_then(Value::as_array)
        .and_then(|s| s.iter().find(|s| s["stage"] == "submit"))
        .and_then(|s| s.get("top")?.as_str());
    let cell = |t: &Value| Some((t.get("name")?.as_str()?.to_owned(), f(t, "ms_frame")?, f(t, "core_pct").unwrap_or(f64::NAN)));
    if let Some(name) = submit_top
        && let Some(t) = threads.iter().find(|t| t["name"] == name)
    {
        return cell(t);
    }
    threads
        .iter()
        .filter(|t| t["name"].as_str().is_some_and(|n| TITLE_THREADS.iter().any(|p| n.starts_with(p))))
        .filter_map(cell)
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

impl Scoreboard {
    /// From a `report.json` root (or any object holding its `perf`).
    pub fn from_json(root: &Value) -> Option<Scoreboard> {
        let perf = root.get("perf").filter(|p| p.is_object())?;
        let fps = f(perf, "steady_fps").or_else(|| Some(f(perf, "steady_frames")? / f(perf, "steady_s")?)).filter(|x| *x > 0.0);
        let frame = perf.get("frame").filter(|v| v.is_object());
        let wall = frame.and_then(|fr| f(fr, "wall_ms"));
        let gpu_ms = f(perf, "gpu_ms_frame").or_else(|| frame.and_then(|fr| f(fr, "gpu_ms")));
        // Timestamp windows and CPU snapshots can cover different frames.
        // Only reconstruct utilization for older reports without timestamps.
        let gpu_busy = f(perf, "gpu_busy_pct").or_else(|| {
            let w = wall.filter(|&w| w > 0.0)?;
            Some(100.0 * f(frame?, "gpu_ms")? / w)
        });
        let gpu_top = perf.get("pipelines").and_then(Value::as_array).and_then(|l| {
            l.iter()
                .filter(|p| !crate::pipe_key::components(p["key"].as_str().unwrap_or("")).is_empty())
                .find_map(|p| Some((p.get("label")?.as_str()?.to_owned(), f(p, "ms_frame")?)))
        });
        let gpu_why = gpu_ms.is_none().then(|| gpu_why(root, perf));
        Some(Scoreboard {
            fps,
            frame_ms: wall.or_else(|| fps.map(|x| 1000.0 / x)),
            cpu_thread: critical_thread(perf),
            gpu_ms,
            gpu_busy,
            cpu_top: frame.and_then(biggest_cpu_bucket),
            gpu_top,
            gpu_why,
            health: crate::score_valid::RunHealth::from_json(root),
            cache: root.get("cache").and_then(crate::cache_state::CacheState::from_json),
        })
    }

    pub fn bound(&self) -> Bound {
        match self.gpu_busy {
            Some(b) if b >= GPU_BOUND_PCT => Bound::Gpu,
            Some(_) => Bound::Cpu,
            None => Bound::Unknown,
        }
    }

    pub fn bound_name(&self) -> &'static str {
        match self.bound() {
            Bound::Cpu => "CPU-bound",
            Bound::Gpu => "GPU-bound",
            Bound::Unknown => "bound unknown",
        }
    }

    /// Why the score is no win; a cold cache is not in it (see [`Self::cold_reason`]).
    pub fn invalid_reason(&self) -> Option<String> {
        self.health.warm_invalid_reason()
    }

    /// Why the run's numbers include shader translation (`None`: warm, or not measured).
    pub fn cold_reason(&self) -> Option<String> {
        self.health.cold_cache.clone()
    }

    /// How many times faster a frame has to get for [`TARGET_FPS`] (`None` when invalid).
    pub fn to_go(&self) -> Option<f64> {
        if self.invalid_reason().is_some() {
            return None;
        }
        self.fps.map(|x| TARGET_FPS / x)
    }

    /// `stamp 615.7 ms/frame (guest-32 511.8)` or `37.7 ms/frame 3476ab18 smh_sim_1:CS_X`.
    pub fn culprit(&self) -> Option<String> {
        match self.bound() {
            Bound::Gpu => self.gpu_top.as_ref().map(|(l, ms)| format!("{ms:.1} ms/frame {}", crate::pipe_key::short(l))),
            _ => self.cpu_top.as_ref().map(|b| {
                let top = b.top.as_ref().filter(|t| t.1.is_finite()).map_or(String::new(), |(t, ms)| format!(" ({t} {ms:.1})"));
                let inner = b.inner.as_ref().map_or(String::new(), |(s, ms)| format!(", {s} {ms:.1} of it"));
                format!("{} {:.1} ms/frame{inner}{top}", b.stage, b.ms)
            }),
        }
    }

    pub fn lines(&self) -> Vec<String> {
        let Some(fps) = self.fps else {
            let mut out = vec!["score         no steady window with frames (no score)".to_owned()];
            out.extend(self.cache.as_ref().map(crate::cache_state::CacheState::line));
            return out;
        };
        let why = self.gpu_why.as_deref().unwrap_or("not measured");
        let busy = self.gpu_busy.map_or_else(|| format!("GPU busy n/a: {why}"), |b| format!("GPU busy {b:.0}%"));
        let cpu = self.cpu_thread.as_ref().map_or_else(
            || "CPU n/a (no per-thread CPU samples)".to_owned(),
            |(n, ms, core)| format!("CPU {n} {ms:.1} ms/frame ({core:.0}% core)"),
        );
        let top_cpu = self.cpu_top.as_ref().map_or_else(|| "?".to_owned(), |b| format!("{} {:.1}", b.stage, b.ms));
        let top_gpu = self.gpu_top.as_ref().map_or_else(|| format!("n/a ({why})"), |(l, ms)| format!("{ms:.1} ms {}", crate::pipe_key::short(l)));
        let gpu_ms = self.gpu_ms.filter(|v| v.is_finite()).map_or_else(|| format!("GPU ms/frame n/a ({why})"), |v| format!("GPU {v:.1} ms/frame"));
        let race = match self.invalid_reason() {
            Some(why) => format!("INVALID: {why} (no {TARGET_FPS:.0} fps win)"),
            None => format!("{TARGET_FPS:.0} fps is x{:.0} to go", self.to_go().unwrap_or(f64::NAN)),
        };
        let cold = if self.cold_reason().is_some() { " (cold cache)" } else { "" };
        let mut out = vec![
            format!(
                "score         {} fps steady{cold}, {race} | {} ({busy}): {}",
                fmt_fps(fps),
                self.bound_name(),
                self.culprit().unwrap_or_else(|| "?".to_owned())
            ),
            format!(
                "score         frame {} ms | {cpu} | {gpu_ms} | top CPU {top_cpu} | top GPU {top_gpu}",
                opt(self.frame_ms, 1)
            ),
        ];
        out.extend(self.cache.as_ref().map(crate::cache_state::CacheState::line));
        out
    }

    pub fn json(&self) -> String {
        let n = |v: Option<f64>| v.filter(|v| v.is_finite()).map_or_else(|| "null".to_owned(), |v| format!("{v:.4}"));
        let q = |v: Option<&str>| v.map_or_else(|| "null".to_owned(), crate::report::json_quoted);
        let invalid = self.invalid_reason();
        format!(
            "{{\"fps\":{},\"to_go\":{},\"frame_ms\":{},\"cpu_thread\":{},\"cpu_ms\":{},\"cpu_core_pct\":{},\"gpu_ms\":{},\"gpu_busy\":{},\"bound\":{},\"culprit\":{},\"cpu_top\":{},\"cpu_top_ms\":{},\"gpu_top\":{},\"gpu_top_ms\":{},\"valid\":{},\"invalid\":{}}}",
            n(self.fps),
            n(self.to_go()),
            n(self.frame_ms),
            q(self.cpu_thread.as_ref().map(|t| t.0.as_str())),
            n(self.cpu_thread.as_ref().map(|t| t.1)),
            n(self.cpu_thread.as_ref().map(|t| t.2)),
            n(self.gpu_ms),
            n(self.gpu_busy),
            q(Some(self.bound_name())),
            q(self.culprit().as_deref()),
            q(self.cpu_top.as_ref().map(|b| b.stage.as_str())),
            n(self.cpu_top.as_ref().map(|b| b.ms)),
            q(self.gpu_top.as_ref().map(|g| g.0.as_str())),
            n(self.gpu_top.as_ref().map(|g| g.1)),
            invalid.is_none(),
            q(invalid.as_deref()),
        )
    }
}

/// Two decimals under 10 fps (where the race is today), one above.
pub fn fmt_fps(fps: f64) -> String {
    if fps < 10.0 { format!("{fps:.2}") } else { format!("{fps:.1}") }
}

fn opt(v: Option<f64>, digits: usize) -> String {
    v.filter(|v| v.is_finite()).map_or_else(|| "?".to_owned(), |v| format!("{v:.digits$}"))
}

/// `delta score  :` against a previous `report.json` (its `perf`, so any old report works).
pub fn vs_line(prev_root: &Value, now: &Scoreboard) -> Option<String> {
    let prev = Scoreboard::from_json(prev_root)?;
    let (Some(a), Some(b)) = (prev.fps, now.fps) else { return None };
    let ms = |v: Option<f64>| opt(v, 1);
    let mut cells = Vec::new();
    if let Some(why) = crate::score_valid::compare_invalid(&prev.health, &now.health) {
        let speedup = crate::score_valid::is_apparent_speedup(prev.fps, now.fps, prev.gpu_ms, now.gpu_ms);
        cells.push(crate::score_valid::invalid_label(speedup, &why));
        cells.push(format!("fps {} -> {} (x{:.2}, invalid)", fmt_fps(a), fmt_fps(b), b / a));
    } else {
        cells.push(format!("fps {} -> {} (x{:.2})", fmt_fps(a), fmt_fps(b), b / a));
        cells.push(format!("to go x{:.0} -> x{:.0}", TARGET_FPS / a, TARGET_FPS / b));
    }
    let (pt, nt) = (prev.cpu_thread.as_ref(), now.cpu_thread.as_ref());
    if pt.is_some() || nt.is_some() {
        let name = nt.or(pt).map_or("?", |t| t.0.as_str());
        cells.push(format!("CPU {name} {} -> {} ms", ms(pt.map(|t| t.1)), ms(nt.map(|t| t.1))));
    }
    cells.push(format!("GPU {} -> {} ms", ms(prev.gpu_ms), ms(now.gpu_ms)));
    cells.push(format!("busy {}% -> {}%", opt(prev.gpu_busy, 0), opt(now.gpu_busy, 0)));
    cells.push(format!("{} -> {}", prev.bound_name(), now.bound_name()));
    match (&prev.cpu_top, &now.cpu_top) {
        (Some(p), Some(n)) if p.stage == n.stage => cells.push(format!("{} {:.1} -> {:.1} ms", n.stage, p.ms, n.ms)),
        (Some(p), Some(n)) => cells.push(format!("top CPU {} {:.1} -> {} {:.1} ms", p.stage, p.ms, n.stage, n.ms)),
        _ => {}
    }
    Some(format!("delta score  : {}", cells.join(" | ")))
}

#[cfg(test)]
#[path = "scoreboard_tests.rs"]
mod tests;
