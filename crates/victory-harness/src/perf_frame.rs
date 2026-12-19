//! The `perf frame` lines of a report: where one frame's wall time goes.
//!
//! The recorder's stage timers (`victory_gpu::counters::Stage`, written to
//! `VICTORY_COUNTERS` once a second) are read at every thread snapshot; the
//! difference between the first snapshot of the steady window and the last,
//! over the frames presented between them, is ms per frame per stage (summed
//! over threads, with the busiest thread named). Stages nest: `submit` holds
//! `submit_lock`, `slot_wait` and `execute`; `stamp` sits inside `table_stamp` (a root table scan,
//! memo hits included) or `publish`; `texture` inside `bind_placed`; `readable` (how far title memory
//! is readable: `maps::readable_end`) inside any of them and outside.

use crate::thread_cpu::Snap;

/// Stages shown, in this order (name in `counters`, label).
const STAGES: &[&str] = &[
    "submit", "submit_lock", "slot_wait", "execute", "timeline_wait", "fence_block", "pipe_wait", "guest_wait",
    "present", "publish", "gather", "bind_placed", "table_stamp", "stamp", "stamp_cbv", "view_decode", "texture", "image_create", "upload",
    "gpu_detile", "detile_run", "placed_cached", "placed_view", "slot_bind", "note_bound", "placed_map", "import", "readable",
];

#[derive(Clone, Debug, PartialEq)]
pub struct StageCost {
    pub stage: String,
    pub ms_frame: f64,
    pub calls_frame: f64,
    /// The thread with the most time in this stage, and its ms/frame.
    pub top: Option<(String, f64)>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameBudget {
    pub frames: f64,
    pub wall_ms: f64,
    pub gpu_ms: Option<f64>,
    pub stages: Vec<StageCost>,
}

/// `(sum_us, count)` of `t.<stage>.<thread>` in a snapshot.
fn cell(s: &Snap, stage: &str, thread: &str) -> (u64, u64) {
    let get = |what: &str| {
        let key = format!("t.{stage}.{thread}.{what}");
        s.stages.iter().find(|(k, _)| *k == key).map_or(0, |(_, v)| *v)
    };
    (get("sum_us"), get("count"))
}

/// Thread names that have `stage` in a snapshot.
fn threads_of(s: &Snap, stage: &str) -> Vec<String> {
    let prefix = format!("t.{stage}.");
    s.stages
        .iter()
        .filter_map(|(k, _)| k.strip_prefix(&prefix)?.strip_suffix(".sum_us"))
        .filter(|t| *t != "all")
        .map(str::to_owned)
        .collect()
}

/// The budget between two snapshots over `frames` presented frames.
pub fn compute(first: &Snap, last: &Snap, frames: f64, gpu_ms: Option<f64>) -> Option<FrameBudget> {
    let dt = last.unix - first.unix;
    if frames < 1.0 || dt <= 0.0 || last.stages.is_empty() {
        return None;
    }
    let mut out = FrameBudget { frames, wall_ms: dt * 1000.0 / frames, gpu_ms, stages: Vec::new() };
    for stage in STAGES {
        let (s1, c1) = cell(last, stage, "all");
        let (s0, c0) = cell(first, stage, "all");
        if s1 <= s0 {
            continue;
        }
        let top = threads_of(last, stage)
            .into_iter()
            .map(|t| {
                let d = cell(last, stage, &t).0.saturating_sub(cell(first, stage, &t).0);
                (t, d as f64 / 1000.0 / frames)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        out.stages.push(StageCost {
            stage: (*stage).to_owned(),
            ms_frame: (s1 - s0) as f64 / 1000.0 / frames,
            calls_frame: c1.saturating_sub(c0) as f64 / frames,
            top,
        });
    }
    Some(out)
}

impl FrameBudget {
    fn ms(&self, stage: &str) -> f64 {
        self.stages.iter().find(|s| s.stage == stage).map_or(0.0, |s| s.ms_frame)
    }

    /// `submit` less its three children: recording preparation, stream
    /// injection, bridge bookkeeping, all on the title's thread.
    pub fn submit_other_ms(&self) -> f64 {
        (self.ms("submit") - self.ms("submit_lock") - self.ms("slot_wait") - self.ms("execute")).max(0.0)
    }

    pub fn lines(&self) -> Vec<String> {
        self.lines_with_busy(None)
    }

    pub(crate) fn lines_with_busy(&self, busy_pct: Option<f64>) -> Vec<String> {
        let mut v = Vec::new();
        let gpu = match (self.gpu_ms, busy_pct) {
            // The GPU windows and the snapshots can straddle different
            // presents. Show the directly timed duty cycle where available.
            (_, Some(pct)) => format!("GPU busy {pct:.0}% in timestamp windows"),
            (Some(g), None) => format!(
                "GPU busy {g:.1} ({:.0}%), GPU idle {:.1}",
                100.0 * g / self.wall_ms.max(1e-9),
                (self.wall_ms - g).max(0.0)
            ),
            (None, None) => "GPU busy ? (no VICTORY_GPU_TIMESTAMPS windows)".to_owned(),
        };
        v.push(format!(
            "perf frame    wall {:.1} ms/frame over {:.0} frames ({:.2} fps): {gpu}",
            self.wall_ms,
            self.frames,
            1000.0 / self.wall_ms.max(1e-9)
        ));
        if self.stages.is_empty() {
            v.push("perf frame    no stage timers in counters (VICTORY_COUNTERS unset or too old)".to_owned());
            return v;
        }
        v.push(format!(
            "perf frame    submit thread: {:.1} in submit = lock {:.1} + slot-wait {:.1} + execute {:.1} + other {:.1} (ms/frame)",
            self.ms("submit"),
            self.ms("submit_lock"),
            self.ms("slot_wait"),
            self.ms("execute"),
            self.submit_other_ms()
        ));
        for s in &self.stages {
            let top = s.top.as_ref().map_or(String::new(), |(t, ms)| format!("  top {t} {ms:.1}"));
            v.push(format!("  frame {:<13} {:9.2} ms/frame  x{:<9.1} calls/frame{top}", s.stage, s.ms_frame, s.calls_frame));
        }
        v
    }

    pub fn json(&self) -> String {
        let n = |v: f64| if v.is_finite() { format!("{v:.3}") } else { "null".to_owned() };
        let st: Vec<String> = self
            .stages
            .iter()
            .map(|s| {
                let top = s.top.as_ref().map_or(String::new(), |(t, ms)| format!(",\"top\":{},\"top_ms\":{}", crate::report::json_quoted(t), n(*ms)));
                format!("{{\"stage\":\"{}\",\"ms_frame\":{},\"calls_frame\":{}{top}}}", s.stage, n(s.ms_frame), n(s.calls_frame))
            })
            .collect();
        format!(
            "{{\"frames\":{},\"wall_ms\":{},\"gpu_ms\":{},\"submit_other_ms\":{},\"stages\":[{}]}}",
            n(self.frames),
            n(self.wall_ms),
            self.gpu_ms.map_or("null".to_owned(), n),
            n(self.submit_other_ms()),
            st.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(unix: f64, kv: &[(&str, u64)]) -> Snap {
        Snap { unix, stages: kv.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect(), ..Snap::default() }
    }

    #[test]
    fn stages_are_deltas_per_frame_and_name_the_busiest_thread() {
        let a = snap(100.0, &[("t.submit.all.sum_us", 1_000_000), ("t.submit.all.count", 10), ("t.submit.guest-20.sum_us", 1_000_000)]);
        let b = snap(
            120.0,
            &[
                ("t.submit.all.sum_us", 11_000_000),
                ("t.submit.all.count", 30),
                ("t.submit.guest-20.sum_us", 9_000_000),
                ("t.submit.guest-3.sum_us", 2_000_000),
                ("t.execute.all.sum_us", 4_000_000),
                ("t.execute.all.count", 20),
                ("t.execute.guest-20.sum_us", 4_000_000),
            ],
        );
        let fb = compute(&a, &b, 20.0, Some(300.0)).unwrap();
        assert!((fb.wall_ms - 1000.0).abs() < 1e-9);
        let submit = &fb.stages[0];
        assert_eq!(submit.stage, "submit");
        assert!((submit.ms_frame - 500.0).abs() < 1e-9, "{submit:?}");
        assert!((submit.calls_frame - 1.0).abs() < 1e-9);
        assert_eq!(submit.top.as_ref().unwrap().0, "guest-20");
        assert!((submit.top.as_ref().unwrap().1 - 400.0).abs() < 1e-9);
        // 500 in submit, 200 of it in execute (stage absent in `a`: counts from 0 -> 4 s over 20 frames).
        assert!((fb.submit_other_ms() - 300.0).abs() < 1e-9);
        let text = fb.lines().join("\n");
        assert!(text.contains("GPU busy 300.0 (30%), GPU idle 700.0"), "{text}");
        assert!(fb.lines_with_busy(Some(42.0))[0].contains("GPU busy 42% in timestamp windows"));
        assert!(text.contains("other 300.0"), "{text}");
        assert!(fb.json().contains("\"submit_other_ms\":300.000"));
    }

    #[test]
    fn no_frames_or_no_timers_is_no_budget() {
        let a = snap(0.0, &[]);
        let b = snap(10.0, &[("t.submit.all.sum_us", 5)]);
        assert!(compute(&a, &b, 0.0, None).is_none());
        assert!(compute(&a, &snap(10.0, &[]), 10.0, None).is_none());
    }
}
