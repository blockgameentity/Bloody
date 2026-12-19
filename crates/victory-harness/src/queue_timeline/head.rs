//! Where the title's thread spends its time inside `ExecuteCommandLists`, before a submission is
//! queued: the `H` lines of `victory_gpu::queue_timeline::HeadClock`, joined to the `C` lines
//! (the whole call) by the call's entry time.
//!
//! `perf queue` already says how long the title's own thread was inside the call and how much of
//! it was the call's "head" (everything before the lane-turn wait); this splits that into the
//! list-to-stream copy, the root-table publish, the per-list pipeline state and the lane/value-wait
//! plan, and calls the rest (queue hand-over, and for an inline issue the slot wait and recording)
//! `rest`. `VICTORY_SUBMIT_ASYNC` moves only `rest` off the title's thread.

use std::collections::HashMap;

/// Per-frame ms of each part of the calls that carry an `H` line.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HeadSplit {
    pub calls: usize,
    pub call_ms: f64,
    pub streams_ms: f64,
    pub publish_ms: f64,
    pub inject_ms: f64,
    pub plan_ms: f64,
    /// Calls whose own part (`H` sum) is over 5 ms, and their summed call time.
    pub long_calls: usize,
    pub long_call_ms: f64,
}

impl HeadSplit {
    /// The share of the calls' time that is not the call-side half: what an async issue can move.
    pub fn rest_ms(&self) -> f64 {
        (self.call_ms - self.streams_ms - self.publish_ms - self.inject_ms - self.plan_ms).max(0.0)
    }

    /// The `perf queue` line, `None` when the run kept no `H` lines.
    pub fn line(&self, frames: f64) -> Option<String> {
        if self.calls == 0 || frames < 1.0 {
            return None;
        }
        let f = |v: f64| format!("{:.1}", v / frames);
        Some(format!(
            "perf queue    call-side split of the title's {} ms/frame in {} calls: list streams {} + root publish {} + pipeline inject {} + lane/value-wait plan {} | rest {} (queue hand-over, and for inline issues slot wait + recording: what VICTORY_SUBMIT_ASYNC moves) | {} calls over 5 ms of their own = {} ms/frame",
            f(self.call_ms),
            self.calls,
            f(self.streams_ms),
            f(self.publish_ms),
            f(self.inject_ms),
            f(self.plan_ms),
            f(self.rest_ms()),
            f(self.long_calls as f64),
            f(self.long_call_ms),
        ))
    }
}

/// Reads the `H` lines (and their `C` lines) of `text` whose entry time `selected` admits.
pub fn analyze(text: &str, selected: impl Fn(u64) -> bool) -> HeadSplit {
    let mut calls: HashMap<u64, u64> = HashMap::new();
    let mut heads: Vec<(u64, [u64; 4])> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_ascii_whitespace().collect();
        let num = |i: usize| f.get(i).and_then(|s| s.parse::<u64>().ok());
        match f.first().copied() {
            Some("C") if f.len() >= 3 => {
                if let (Some(enter), Some(call)) = (num(1), num(2)) {
                    calls.insert(enter, call);
                }
            }
            Some("H") if f.len() >= 6 => {
                if let (Some(enter), Some(a), Some(b), Some(c), Some(d)) = (num(1), num(2), num(3), num(4), num(5))
                    && selected(enter)
                {
                    heads.push((enter, [a, b, c, d]));
                }
            }
            _ => {}
        }
    }
    let mut out = HeadSplit::default();
    for (enter, [a, b, c, d]) in heads {
        let Some(&call) = calls.get(&enter) else { continue };
        out.calls += 1;
        out.call_ms += call as f64 / 1e3;
        out.streams_ms += a as f64 / 1e3;
        out.publish_ms += b as f64 / 1e3;
        out.inject_ms += c as f64 / 1e3;
        out.plan_ms += d as f64 / 1e3;
        if a + b + c + d > 5_000 {
            out.long_calls += 1;
            out.long_call_ms += call as f64 / 1e3;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::analyze;

    #[test]
    fn the_split_joins_h_to_c_and_calls_the_remainder_rest() {
        let t = "H 1000000 100 200 300 400\nC 1000000 5000\n\
                 H 2000000 10000 0 0 1000\nC 2000000 30000\n\
                 H 3000000 1 1 1 1\n\
                 C 9000000 99\nH 9000000 1 1 1 1\n";
        let s = analyze(t, |us| us < 5_000_000);
        // The call with no `C` line (3000000) and the one outside the window are left out.
        assert_eq!(s.calls, 2);
        assert!((s.call_ms - 35.0).abs() < 1e-9, "{s:?}");
        assert!((s.streams_ms - 10.1).abs() < 1e-9 && (s.plan_ms - 1.4).abs() < 1e-9, "{s:?}");
        assert!((s.rest_ms() - (35.0 - 10.1 - 0.2 - 0.3 - 1.4)).abs() < 1e-9, "{s:?}");
        assert_eq!((s.long_calls, s.long_call_ms), (1, 30.0));
        let line = s.line(2.0).unwrap();
        assert!(line.contains("17.5 ms/frame in 2 calls") && line.contains("list streams 5.0"), "{line}");
    }

    #[test]
    fn a_run_without_h_lines_says_nothing() {
        let s = analyze("C 1 2\nS g 1 1 0 0 1 0\n", |_| true);
        assert_eq!(s.calls, 0);
        assert!(s.line(10.0).is_none());
    }
}
