//! Value waits the title makes with `Sleep(0)` (`Kind::Spin`) matched to the writes of ours they wait for
//! (`Kind::ValueWrite`), and the `perf crit` line that names them.
//!
//! A spin is a thread re-reading a 64-bit counter and yielding until `counter - target` has bit 55 clear (the title's own
//! test, `game_scarlett_master.exe+0x4fb0bf0`). It ends at the first write to the counter's address whose value passes
//! that test: that write is the signal, its thread the waker, and a write made inside a fence publication (our GPU
//! completion path) makes the spin a wait for the GPU.

use std::collections::HashMap;

use super::model::{Model, Th, Wait, WaitKind};
use super::walk::FramePath;
use super::Analysis;

/// Who ended a spin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpinWho {
    /// No write to the address that reaches the target is in the trace.
    #[default]
    None,
    /// A fence publication: the GPU had reached the value.
    Gpu,
    /// A write of another thread (index into [`Model::threads`]): a queue `Signal` or a label write at issue.
    Thread(usize),
}

/// What a spin wait waited on.
#[derive(Clone, Debug, Default)]
pub struct SpinInfo {
    pub addr: u64,
    pub target: u64,
    /// `Sleep(0)` calls the run made.
    pub calls: u64,
    pub who: SpinWho,
}

/// One write of ours to memory the title polls.
#[derive(Clone, Copy, Debug)]
pub struct ValueWrite {
    pub t: u64,
    pub addr: u64,
    pub value: u64,
    pub th: usize,
    pub gpu: bool,
}

/// Counts for the report line.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpinStats {
    pub runs: usize,
    pub calls: u64,
    pub matched: usize,
    pub writes: usize,
}

/// Two runs of one loop at most this far apart (a thread descheduled in between) are one wait.
const MERGE_GAP_NS: u64 = 2_000_000;
/// A write may be stamped this long before the spin's first call (clock jitter) and this long after its last.
const SLACK_BEFORE_NS: u64 = 20_000;
const SLACK_AFTER_NS: u64 = 100_000;

/// The title's test: `counter - target` has bit 55 clear.
pub fn reached(value: u64, target: u64) -> bool {
    value.wrapping_sub(target) & (1 << 55) == 0
}

fn same_loop(a: &Wait, b: &Wait) -> bool {
    match (&a.spin, &b.spin) {
        (Some(x), Some(y)) => a.site == b.site && x.addr == y.addr && x.target == y.target,
        _ => false,
    }
}

/// Folds consecutive runs of one loop (the thread was descheduled between two) into one wait. `waits` is in end order.
fn merge(waits: Vec<Wait>) -> Vec<Wait> {
    let mut out: Vec<Wait> = Vec::with_capacity(waits.len());
    for w in waits {
        match out.last_mut() {
            Some(prev) if same_loop(prev, &w) && w.begin.saturating_sub(prev.end) <= MERGE_GAP_NS => {
                prev.end = prev.end.max(w.end);
                if let (Some(p), Some(n)) = (prev.spin.as_mut(), w.spin.as_ref()) {
                    p.calls += n.calls;
                }
            }
            _ => out.push(w),
        }
    }
    out
}

/// Merges the runs of every thread and names the writer of each spin.
pub fn resolve(model: &mut Model, writes: Vec<ValueWrite>) {
    let mut stats = SpinStats { writes: writes.len(), ..SpinStats::default() };
    let mut by_addr: HashMap<u64, Vec<ValueWrite>> = HashMap::new();
    for w in writes {
        by_addr.entry(w.addr).or_default().push(w);
    }
    by_addr.values_mut().for_each(|v| v.sort_by_key(|w| w.t));
    for (i, th) in model.threads.iter_mut().enumerate() {
        if !th.waits.iter().any(|w| w.kind == WaitKind::Spin) {
            continue;
        }
        th.waits = merge(std::mem::take(&mut th.waits));
        for w in th.waits.iter_mut().filter(|w| w.kind == WaitKind::Spin) {
            let Some(spin) = w.spin.as_mut() else { continue };
            stats.runs += 1;
            stats.calls += spin.calls;
            let found = by_addr.get(&spin.addr).and_then(|v| {
                v.iter().find(|x| x.t + SLACK_BEFORE_NS >= w.begin && x.t <= w.end + SLACK_AFTER_NS && reached(x.value, spin.target))
            });
            if let Some(x) = found.filter(|x| x.th != i) {
                stats.matched += 1;
                spin.who = if x.gpu { SpinWho::Gpu } else { SpinWho::Thread(x.th) };
                (w.waker, w.signal_ns, w.fence) = (Some(x.th), x.t, x.gpu);
            }
        }
    }
    model.spin_stats = stats;
}

impl FramePath {
    /// Notes the part of a spin wait that lies on the path (`ns` of its `[begin, end]`).
    pub(super) fn note_spin(&mut self, th: usize, w: &Wait, ns: u64) {
        let Some(s) = &w.spin else { return };
        let whole = w.end.saturating_sub(w.begin).max(1) as f64;
        let row = self.spins.entry((th, w.site, s.who)).or_default();
        row[0] += ns as f64;
        row[1] += s.calls as f64 * (ns as f64 / whole).min(1.0);
    }
}

impl Th {
    #[cfg(test)]
    pub fn spin_waits(&self) -> Vec<&Wait> {
        self.waits.iter().filter(|w| w.kind == WaitKind::Spin).collect()
    }
}

impl Analysis {
    fn who_text(&self, who: SpinWho) -> String {
        match who {
            SpinWho::None => "no write to the address seen (its writer is not recorded)".to_owned(),
            SpinWho::Gpu => "a GPU completion (fence publication)".to_owned(),
            SpinWho::Thread(t) => format!("a write of {}", self.role(t)),
        }
    }

    /// The `perf crit` lines of the title's `Sleep(0)` value waits.
    pub(super) fn spin_lines(&self, n: usize) -> Vec<String> {
        let s = self.model.spin_stats;
        if s.runs == 0 {
            return Vec::new();
        }
        let mut agg: HashMap<(String, u64, SpinWho), [f64; 2]> = HashMap::new();
        for f in &self.frames {
            for (&(th, site, who), v) in &f.spins {
                let row = agg.entry((self.role(th).to_owned(), site, who)).or_default();
                row[0] += v[0];
                row[1] += v[1];
            }
        }
        let mut rows: Vec<_> = agg.into_iter().collect();
        rows.sort_by(|a, b| b.1[0].total_cmp(&a.1[0]).then_with(|| (&a.0.0, a.0.1).cmp(&(&b.0.0, b.0.1))));
        let n = n as f64;
        let list: Vec<String> = rows
            .iter()
            .take(6)
            .map(|((role, site, who), v)| format!("{role} {} {:.2} ms/frame over {:.0} calls, ended by {}", self.caller_text(*site), v[0] / n / 1e6, v[1] / n, self.who_text(*who)))
            .collect();
        let mut out = Vec::new();
        if !list.is_empty() {
            out.push(format!("perf crit     the title's Sleep(0) value waits on the path (its wait for a counter to reach a target): {}", list.join("; ")));
        }
        out.push(format!(
            "perf crit     value spins in the trace: {} runs, {} Sleep(0) calls, {} matched to a write of ours ({} value writes recorded)",
            s.runs, s.calls, s.matched, s.writes
        ));
        out
    }
}
