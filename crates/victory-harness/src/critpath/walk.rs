//! The walk back from a present along the chain of waits.
//!
//! Standing on a thread at time `t`, the thread was either running (its pieces say doing what) or blocked
//! in a wait that ended at or before `t`. Running time is charged to the thread. At a wait that a signal
//! ended, the path jumps to the signalling thread at the signal's time (the wake latency in between is its
//! own category); a wait for the GPU (the signal was our fence publication) is charged to the GPU and the
//! path goes on from where the wait began, on the same thread, as the thread that waits for a fence is
//! the one that submitted the work; a timeout or a sleep is charged as such and stays; a wait with no
//! waker seen stays too. The path is conserved: what is charged adds up to the frame's length.

use std::collections::HashMap;

use super::model::{Model, WaitKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Cat {
    /// Title code: running outside our hooks.
    Title,
    /// One of our hook families.
    Hook(u16),
    /// Waiting on the GPU, whole (no GPU timeline to split it by).
    GpuWait,
    /// ... while the GPU was busy / idle.
    GpuBusy,
    GpuIdle,
    /// Signal to wake: the latency between the waker's signal and the waiter running again.
    Wake,
    /// A `Sleep` or a wait that ran out of time.
    Sleep,
    /// Blocked, and no waker was seen.
    WaitUnknown,
}

#[derive(Default, Debug)]
pub struct FramePath {
    pub frame: u64,
    pub len: u64,
    pub by: HashMap<(usize, Cat), u64>,
    /// `(thread, category, site)`: the finer rows the top-segments list is made of.
    pub seg: HashMap<(usize, Cat, u64), u64>,
    /// `(thread, span family)` -> [wall ns on the path, ns of it whose span carried scheduler accounting, running ns,
    /// runnable ns] over the exact spans on the path (blocked = known - running - runnable).
    pub sched: HashMap<(usize, u16), [u64; 4]>,
    pub jumps: usize,
}

pub struct Walker<'a> {
    pub model: &'a Model,
    /// Sorted, merged GPU busy intervals in trace ns (empty = no GPU timeline).
    pub gpu_busy: &'a [(u64, u64)],
    pub gpu_wait_families: &'a [u16],
}

const MAX_STEPS: usize = 200_000;

impl Walker<'_> {
    pub fn frame(&self, frame: u64, thread: usize, t_end: u64, t_stop: u64) -> FramePath {
        let mut out = FramePath { frame, len: t_end.saturating_sub(t_stop), ..FramePath::default() };
        let (mut th, mut t, mut ctx, mut stuck) = (thread, t_end, 0u64, 0usize);
        for _ in 0..MAX_STEPS {
            if t <= t_stop {
                return out;
            }
            let waits = &self.model.threads[th].waits;
            let i = waits.partition_point(|w| w.end <= t);
            let wait = i.checked_sub(1).map(|i| &waits[i]).filter(|w| w.end > t_stop);
            let from = wait.map_or(t_stop, |w| w.end);
            if t > from {
                self.run(&mut out, th, from, t, ctx);
                t = from;
            }
            let Some(w) = wait else { return out };
            let begin = w.begin.max(t_stop);
            let before = t;
            match w.kind {
                WaitKind::Sleep | WaitKind::TimedOut => {
                    out.add(th, Cat::Sleep, begin, w.end, w.site);
                    (t, ctx) = (begin, w.site);
                }
                WaitKind::Object => match w.waker.filter(|_| w.signal_ns != 0) {
                    Some(waker) => {
                        let s = w.signal_ns.clamp(begin, w.end);
                        out.add(th, Cat::Wake, s, w.end, w.site);
                        if w.fence {
                            self.gpu_wait(&mut out, th, begin, s, w.site);
                            (t, ctx) = (begin, w.site);
                        } else {
                            out.jumps += 1;
                            (th, t, ctx) = (waker, s, 0);
                        }
                    }
                    None => {
                        out.add(th, Cat::WaitUnknown, begin, w.end, w.site);
                        (t, ctx) = (begin, w.site);
                    }
                },
            }
            // Two threads that wake each other at the same instant would loop here.
            stuck = if t >= before { stuck + 1 } else { 0 };
            if stuck > 16 {
                out.add(th, Cat::WaitUnknown, t_stop, t, 0);
                return out;
            }
        }
        out.add(th, Cat::WaitUnknown, t_stop, t, 0);
        out
    }

    /// Charges the running time of `th` in `[a, b)`.
    fn run(&self, out: &mut FramePath, th: usize, a: u64, b: u64, ctx: u64) {
        let pieces = &self.model.threads[th].pieces;
        let mut pos = a;
        let mut i = pieces.partition_point(|p| p.t1 <= a);
        while pos < b {
            let Some(p) = pieces.get(i).filter(|p| p.t0 < b) else {
                out.add(th, Cat::Title, pos, b, ctx);
                return;
            };
            if p.t0 > pos {
                out.add(th, Cat::Title, pos, p.t0, ctx);
                pos = p.t0;
            }
            let end = p.t1.min(b);
            if let Some(f) = p.exact {
                if self.gpu_wait_families.contains(&f) {
                    self.gpu_wait(out, th, pos, end, u64::from(f));
                } else {
                    out.add(th, Cat::Hook(f), pos, end, 0);
                    out.add_sched(th, f, end - pos, p.sched);
                }
            } else {
                let len = end - pos;
                let mut used = 0u64;
                for &(f, share) in &p.mix {
                    let ns = (len as f64 * share) as u64;
                    out.add_ns(th, Cat::Hook(f), ns, 0);
                    used += ns;
                }
                out.add_ns(th, Cat::Title, len - used.min(len), ctx);
            }
            pos = end;
            i += 1;
        }
    }

    /// Charges `[a, b)` as waiting for the GPU, split by the GPU timeline when there is one.
    fn gpu_wait(&self, out: &mut FramePath, th: usize, a: u64, b: u64, site: u64) {
        if self.gpu_busy.is_empty() {
            return out.add(th, Cat::GpuWait, a, b, site);
        }
        let mut busy = 0u64;
        let mut i = self.gpu_busy.partition_point(|iv| iv.1 <= a);
        while let Some(&(s, e)) = self.gpu_busy.get(i).filter(|iv| iv.0 < b) {
            busy += e.min(b) - s.max(a);
            i += 1;
        }
        out.add_ns(th, Cat::GpuBusy, busy, site);
        out.add_ns(th, Cat::GpuIdle, (b - a) - busy, site);
    }
}

impl FramePath {
    fn add_sched(&mut self, th: usize, family: u16, ns: u64, shares: Option<(f64, f64)>) {
        let row = self.sched.entry((th, family)).or_default();
        row[0] += ns;
        if let Some((run, runnable)) = shares {
            row[1] += ns;
            row[2] += (ns as f64 * run) as u64;
            row[3] += (ns as f64 * runnable) as u64;
        }
    }

    fn add(&mut self, th: usize, cat: Cat, a: u64, b: u64, site: u64) {
        self.add_ns(th, cat, b.saturating_sub(a), site);
    }

    fn add_ns(&mut self, th: usize, cat: Cat, ns: u64, site: u64) {
        if ns > 0 {
            *self.by.entry((th, cat)).or_default() += ns;
            *self.seg.entry((th, cat, site)).or_default() += ns;
        }
    }

    #[cfg(test)]
    pub fn total(&self) -> u64 {
        self.by.values().sum()
    }
}
