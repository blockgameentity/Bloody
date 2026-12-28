//! The lines of the analysis: the split of the average critical path, and the top segments on it.

use std::collections::HashMap;

use super::rows::hook_group;
use super::walk::Cat;
use super::{Analysis, mean};

/// The term of the split a category belongs to: threads' own rows, and the thread-less ones.
pub(super) fn class(cat: Cat) -> &'static str {
    match cat {
        Cat::Title => "title",
        Cat::Hook(_) => "hooks",
        Cat::Hle(_) => "hle",
        Cat::GpuWait | Cat::GpuBusy | Cat::GpuIdle => "GPU-wait",
        Cat::Wake => "wake",
        Cat::Sleep => "sleep",
        Cat::Spin => "spin",
        Cat::WaitUnknown => "wait?",
        Cat::Fault(_) => "fault",
    }
}

fn thread_less(cat: Cat) -> bool {
    !matches!(cat, Cat::Title | Cat::Hook(_) | Cat::Hle(_) | Cat::Fault(_))
}

fn ms(ns: f64) -> f64 {
    ns / 1e6
}

/// `+0x1ad10fe` or `+0x1ad10fe < +0x2215eca` for a packed call site (inner | outer << 32).
pub fn site_text(site: u64) -> String {
    match (site as u32, (site >> 32) as u32) {
        (0, _) => "unknown site".to_owned(),
        (inner, 0) => format!("+{inner:#x}"),
        (inner, outer) => format!("+{inner:#x} < +{outer:#x}"),
    }
}

impl Analysis {
    pub(super) fn family(&self, id: u16) -> String {
        self.model.families.get(&id).cloned().unwrap_or_else(|| format!("family-{id}"))
    }

    pub(super) fn role(&self, th: usize) -> &str {
        &self.model.threads[th].role
    }

    /// `perf crit` lines: the average split, then the top `top` segments.
    pub fn lines(&self, top: usize) -> Vec<String> {
        let n = self.frames.len();
        let mut lens: Vec<u64> = self.frames.iter().map(|f| f.len).collect();
        lens.sort_unstable();
        let q = |p: f64| ms(lens[((lens.len() - 1) as f64 * p).round() as usize] as f64);
        type GroupKey = (String, &'static str);
        type GroupVal = (f64, HashMap<String, f64>);
        let mut groups: HashMap<GroupKey, GroupVal> = HashMap::new();
        for f in &self.frames {
            for (&(th, cat), &ns) in &f.by {
                let role = if thread_less(cat) { String::new() } else { self.role(th).to_owned() };
                let g = groups.entry((role, class(cat))).or_default();
                g.0 += ns as f64;
                let detail = match cat {
                    Cat::Hook(f) => Some(hook_group(&self.family(f)).to_owned()),
                    Cat::Fault(f) => Some(self.family(f)),
                    Cat::Hle(f) => Some(self.symbol(f)),
                    Cat::GpuBusy => Some("GPU busy".to_owned()),
                    Cat::GpuIdle => Some("GPU idle".to_owned()),
                    _ => None,
                };
                if let Some(d) = detail {
                    *g.1.entry(d).or_default() += ns as f64;
                }
            }
        }
        let mut rows: Vec<(String, f64, String)> = groups
            .into_iter()
            .map(|((role, class), (ns, detail))| {
                let mut d: Vec<(String, f64)> = detail.into_iter().collect();
                d.sort_by(|a, b| b.1.total_cmp(&a.1));
                let d: Vec<String> = d.iter().take(4).map(|(k, v)| format!("{k} {:.1}", ms(v / n as f64))).collect();
                let name = if role.is_empty() { class.to_owned() } else { format!("{role} {class}") };
                (name, ms(ns / n as f64), if d.is_empty() { String::new() } else { format!(" ({})", d.join(", ")) })
            })
            .collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mean_len = ms(mean(&lens));
        let (shown, rest): (Vec<_>, Vec<_>) = rows.into_iter().partition(|r| r.1 >= 0.02 * mean_len.max(1.0));
        let mut terms: Vec<String> = shown.iter().map(|(name, v, d)| format!("{name} {v:.1}{d}")).collect();
        let other: f64 = rest.iter().map(|r| r.1).sum();
        if other >= 0.05 {
            terms.push(format!("other {other:.1}"));
        }
        let mut out = vec![format!(
            "perf crit     {mean_len:.1} ms/frame critical path over {n} frames (p50 {:.1}, p90 {:.1}, max {:.1}) = {}",
            q(0.5),
            q(0.9),
            q(1.0),
            terms.join(" + ")
        )];
        if !self.gpu_timeline && shown.iter().any(|r| r.0 == "GPU-wait") {
            out.push("perf crit     GPU-wait is not split into busy / idle: no queue timeline with GPU marks (VICTORY_GPU_TIMESTAMPS=1)".to_owned());
        }
        out.extend(self.hook_lines(n));
        out.extend(self.sched_lines(n));
        out.extend(self.split_lines(n));
        out.extend(self.fault_lines(n));
        out.extend(self.spin_lines(n));
        out.extend(self.stall_lines(12));
        out.extend(self.top_lines(top, n));
        let (lost, events) = (self.model.lost, self.model.events);
        let jumps = self.frames.iter().map(|f| f.jumps).sum::<usize>() as f64 / n as f64;
        out.push(format!(
            "perf crit     {events} events recorded{}, {jumps:.1} waker jumps/frame; roles: {}",
            if lost > 0 { format!(", {lost} lost to ring wraps (more frames would be cut short)") } else { String::new() },
            self.roles_text()
        ));
        out
    }

    fn roles_text(&self) -> String {
        let mut by: HashMap<&str, Vec<&str>> = HashMap::new();
        for t in &self.model.threads {
            by.entry(t.role.as_str()).or_default().push(t.name.as_str());
        }
        let mut v: Vec<String> = by
            .into_iter()
            .filter(|(role, names)| names.len() > 1 || matches!(*role, "submit" | "job"))
            .map(|(role, names)| format!("{role} = {}", names.join("/")))
            .collect();
        v.sort();
        if v.is_empty() { "each thread its own".to_owned() } else { v.join("; ") }
    }

    pub(super) fn label(&self, th: usize, cat: Cat, site: u64) -> String {
        let role = self.role(th);
        match cat {
            Cat::Title if site == 0 => format!("{role} title (up to the signal or the present)"),
            Cat::Title => format!("{role} title up to wait@{}", site_text(site)),
            Cat::Hook(f) => format!("{role} hook {}", self.family(f)),
            Cat::Fault(f) if site == 0 => format!("{role} fault {}", self.family(f)),
            Cat::Fault(f) => format!("{role} fault {} at {}", self.family(f), self.caller_text(site)),
            Cat::Hle(f) if site == 0 => format!("{role} hle {}", self.symbol(f)),
            Cat::Hle(f) => format!("{role} hle {} from {}", self.symbol(f), self.caller_text(site)),
            Cat::GpuWait | Cat::GpuBusy | Cat::GpuIdle => {
                let what = match cat {
                    Cat::GpuBusy => "GPU busy",
                    Cat::GpuIdle => "GPU idle",
                    _ => "GPU",
                };
                if site != 0 && site < 0x1000 && self.gpu_wait_families.contains(&(site as u16)) {
                    format!("{role} {} ({what})", self.family(site as u16))
                } else {
                    format!("{role} waits for {what} at {}", site_text(site))
                }
            }
            Cat::Wake => format!("{role} wake latency at wait@{}", site_text(site)),
            Cat::Sleep if site == 0 => format!("{role} Sleep"),
            Cat::Sleep => format!("{role} timeout at wait@{}", site_text(site)),
            Cat::Spin => format!("{role} Sleep(0) spin at {} (no write to its counter seen)", self.caller_text(site)),
            Cat::WaitUnknown => format!("{role} wait@{} (no waker seen)", site_text(site)),
        }
    }

    fn top_lines(&self, top: usize, n: usize) -> Vec<String> {
        let mut agg: HashMap<String, f64> = HashMap::new();
        for f in &self.frames {
            for (&(th, cat, site), &ns) in &f.seg {
                *agg.entry(self.label(th, cat, site)).or_default() += ns as f64;
            }
        }
        let mut rows: Vec<(String, f64)> = agg.into_iter().collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut out = vec![format!("perf crit     top {} segments on the path (mean ms/frame):", top.min(rows.len()))];
        for (i, (label, ns)) in rows.into_iter().take(top).enumerate() {
            out.push(format!("  #{:<2} {:7.2} ms/frame  {label}", i + 1, ms(ns / n as f64)));
        }
        out
    }

    /// One line per frame, for the first `n`: its length and its three biggest charges.
    pub fn frame_lines(&self, n: usize) -> Vec<String> {
        self.frames
            .iter()
            .take(n)
            .flat_map(|f| {
                let mut v: Vec<(String, u64)> = f.by.iter().map(|(&(th, cat), &ns)| (format!("{} {}", if thread_less(cat) { "" } else { self.role(th) }, class(cat)).trim().to_owned(), ns)).collect();
                v.sort_by_key(|a| std::cmp::Reverse(a.1));
                let top: Vec<String> = v.iter().take(4).map(|(k, ns)| format!("{k} {:.1}", ms(*ns as f64))).collect();
                let mut lines = vec![format!("  frame {:<8} {:6.1} ms  {} jumps  {}", f.frame, ms(f.len as f64), f.jumps, top.join(", "))];
                lines.extend(self.frame_stall_lines(f.frame));
                lines
            })
            .collect()
    }
}

/// One row of the span table: a family's time on the path and how it splits.
pub(super) struct SpanRow {
    pub(super) name: String,
    pub(super) wall: f64,
    pub(super) known: f64,
    pub(super) run: f64,
    pub(super) runnable: f64,
}

impl SpanRow {
    pub(super) fn text(&self, n: f64) -> String {
        let ms = |v: f64| ms(v / n);
        let blocked = (self.known - self.run - self.runnable).max(0.0);
        if self.known <= 0.0 {
            format!("{} {:.2} (no CPU data)", self.name, ms(self.wall))
        } else if self.known < self.wall * 0.95 {
            format!("{} {:.2} (of {:.2} measured: run {:.2} + runnable {:.2} + blocked {:.2})", self.name, ms(self.wall), ms(self.known), ms(self.run), ms(self.runnable), ms(blocked))
        } else {
            format!("{} {:.2} (run {:.2} + runnable {:.2} + blocked {:.2})", self.name, ms(self.wall), ms(self.run), ms(self.runnable), ms(blocked))
        }
    }
}

impl Analysis {
    /// Lines for the exact spans on the path, per role: each family's own time (spans nested in it taken out)
    /// split by the scheduler accounting into running on a core, runnable behind other threads, and blocked
    /// (a lock, a futex, a syscall: time the thread was neither on a core nor in the run queue). Then the lock
    /// waits on their own: those spans exist only when an acquisition really blocked.
    pub(super) fn sched_lines(&self, n: usize) -> Vec<String> {
        let mut by_role: HashMap<String, HashMap<u16, [u64; 4]>> = HashMap::new();
        for f in &self.frames {
            for (&(th, fam), row) in &f.sched {
                let acc = by_role.entry(self.role(th).to_owned()).or_default().entry(fam).or_default();
                acc.iter_mut().zip(row).for_each(|(a, r)| *a += r);
            }
        }
        let rows_of = |fams: &HashMap<u16, [u64; 4]>, keep: &dyn Fn(&str) -> bool| -> Vec<SpanRow> {
            let mut v: Vec<SpanRow> = fams
                .iter()
                .map(|(&id, r)| SpanRow { name: self.family(id), wall: r[0] as f64, known: r[1] as f64, run: r[2] as f64, runnable: r[3] as f64 })
                .filter(|r| keep(&r.name) && !r.name.starts_with("hle.") && ms(r.wall / n as f64) >= 0.05)
                .collect();
            v.sort_by(|a, b| b.wall.total_cmp(&a.wall).then_with(|| a.name.cmp(&b.name)));
            v
        };
        let n = n as f64;
        let mut roles: Vec<(&String, &HashMap<u16, [u64; 4]>)> = by_role.iter().collect();
        roles.sort_by(|a, b| {
            let w = |m: &HashMap<u16, [u64; 4]>| m.values().map(|r| r[0]).sum::<u64>();
            w(b.1).cmp(&w(a.1)).then_with(|| a.0.cmp(b.0))
        });
        let mut out = Vec::new();
        for (role, fams) in roles.iter().take(4) {
            let rows = rows_of(fams, &|_| true);
            if rows.is_empty() {
                continue;
            }
            let total: f64 = rows.iter().map(|r| r.wall).sum();
            let list: Vec<String> = rows.iter().take(12).map(|r| r.text(n)).collect();
            out.push(format!("perf crit     {role} spans on the path, ms/frame, {:.1} in all (own time, nested spans taken out): {}", ms(total / n), list.join("; ")));
        }
        let mut locks: Vec<(String, f64)> = Vec::new();
        for (role, fams) in &by_role {
            for r in rows_of(fams, &|name| name.starts_with("lock.") || name.starts_with("lane_turn.")) {
                locks.push((format!("{role} {}", r.name), r.wall));
            }
        }
        locks.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if !locks.is_empty() {
            let list: Vec<String> = locks.iter().take(10).map(|(k, v)| format!("{k} {:.2}", ms(v / n))).collect();
            out.push(format!("perf crit     lock and lane-turn waits on the path, ms/frame (a span exists only when the acquisition blocked): {}", list.join("; ")));
        }
        out
    }
}
