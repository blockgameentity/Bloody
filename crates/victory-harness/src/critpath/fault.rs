//! Fault waits on the path: a title thread parked in the SIGSEGV handler while a service thread answered
//! (`victory_core::critpath::event::wait_flags::FAULT`, `victory-gpu`'s `devmem/critfault.rs`).
//!
//! The walk stays on the faulting thread: the wait up to the answer's stamp is charged to [`Cat::Fault`], split by what
//! the service thread's own exact spans (`fault.svc.gpu_wait`, `readback`, ...) cover in that window, the rest to the
//! answer's own family (`fault.vram_tile.demote`, ...: the service thread running, locking or waiting on something no
//! span names). The wake latency after the stamp is [`Cat::Wake`] as for any wait.

use std::collections::HashMap;

use super::walk::{Cat, FramePath, Walker};
use super::Analysis;

fn ms(ns: f64) -> f64 {
    ns / 1e6
}

impl Walker<'_> {
    /// Charges `[a, b)` of `th`, parked on a fault of kind `fam`, to the service thread `waker`'s spans and to `fam`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn service(&self, out: &mut FramePath, th: usize, waker: Option<usize>, a: u64, b: u64, fam: u16, site: u64) {
        let mut left = b.saturating_sub(a);
        if let Some(wk) = waker {
            let pieces = &self.model.threads[wk].pieces;
            let mut i = pieces.partition_point(|p| p.t1 <= a);
            while let Some(p) = pieces.get(i).filter(|p| p.t0 < b) {
                if let Some(f) = p.exact {
                    let ns = p.t1.min(b).saturating_sub(p.t0.max(a)).min(left);
                    out.add_ns(th, Cat::Fault(f), ns, site);
                    out.seg(th, Cat::Fault(f), p.t0.max(a), p.t1.min(b), ns, site, [0; 3]);
                    left -= ns;
                }
                i += 1;
            }
        }
        out.add_ns(th, Cat::Fault(fam), left, site);
        out.seg(th, Cat::Fault(fam), a, b, left, site, [0; 3]);
    }
}

impl Analysis {
    /// `perf crit     <role> faults on the path ...`: per role the fault time, the answers' kinds (waits/frame, ms each),
    /// what the service threads spent it on, and the title instructions that faulted most.
    pub(super) fn fault_lines(&self, n: usize) -> Vec<String> {
        let nf = n.max(1) as f64;
        #[derive(Default)]
        struct Role {
            kinds: HashMap<u16, (f64, u64)>,
            svc: HashMap<u16, f64>,
            sites: HashMap<u64, f64>,
            total: f64,
        }
        let mut by_role: HashMap<&str, Role> = HashMap::new();
        for f in &self.frames {
            for (&(th, fam), &c) in &f.faults {
                by_role.entry(self.role(th)).or_default().kinds.entry(fam).or_default().1 += c;
            }
            for (&(th, cat, site), &ns) in &f.seg {
                let Cat::Fault(fam) = cat else { continue };
                let r = by_role.entry(self.role(th)).or_default();
                r.total += ns as f64;
                *r.sites.entry(site).or_default() += ns as f64;
                if self.family(fam).starts_with("fault.svc.") {
                    *r.svc.entry(fam).or_default() += ns as f64;
                } else {
                    r.kinds.entry(fam).or_default().0 += ns as f64;
                }
            }
        }
        let mut roles: Vec<(&str, Role)> = by_role.into_iter().filter(|(_, r)| ms(r.total / nf) >= 0.01).collect();
        roles.sort_by(|a, b| b.1.total.total_cmp(&a.1.total).then_with(|| a.0.cmp(b.0)));
        let mut out = Vec::new();
        for (role, r) in roles.into_iter().take(4) {
            let mut kinds: Vec<_> = r.kinds.iter().collect();
            kinds.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then_with(|| a.0.cmp(b.0)));
            let kinds: Vec<String> = kinds
                .iter()
                .map(|(f, (t, c))| format!("{} {:.2} ({:.1} waits/frame, {:.2} ms each, service remainder only)", self.family(**f), ms(*t / nf), *c as f64 / nf, ms(*t / (*c).max(1) as f64)))
                .collect();
            let mut svc: Vec<_> = r.svc.iter().collect();
            svc.sort_by(|a, b| b.1.total_cmp(a.1).then_with(|| a.0.cmp(b.0)));
            let svc: Vec<String> = svc.iter().map(|(f, t)| format!("{} {:.2}", self.family(**f), ms(**t / nf))).collect();
            let mut sites: Vec<_> = r.sites.iter().collect();
            sites.sort_by(|a, b| b.1.total_cmp(a.1).then_with(|| a.0.cmp(b.0)));
            let sites: Vec<String> = sites.iter().take(3).map(|(s, t)| format!("{} {:.2}", self.caller_text(**s), ms(**t / nf))).collect();
            out.push(format!(
                "perf crit     {role} faults on the path, ms/frame, {:.2} in all: answers: {}; service spans inside them: {}; by faulting instruction: {}",
                ms(r.total / nf),
                kinds.join("; "),
                if svc.is_empty() { "none".to_owned() } else { svc.join(", ") },
                sites.join(", ")
            ));
        }
        out
    }
}
