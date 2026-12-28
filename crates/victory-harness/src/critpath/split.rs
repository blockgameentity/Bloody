//! The title's own code and the HLE imports on the path: what the `title` row of the split is made of.
//!
//! - **title split**: the title's stretches (outside every hook and import call) split by the thread's scheduler
//!   checkpoints into running on a core, runnable behind other threads, and blocked (a futex, a lock, a syscall that
//!   no recorded wait explains), per role and by the wait each stretch followed;
//! - **hle**: the calls of the title's imports on the path, by import, with the calls' number, the callers, and for
//!   the imports that can block the run / runnable / blocked split of the calls themselves.

use std::collections::HashMap;

use super::Analysis;
use super::render::{SpanRow, site_text};
use super::walk::Cat;

fn ms(ns: f64) -> f64 {
    ns / 1e6
}

impl Analysis {
    /// `Sym` of the family `hle.<dll>!<Sym>`.
    pub(super) fn symbol(&self, id: u16) -> String {
        let name = self.family(id);
        let name = name.strip_prefix("hle.").unwrap_or(&name);
        name.rsplit('!').next().unwrap_or(name).to_owned()
    }

    /// A packed call site (`event::pack_site`) as `+0xRVA` in the title's image (index 0), `name+0xRVA` in another.
    pub(super) fn caller_text(&self, x: u64) -> String {
        let (image, rva) = victory_core::critpath::event::unpack_site(x as u32);
        if x == 0 {
            return "unknown site".to_owned();
        }
        match (image, self.model.images.get(image)) {
            (0, _) | (_, None) => format!("+{rva:#x}"),
            (_, Some(name)) => format!("{name}+{rva:#x}"),
        }
    }

    pub(super) fn split_lines(&self, n: usize) -> Vec<String> {
        let n = n.max(1) as f64;
        let mut out = self.title_lines(n);
        out.extend(self.hle_lines(n));
        out
    }

    /// `perf crit     <role> title on the path ...`: per role the split, then the top sites.
    fn title_lines(&self, n: f64) -> Vec<String> {
        let mut by_role: HashMap<&str, HashMap<u64, [u64; 4]>> = HashMap::new();
        for f in &self.frames {
            for (&(th, site), row) in &f.title {
                let acc = by_role.entry(self.role(th)).or_default().entry(site).or_default();
                acc.iter_mut().zip(row).for_each(|(a, r)| *a += r);
            }
        }
        let total = |sites: &HashMap<u64, [u64; 4]>| sites.values().fold([0u64; 4], |mut a, r| {
            a.iter_mut().zip(r).for_each(|(a, r)| *a += r);
            a
        });
        let row = |name: String, r: [u64; 4]| SpanRow { name, wall: r[0] as f64, known: r[1] as f64, run: r[2] as f64, runnable: r[3] as f64 };
        type RoleSites<'a> = (&'a str, [u64; 4], &'a HashMap<u64, [u64; 4]>);
        let mut roles: Vec<RoleSites<'_>> = by_role.iter().map(|(r, s)| (*r, total(s), s)).collect();
        roles.sort_by(|a, b| b.1[0].cmp(&a.1[0]).then_with(|| a.0.cmp(b.0)));
        let mut out = Vec::new();
        for (role, tot, sites) in roles.into_iter().take(4) {
            if ms(tot[0] as f64 / n) < 0.2 {
                continue;
            }
            let mut v: Vec<(&u64, &[u64; 4])> = sites.iter().collect();
            v.sort_by(|a, b| b.1[0].cmp(&a.1[0]).then_with(|| a.0.cmp(b.0)));
            let list: Vec<String> = v
                .iter()
                .take(6)
                .filter(|(_, r)| ms(r[0] as f64 / n) >= 0.05)
                .map(|&(&site, r)| {
                    let what = if site == 0 { "up to the signal or the present".to_owned() } else { format!("up to wait@{}", site_text(site)) };
                    row(what, *r).text(n)
                })
                .collect();
            out.push(format!(
                "perf crit     {role} title (the title's own code) on the path, ms/frame: {}; by the wait it ran up to: {}",
                row("title".to_owned(), tot).text(n),
                list.join("; ")
            ));
        }
        out
    }

    /// `perf crit     <role> hle imports on the path ...`: the top 10 imports by time on the path.
    fn hle_lines(&self, n: f64) -> Vec<String> {
        #[derive(Default)]
        struct Imp {
            wall: f64,
            calls: f64,
            sched: [u64; 4],
            callers: HashMap<u64, f64>,
        }
        let mut by_role: HashMap<&str, HashMap<String, Imp>> = HashMap::new();
        for f in &self.frames {
            for (&(th, cat, site), &ns) in &f.seg {
                if let Cat::Hle(fam) = cat {
                    let imp = by_role.entry(self.role(th)).or_default().entry(self.symbol(fam)).or_default();
                    imp.wall += ns as f64;
                    *imp.callers.entry(site).or_default() += ns as f64;
                }
            }
            for (&(th, fam), &c) in &f.hle_calls {
                by_role.entry(self.role(th)).or_default().entry(self.symbol(fam)).or_default().calls += c;
            }
            for (&(th, fam), row) in &f.sched {
                if self.hle_families.contains(&fam) {
                    let imp = by_role.entry(self.role(th)).or_default().entry(self.symbol(fam)).or_default();
                    imp.sched.iter_mut().zip(row).for_each(|(a, r)| *a += r);
                }
            }
        }
        type RoleImports<'a> = (&'a str, f64, Vec<(String, Imp)>);
        let mut roles: Vec<RoleImports<'_>> = by_role
            .into_iter()
            .map(|(role, imps)| {
                let total: f64 = imps.values().map(|i| i.wall).sum();
                let mut v: Vec<(String, Imp)> = imps.into_iter().collect();
                v.sort_by(|a, b| b.1.wall.total_cmp(&a.1.wall).then_with(|| a.0.cmp(&b.0)));
                (role, total, v)
            })
            .collect();
        roles.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let mut out = Vec::new();
        for (role, total, imps) in roles.into_iter().take(4) {
            if ms(total / n) < 0.05 {
                continue;
            }
            let list: Vec<String> = imps
                .iter()
                .take(10)
                .map(|(sym, imp)| {
                    let calls = imp.calls / n;
                    let mut detail = Vec::new();
                    if calls >= 1.0 {
                        detail.push(format!("{calls:.0} calls/frame, {:.2} us each", imp.wall / imp.calls.max(1.0) / 1e3));
                    }
                    let mut callers: Vec<(&u64, &f64)> = imp.callers.iter().collect();
                    callers.sort_by(|a, b| b.1.total_cmp(a.1).then_with(|| a.0.cmp(b.0)));
                    let from: Vec<String> = callers.iter().take(2).map(|&(&x, &ns)| format!("{} {:.2}", self.caller_text(x), ms(ns / n))).collect();
                    detail.push(format!("from {}", from.join(", ")));
                    if imp.sched[1] > 0 {
                        let r = SpanRow { name: String::new(), wall: imp.sched[0] as f64, known: imp.sched[1] as f64, run: imp.sched[2] as f64, runnable: imp.sched[3] as f64 };
                        let blocked = (r.known - r.run - r.runnable).max(0.0);
                        detail.push(format!("single calls: run {:.2} + runnable {:.2} + blocked {:.2}", ms(r.run / n), ms(r.runnable / n), ms(blocked / n)));
                    }
                    format!("{sym} {:.2} ({})", ms(imp.wall / n), detail.join("; "))
                })
                .collect();
            out.push(format!("perf crit     {role} hle imports on the path, ms/frame, {:.2} in all, top {}: {}", ms(total / n), list.len(), list.join("; ")));
        }
        out
    }
}
