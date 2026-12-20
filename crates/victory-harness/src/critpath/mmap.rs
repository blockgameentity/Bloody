//! `perf crit     mmap holders`: the threads inside an address-space-lock section (`victory_core::mmap_census`) while the
//! stalls of the critical path waited, joined by the clock (the census is in Unix microseconds, the trace carries its
//! own Unix origin).
//!
//! A stall counts as a *lock-wait stall* when the kernel-wait sampler saw its thread in an address-space-lock function
//! (`vm_mmap_pgoff`, `rwsem_down_*`, `process_vm_rw`, ...). Each census holder run that overlaps a stall adds the overlap
//! to its `(kind, thread)` row: `lock` ms for lock-wait stalls, `all` ms for every stall.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use victory_core::mmap_census::file::{Census, parse};
use victory_core::mmap_census::parse::is_lock_wchan;

use super::Analysis;

/// The census file that goes with a `critpath-<suffix>.bin`.
pub fn path_for(bin: &Path) -> PathBuf {
    let name = bin.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let suffix = name.strip_prefix("critpath").and_then(|s| s.strip_suffix(".bin")).unwrap_or("");
    bin.with_file_name(format!("mmap-census{suffix}.txt"))
}

/// The census of the run that wrote `bin`, if there is one.
pub fn load(bin: &Path) -> Option<Census> {
    std::fs::read_to_string(path_for(bin)).ok().map(|t| parse(&t)).filter(|c| c.detect_ms != 0 || !c.episodes.is_empty())
}

/// One row of the holder table.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub kind: String,
    pub thread: String,
    /// us of lock-wait stalls the holder's runs overlapped.
    pub lock_us: u64,
    /// us of any stall.
    pub all_us: u64,
    pub runs: usize,
    pub sys: String,
}

/// What the census says about the stalls of an analysis.
#[derive(Clone, Debug, Default)]
pub struct Holders {
    pub rows: Vec<Row>,
    pub stalls: usize,
    pub lock_stalls: usize,
    pub lock_us: u64,
    /// Lock-wait stalls an episode overlapped / a holder run overlapped.
    pub covered: usize,
    pub named: usize,
    /// `(thread, wchan, us)` of the queued threads in the episodes, biggest first.
    pub waiters: Vec<(String, String, u64)>,
}

fn overlap(a: (u64, u64), b: (u64, u64)) -> u64 {
    b.1.min(a.1).saturating_sub(b.0.max(a.0))
}

impl Analysis {
    /// The holder table of `census` against this analysis' stalls.
    pub fn holders(&self, census: &Census) -> Holders {
        let origin = self.model.origin_unix_us;
        let mut out = Holders { stalls: self.stalls.len(), ..Holders::default() };
        let mut rows: HashMap<(String, String), Row> = HashMap::new();
        for s in &self.stalls {
            let span = (origin + s.a / 1000, origin + s.b / 1000);
            let lock = self.model.kernel_waits(s.th, s.a, s.b).iter().any(|(n, _)| is_lock_wchan(n));
            if lock {
                out.lock_stalls += 1;
                out.lock_us += s.ns / 1000;
            }
            let mut covered = false;
            let mut named = false;
            for e in census.episodes.iter().filter(|e| overlap((e.begin_us, e.end_us), span) > 0) {
                covered = true;
                for h in &e.holders {
                    let ov = overlap((h.begin_us, h.end_us), span);
                    if ov == 0 {
                        continue;
                    }
                    named = true;
                    let r = rows.entry((h.kind.clone(), h.name.clone())).or_insert_with(|| Row { kind: h.kind.clone(), thread: h.name.clone(), ..Row::default() });
                    r.all_us += ov;
                    if lock {
                        r.lock_us += ov;
                    }
                    r.runs += 1;
                    if r.sys.is_empty() || r.sys == "running" {
                        r.sys = h.sys.clone();
                    }
                }
            }
            if lock {
                out.covered += usize::from(covered);
                out.named += usize::from(named);
            }
        }
        out.rows = rows.into_values().collect();
        out.rows.sort_by(|a, b| b.lock_us.cmp(&a.lock_us).then_with(|| b.all_us.cmp(&a.all_us)).then_with(|| a.kind.cmp(&b.kind)).then_with(|| a.thread.cmp(&b.thread)));
        let mut w: HashMap<(String, String), u64> = HashMap::new();
        for e in &census.episodes {
            for x in &e.waiters {
                *w.entry((x.name.clone(), x.wchan.clone())).or_default() += x.us;
            }
        }
        out.waiters = w.into_iter().map(|((n, c), us)| (n, c, us)).collect();
        out.waiters.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)).then_with(|| a.1.cmp(&b.1)));
        out
    }

    /// `perf crit     mmap holders ...` lines for a run's census.
    pub fn mmap_lines(&self, census: &Census, top: usize) -> Vec<String> {
        let ms = |us: u64| us as f64 / 1000.0;
        let h = self.holders(census);
        let total: u64 = census.episodes.iter().map(|e| e.us()).sum();
        let longest = census.episodes.iter().map(|e| e.us()).max().unwrap_or(0);
        let unnamed = census.episodes.iter().filter(|e| e.holders.is_empty()).count();
        let s = census.stats;
        let mut out = vec![format!(
            "perf crit     mmap holders: {} episodes, {:.0} ms of lock waiters in all (longest {:.0}); {} of {} lock-wait stalls ({:.0} ms) overlap an episode, {} name a holder; {} episodes had none (only untagged running threads); sampler {:.0} ms busy for {} samples + {} scans",
            census.episodes.len(),
            ms(total),
            ms(longest),
            h.covered,
            h.lock_stalls,
            ms(h.lock_us),
            h.named,
            unnamed,
            ms(s.busy_us),
            s.ticks,
            s.detects
        )];
        if h.rows.is_empty() {
            out.push("perf crit       no holder run overlapped a stall".to_owned());
        }
        for (i, r) in h.rows.iter().take(top).enumerate() {
            out.push(format!(
                "  #{:<2} {:7.1} ms in lock-wait stalls ({:.1} ms in all)  {} on {}, {} runs{}",
                i + 1,
                ms(r.lock_us),
                ms(r.all_us),
                r.kind,
                r.thread,
                r.runs,
                if r.sys.is_empty() || r.sys == "running" { String::new() } else { format!(", e.g. {}", r.sys) }
            ));
        }
        if !h.waiters.is_empty() {
            let q: Vec<String> = h.waiters.iter().take(4).map(|(n, w, us)| format!("{n} in {w} {:.0}", ms(*us))).collect();
            out.push(format!("perf crit     mmap queued: {}", q.join(", ")));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_core::mmap_census::Op;
    use victory_core::mmap_census::file::Stats;
    use victory_core::mmap_census::track::{Episode, HolderRun, Waiter};

    #[test]
    fn the_census_file_name_follows_the_trace() {
        assert_eq!(path_for(Path::new("/r/critpath-1-1.bin")), Path::new("/r/mmap-census-1-1.txt"));
        assert_eq!(path_for(Path::new("/r/critpath.bin")), Path::new("/r/mmap-census.txt"));
    }

    fn holder(name: &str, kind: &str, a_ms: u64, b_ms: u64) -> HolderRun {
        HolderRun { tid: 9, name: name.into(), kind: kind.into(), state: b'R', sys: "running".into(), pc: 0, begin_us: a_ms * 1000, end_us: b_ms * 1000, samples: 10 }
    }

    fn census() -> Census {
        let waiter = Waiter { tid: 1, name: "guest-23".into(), wchan: "vm_mmap_pgoff".into(), op: Op::XmemMap, sys: "mmap(0x1,0x2,0x3)".into(), us: 80_000, samples: 80 };
        let ep = |id: u32, a: u64, b: u64, holders: Vec<HolderRun>| Episode { id, begin_us: a * 1000, end_us: b * 1000, ticks: 10, waiters: vec![waiter.clone()], holders, running: 0 };
        Census {
            detect_ms: 5,
            sample_us: 1000,
            episodes: vec![
                // Inside the stall [20, 90] ms: 70 ms of import.alloc and 30 ms of tile.mprotect.
                ep(1, 20, 90, vec![holder("tex-make-1", "import.alloc", 20, 90), holder("vram-promote", "tile.mprotect", 40, 70)]),
                // Past the stall: not counted.
                ep(2, 500, 520, vec![holder("tex-make-1", "import.alloc", 500, 520)]),
                // Overlaps a stall's tail but names nobody.
                ep(3, 85, 95, vec![]),
            ],
            stats: Stats { ticks: 100, detects: 400, busy_us: 9_000, episodes: 3 },
        }
    }

    #[test]
    fn holders_are_summed_over_the_stalls_they_overlapped_by_kind_and_thread() {
        let a = super::super::tests::stall_analysis("vm_mmap_pgoff");
        assert_eq!(a.stalls.len(), 1, "{:?}", a.stalls);
        let h = a.holders(&census());
        assert_eq!((h.stalls, h.lock_stalls, h.covered, h.named), (1, 1, 1, 1));
        assert_eq!(h.rows.len(), 2, "{:?}", h.rows);
        assert_eq!((h.rows[0].kind.as_str(), h.rows[0].thread.as_str(), h.rows[0].lock_us), ("import.alloc", "tex-make-1", 70_000));
        assert_eq!((h.rows[1].kind.as_str(), h.rows[1].lock_us), ("tile.mprotect", 30_000));
        let text = a.mmap_lines(&census(), 5).join("\n");
        assert!(text.contains("3 episodes") && text.contains("1 of 1 lock-wait stalls") && text.contains("1 name a holder"), "{text}");
        assert!(text.contains("#1") && text.contains("70.0 ms in lock-wait stalls") && text.contains("import.alloc on tex-make-1, 1 runs"), "{text}");
        assert!(text.contains("mmap queued: guest-23 in vm_mmap_pgoff 240"), "{text}");
    }

    #[test]
    fn a_stall_that_is_not_in_the_lock_counts_only_in_the_all_column() {
        let a = super::super::tests::stall_analysis("futex_do_wait");
        let h = a.holders(&census());
        assert_eq!((h.lock_stalls, h.covered, h.named), (0, 0, 0));
        assert_eq!(h.rows[0].lock_us, 0);
        assert_eq!(h.rows[0].all_us, 70_000);
    }
}
