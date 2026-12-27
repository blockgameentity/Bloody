//! `perf memory`: whether the machine ran short of memory during the steady window.
//!
//! w255 ran at 10.9 fps and w254 at 17.5 on practically the same code. In the slow run the child's anonymous
//! memory left RAM halfway (cgroup `anon` -2.4 GB) with its own limit never reached. `perf host` sees only
//! CPU, so nothing in the report said so. Per snapshot this reads `/proc/vmstat` (the whole machine: swap traffic,
//! direct-reclaim and compaction stalls, page migrations) and the child's `VmSwap` and major faults.
//! Migrations and compaction stalls are kept apart from swap: they can come from our own `MADV_HUGEPAGE`
//! (`VICTORY_HUGEPAGES=0` turns the title-memory advice off), swap cannot.
//!
//! Those stalls are counted, not timed, and over the whole machine. The child's cgroup says how long its own tasks
//! stood still for memory (`memory.pressure`: `some` = at least one task, `full` = all that wanted to run), printed on
//! a line of its own. Under `scripts/heavy` that cgroup is the job's scope (this soak and the child); without a scope
//! it holds whatever else shares it. The kernel brings the totals up to date about every 2 s, so one 5 s interval is
//! that coarse. Who makes the kernel compact is on a third line: huge-page requests refused to first touches of anonymous
//! memory (any program's, they wake `kcompactd`) and of files (our advised memfds, they compact in the faulting thread),
//! and the CPU time of `kcompactd` itself. A total that cannot be trusted over the whole window prints as `unavailable`, never as 0.

/// The memory figures at one moment. Counters are since boot (`/proc/vmstat`) or child start.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemStat {
    /// False where `/proc/vmstat` could not be read: no line is printed.
    pub known: bool,
    pub swap_in_pages: u64,
    pub swap_out_pages: u64,
    pub reclaim_stalls: u64,
    pub compact_stalls: u64,
    pub migrated_pages: u64,
    /// Pages the kernel tried to move and could not (pinned ones: each try interrupts every core of the process).
    pub migrate_failed: u64,
    /// `TLB` of `/proc/interrupts`, all cores: requests to drop translations.
    pub tlb_shootdowns: u64,
    /// Huge pages asked for by a first touch and not given: of anonymous memory, of shared files (memfds).
    pub thp_anon_refused: u64,
    pub thp_file_refused: u64,
    /// Those given, either kind.
    pub thp_given: u64,
    /// CPU time of the kernel's `kcompactd` threads, ms.
    pub kcompactd_ms: u64,
    pub child_swap_kib: u64,
    pub child_major_faults: u64,
    /// The child's cgroup; `None` where it has no readable `memory.pressure`.
    pub pressure: Option<Pressure>,
}

/// Time lost to memory in one cgroup since that cgroup was made.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pressure {
    /// Inode of the `memory.pressure` file read: another one is another cgroup, whose totals do not continue these.
    pub file_id: u64,
    pub some_us: u64,
    pub full_us: u64,
}

/// Bytes per page of the `/proc/vmstat` counters on the hosts this runs on (x86-64).
const PAGE_MIB: f64 = 4096.0 / 1_048_576.0;

/// The machine-wide counters of a `/proc/vmstat` text.
pub fn parse_vmstat(text: &str) -> MemStat {
    let mut m = MemStat { known: !text.is_empty(), ..MemStat::default() };
    for line in text.lines() {
        let Some((key, value)) = line.split_once(' ') else { continue };
        let Ok(v) = value.trim().parse::<u64>() else { continue };
        match key {
            "pswpin" => m.swap_in_pages = v,
            "pswpout" => m.swap_out_pages = v,
            "compact_stall" => m.compact_stalls = v,
            "pgmigrate_success" => m.migrated_pages = v,
            "pgmigrate_fail" => m.migrate_failed = v,
            "thp_fault_fallback" => m.thp_anon_refused = v,
            "thp_file_fallback" => m.thp_file_refused = v,
            "thp_fault_alloc" | "thp_file_alloc" => m.thp_given += v,
            k if k.starts_with("allocstall_") => m.reclaim_stalls += v,
            _ => {}
        }
    }
    m
}

/// The `TLB` row of a `/proc/interrupts` text, summed over the cores (0 without one).
pub fn parse_tlb_shootdowns(text: &str) -> u64 {
    let row = text.lines().find_map(|l| l.trim_start().strip_prefix("TLB:"));
    row.map_or(0, |r| r.split_whitespace().map_while(|w| w.parse::<u64>().ok()).sum())
}

/// `VmSwap` of a `/proc/<pid>/status` text, KiB (anonymous memory only; shared pages are not in it).
pub fn parse_vm_swap(status: &str) -> Option<u64> {
    status.lines().find_map(|l| l.strip_prefix("VmSwap:"))?.split_whitespace().next()?.parse().ok()
}

/// `majflt` of a `/proc/<pid>/stat` line, counted from the last `)` as the name may hold spaces.
pub fn parse_major_faults(stat: &str) -> Option<u64> {
    stat.get(stat.rfind(')')? + 1..)?.split_whitespace().nth(9)?.parse().ok()
}

/// `utime + stime` of a `/proc/<pid>/stat` line, ms (100 ticks a second).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cpu_ms(stat: &str) -> Option<u64> {
    let mut rest = stat.get(stat.rfind(')')? + 1..)?.split_whitespace().skip(11);
    let (user, kernel) = (rest.next()?.parse::<u64>().ok()?, rest.next()?.parse::<u64>().ok()?);
    Some((user + kernel) * 10)
}

/// CPU time of the `kcompactd<node>` threads. They live as long as the kernel, so they are looked for once.
#[cfg(target_os = "linux")]
fn kcompactd_ms() -> u64 {
    static STATS: std::sync::OnceLock<Vec<std::path::PathBuf>> = std::sync::OnceLock::new();
    let stats = STATS.get_or_init(|| {
        let dirs = std::fs::read_dir("/proc").into_iter().flatten().flatten().map(|e| e.path());
        dirs.filter(|p| std::fs::read_to_string(p.join("comm")).is_ok_and(|c| c.starts_with("kcompactd"))).map(|p| p.join("stat")).collect()
    });
    stats.iter().filter_map(|p| parse_cpu_ms(&std::fs::read_to_string(p).ok()?)).sum()
}

/// The cgroup v2 path in a `/proc/<pid>/cgroup` text.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cgroup(text: &str) -> Option<&str> {
    text.lines().find_map(|l| l.strip_prefix("0::"))
}

/// `(some, full)` `total=` of a `memory.pressure` text, us. `None` unless both are there: a missing one is not 0.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_pressure(text: &str) -> Option<(u64, u64)> {
    let total = |kind: &str| {
        let line = text.lines().find(|l| l.split_whitespace().next() == Some(kind))?;
        line.split_whitespace().find_map(|w| w.strip_prefix("total="))?.parse::<u64>().ok()
    };
    Some((total("some")?, total("full")?))
}

/// The pressure totals of `pid`'s own cgroup now. The id comes from the open file, so it belongs to the totals read.
#[cfg(target_os = "linux")]
fn read_pressure(pid: u32) -> Option<Pressure> {
    use std::io::Read;
    use std::os::unix::fs::MetadataExt;
    let cgroup = std::fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()?;
    let mut file = std::fs::File::open(format!("/sys/fs/cgroup{}/memory.pressure", parse_cgroup(&cgroup)?)).ok()?;
    let file_id = file.metadata().ok()?.ino();
    let mut text = String::new();
    file.read_to_string(&mut text).ok()?;
    let (some_us, full_us) = parse_pressure(&text)?;
    Some(Pressure { file_id, some_us, full_us })
}

impl MemStat {
    pub fn read(pid: u32) -> MemStat {
        #[cfg(target_os = "linux")]
        {
            let text = |path: String| std::fs::read_to_string(path).unwrap_or_default();
            MemStat {
                child_swap_kib: parse_vm_swap(&text(format!("/proc/{pid}/status"))).unwrap_or(0),
                child_major_faults: parse_major_faults(&text(format!("/proc/{pid}/stat"))).unwrap_or(0),
                pressure: read_pressure(pid),
                kcompactd_ms: kcompactd_ms(),
                tlb_shootdowns: parse_tlb_shootdowns(&text("/proc/interrupts".to_owned())),
                ..parse_vmstat(&text("/proc/vmstat".to_owned()))
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = pid;
            MemStat::default()
        }
    }
}

/// Why the window has no pressure total.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gap {
    /// A snapshot could not read the file (no cgroup v2, no PSI, or the cgroup is gone).
    Missing,
    /// The child's cgroup was replaced, or its totals went back.
    Rotated,
}

impl Gap {
    fn why(self) -> &'static str {
        match self {
            Gap::Missing => "missing",
            Gap::Rotated => "rotated",
        }
    }
}

/// Time lost to memory between two snapshots of one cgroup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lost {
    /// Seconds from the start of the steady window to the first of the two.
    pub at: f64,
    pub seconds: f64,
    pub some_ms: f64,
    pub full_ms: f64,
}

impl Lost {
    fn between(start: f64, a: &(f64, MemStat), b: &(f64, MemStat)) -> Result<Lost, Gap> {
        let (Some(p), Some(q)) = (a.1.pressure, b.1.pressure) else { return Err(Gap::Missing) };
        if p.file_id != q.file_id {
            return Err(Gap::Rotated);
        }
        let ms = |from: u64, to: u64| to.checked_sub(from).map(|us| us as f64 / 1000.0).ok_or(Gap::Rotated);
        Ok(Lost { at: a.0 - start, seconds: b.0 - a.0, some_ms: ms(p.some_us, q.some_us)?, full_ms: ms(p.full_us, q.full_us)? })
    }

    fn text(&self) -> String {
        let pct = |ms: f64| ms / (self.seconds * 10.0);
        format!("some {:.0} ms ({:.1} %), full {:.0} ms ({:.1} %)", self.some_ms, pct(self.some_ms), self.full_ms, pct(self.full_ms))
    }

    fn json(&self) -> String {
        format!("{{\"at_s\":{:.1},\"seconds\":{:.1},\"some_ms\":{:.1},\"full_ms\":{:.1}}}", self.at, self.seconds, self.some_ms, self.full_ms)
    }
}

/// The cgroup's memory pressure over the steady window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PressureWindow {
    /// First to last snapshot; only when every snapshot between them read the same cgroup.
    pub total: Result<Lost, Gap>,
    /// The interval between neighbouring snapshots with the highest share of `full` (then `some`) time. Taken over the
    /// clean intervals only, so it can be there when `total` is not.
    pub peak: Option<Lost>,
}

fn pressure_window(window: &[(f64, MemStat)]) -> PressureWindow {
    let (Some(first), Some(last)) = (window.first(), window.last()) else {
        return PressureWindow { total: Err(Gap::Missing), peak: None };
    };
    let (mut gap, mut peak) = (None, None::<Lost>);
    let share = |l: &Lost| (l.full_ms / l.seconds, l.some_ms / l.seconds);
    for w in window.windows(2).filter(|w| w[1].0 > w[0].0) {
        match Lost::between(first.0, &w[0], &w[1]) {
            Ok(l) if peak.as_ref().is_none_or(|p| share(&l) > share(p)) => peak = Some(l),
            Ok(_) => {}
            // A replaced cgroup says more than the missing read that may come with it.
            Err(g) => gap = if gap == Some(Gap::Rotated) { gap } else { Some(g) },
        }
    }
    PressureWindow { total: gap.map_or_else(|| Lost::between(first.0, first, last), Err), peak }
}

impl PressureWindow {
    fn line(&self) -> String {
        let total = match &self.total {
            Ok(l) => format!("{} of {:.0} s", l.text(), l.seconds),
            Err(g) => format!("unavailable ({})", g.why()),
        };
        let peak = self.peak.as_ref().map_or_else(
            || "unavailable".to_owned(),
            |l| format!("{} of the {:.0} s from +{:.0} s", l.text(), l.seconds, l.at),
        );
        format!("perf memory   cgroup pressure: {total} | worst clean interval: {peak}")
    }

    fn json(&self) -> String {
        let (total, why) = match &self.total {
            Ok(l) => (l.json(), "null".to_owned()),
            Err(g) => ("null".to_owned(), format!("\"{}\"", g.why())),
        };
        let peak = self.peak.as_ref().map_or_else(|| "null".to_owned(), Lost::json);
        format!("{{\"total\":{total},\"unavailable\":{why},\"peak\":{peak}}}")
    }
}

/// What happened between the first and the last snapshot of the steady window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Memory {
    pub seconds: f64,
    /// The most of the child's anonymous memory that was in swap at any snapshot, MiB.
    pub child_swap_peak_mib: f64,
    pub child_major_faults: u64,
    pub swap_in_mib: f64,
    pub swap_out_mib: f64,
    pub reclaim_stalls: u64,
    pub compact_stalls: u64,
    pub migrated_mib: f64,
    pub migrate_failed_per_s: f64,
    pub tlb_shootdowns_per_s: f64,
    pub thp_anon_refused_per_s: f64,
    pub thp_file_refused_per_s: f64,
    pub thp_given_per_s: f64,
    /// Ms of CPU a second.
    pub kcompactd_ms_per_s: f64,
    pub pressure: PressureWindow,
}

/// `window` is `(unix, stat)` in time order, the steady window only.
pub fn window(window: &[(f64, MemStat)]) -> Option<Memory> {
    // A child that has exited reads as zeros, so its counters use the largest value seen.
    let (first, last) = (window.first()?, window.last()?);
    if !first.1.known || !last.1.known || last.0 <= first.0 {
        return None;
    }
    let grown = |f: fn(&MemStat) -> u64| f(&last.1).saturating_sub(f(&first.1));
    let most = |f: fn(&MemStat) -> u64| window.iter().map(|(_, m)| f(m)).max().unwrap_or(0);
    let rate = |f: fn(&MemStat) -> u64| grown(f) as f64 / (last.0 - first.0);
    Some(Memory {
        seconds: last.0 - first.0,
        child_swap_peak_mib: most(|m| m.child_swap_kib) as f64 / 1024.0,
        child_major_faults: most(|m| m.child_major_faults).saturating_sub(first.1.child_major_faults),
        swap_in_mib: grown(|m| m.swap_in_pages) as f64 * PAGE_MIB,
        swap_out_mib: grown(|m| m.swap_out_pages) as f64 * PAGE_MIB,
        reclaim_stalls: grown(|m| m.reclaim_stalls),
        compact_stalls: grown(|m| m.compact_stalls),
        migrated_mib: grown(|m| m.migrated_pages) as f64 * PAGE_MIB,
        migrate_failed_per_s: rate(|m| m.migrate_failed),
        tlb_shootdowns_per_s: rate(|m| m.tlb_shootdowns),
        thp_anon_refused_per_s: rate(|m| m.thp_anon_refused),
        thp_file_refused_per_s: rate(|m| m.thp_file_refused),
        thp_given_per_s: rate(|m| m.thp_given),
        kcompactd_ms_per_s: rate(|m| m.kcompactd_ms),
        pressure: pressure_window(window),
    })
}

impl Memory {
    /// The counters line (`scripts/load` reads its reclaim stalls), then the cgroup's time, then who compacts.
    pub fn lines(&self) -> [String; 3] {
        [self.line(), self.pressure.line(), self.compaction_line()]
    }

    fn compaction_line(&self) -> String {
        format!(
            "perf memory   compaction (whole machine): kcompactd {:.0} ms/s of CPU, {:.1} direct stalls/s | huge pages refused: {:.0}/s anonymous, {:.0}/s shared files | given: {:.0}/s",
            self.kcompactd_ms_per_s,
            self.compact_stalls as f64 / self.seconds,
            self.thp_anon_refused_per_s,
            self.thp_file_refused_per_s,
            self.thp_given_per_s,
        )
    }

    pub fn line(&self) -> String {
        format!(
            "perf memory   the child: {:.0} MiB in swap at most, {} major faults | whole machine over {:.0} s: swap in {:.0} MiB, out {:.0} MiB | stalls: {} reclaim, {} compaction | {:.0} MiB of pages migrated, {:.0} pages/s could not be moved | {:.2} M TLB interrupts/s",
            self.child_swap_peak_mib,
            self.child_major_faults,
            self.seconds,
            self.swap_in_mib,
            self.swap_out_mib,
            self.reclaim_stalls,
            self.compact_stalls,
            self.migrated_mib,
            self.migrate_failed_per_s,
            self.tlb_shootdowns_per_s / 1e6,
        )
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"seconds\":{:.1},\"child_swap_peak_mib\":{:.1},\"child_major_faults\":{},\"swap_in_mib\":{:.1},\"swap_out_mib\":{:.1},\"reclaim_stalls\":{},\"compact_stalls\":{},\"migrated_mib\":{:.1},\"migrate_failed_per_s\":{:.0},\"tlb_shootdowns_per_s\":{:.0},\"kcompactd_ms_per_s\":{:.0},\"thp_anon_refused_per_s\":{:.1},\"thp_file_refused_per_s\":{:.1},\"thp_given_per_s\":{:.1},\"cgroup_pressure\":{}}}",
            self.seconds,
            self.child_swap_peak_mib,
            self.child_major_faults,
            self.swap_in_mib,
            self.swap_out_mib,
            self.reclaim_stalls,
            self.compact_stalls,
            self.migrated_mib,
            self.migrate_failed_per_s,
            self.tlb_shootdowns_per_s,
            self.kcompactd_ms_per_s,
            self.thp_anon_refused_per_s,
            self.thp_file_refused_per_s,
            self.thp_given_per_s,
            self.pressure.json(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmstat_sums_the_reclaim_stalls_of_every_zone() {
        let m = parse_vmstat("pswpin 5\npswpout 7\nallocstall_normal 2\nallocstall_movable 3\ncompact_stall 11\npgmigrate_success 13\npgmigrate_fail 99\n");
        assert_eq!((m.swap_in_pages, m.swap_out_pages, m.reclaim_stalls, m.compact_stalls, m.migrated_pages), (5, 7, 5, 11, 13));
        assert_eq!(m.migrate_failed, 99);
        assert!(m.known && !parse_vmstat("").known);
    }

    #[test]
    fn the_childs_fields_are_read_past_a_name_with_spaces() {
        assert_eq!(parse_vm_swap("VmRSS:\t 10 kB\nVmSwap:\t  2048 kB\n"), Some(2048));
        // state ppid pgrp session tty tpgid flags minflt cminflt majflt
        assert_eq!(parse_major_faults("12 (a) b) S 1 2 3 4 5 6 100 101 42 0 9 9"), Some(42));
    }

    #[test]
    fn tlb_interrupts_are_summed_over_the_cores() {
        assert_eq!(parse_tlb_shootdowns("            CPU0       CPU1\n RES:  9  9  Rescheduling\n TLB:  12  30   TLB shootdowns\n"), 42);
        assert_eq!(parse_tlb_shootdowns(""), 0);
        let at = |tlb, fail| MemStat { known: true, tlb_shootdowns: tlb, migrate_failed: fail, ..MemStat::default() };
        let m = window(&[(0.0, at(5, 1)), (2.0, at(3_000_005, 201))]).unwrap();
        assert!(m.line().ends_with("0 MiB of pages migrated, 100 pages/s could not be moved | 1.50 M TLB interrupts/s"), "{}", m.line());
    }

    #[test]
    fn who_compacts_has_a_line() {
        let m = parse_vmstat("thp_fault_alloc 3\nthp_fault_fallback 500\nthp_fault_fallback_charge 7\nthp_file_alloc 1\nthp_file_fallback 40\n");
        assert_eq!((m.thp_anon_refused, m.thp_file_refused, m.thp_given), (500, 40, 4));
        assert_eq!(parse_cpu_ms("203 (kcompactd0) S 2 0 0 0 -1 69238880 0 0 0 0 5 2426 0 0 20 0"), Some(24_310));
        let then = MemStat { known: true, ..MemStat::default() };
        let line = |m| window(&[(0.0, then), (10.0, m)]).unwrap().lines()[2].clone();
        assert_eq!(
            line(MemStat { kcompactd_ms: 5_000, compact_stalls: 12, ..m }),
            "perf memory   compaction (whole machine): kcompactd 500 ms/s of CPU, 1.2 direct stalls/s | huge pages refused: 50/s anonymous, 4/s shared files | given: 0/s"
        );
    }

    #[test]
    fn an_exited_child_does_not_hide_its_swap() {
        let at = |swap, faults, out| MemStat { known: true, child_swap_kib: swap, child_major_faults: faults, swap_out_pages: out, ..MemStat::default() };
        let w = [(0.0, at(0, 10, 100)), (5.0, at(2_048_000, 60, 356)), (10.0, at(0, 0, 612))];
        let m = window(&w).unwrap();
        assert_eq!((m.child_swap_peak_mib, m.child_major_faults, m.swap_out_mib), (2000.0, 50, 2.0));
        assert!(m.line().contains("2000 MiB in swap at most, 50 major faults"), "{}", m.line());
        assert_eq!(window(&[(0.0, MemStat::default()), (1.0, MemStat::default())]), None);
    }

    fn psi(file_id: u64, some_ms: u64, full_ms: u64) -> MemStat {
        MemStat { known: true, reclaim_stalls: full_ms, pressure: Some(Pressure { file_id, some_us: some_ms * 1000, full_us: full_ms * 1000 }), ..MemStat::default() }
    }

    #[test]
    fn pressure_needs_both_totals() {
        let some = "some avg10=3.97 avg60=3.20 avg300=2.60 total=5833\n";
        let full = "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n";
        assert_eq!(parse_pressure(&format!("{some}{full}")), Some((5833, 0)));
        assert_eq!(parse_pressure(some), None);
        assert_eq!(parse_pressure(""), None);
        assert_eq!(parse_cgroup("1:name=systemd:/x\n0::/a.slice/run-1.scope\n"), Some("/a.slice/run-1.scope"));
        assert_eq!(parse_cgroup("1:memory:/x\n"), None);
    }

    #[test]
    fn pressure_is_the_growth_over_the_window_and_its_worst_interval() {
        // Time lost before the window (900 / 800 ms) is not the window's.
        let m = window(&[(100.0, psi(7, 900, 800)), (105.0, psi(7, 1000, 850)), (110.0, psi(7, 2000, 1350)), (120.0, psi(7, 3000, 1950))]).unwrap();
        assert_eq!(m.pressure.total, Ok(Lost { at: 0.0, seconds: 20.0, some_ms: 2100.0, full_ms: 1150.0 }));
        // 500 ms in 5 s is worse than 600 ms in 10 s.
        assert_eq!(m.pressure.peak, Some(Lost { at: 5.0, seconds: 5.0, some_ms: 1000.0, full_ms: 500.0 }));
        let [counters, pressure, _] = m.lines();
        assert!(counters.contains("stalls: 1150 reclaim, 0 compaction"), "{counters}");
        assert_eq!(pressure, "perf memory   cgroup pressure: some 2100 ms (10.5 %), full 1150 ms (5.8 %) of 20 s | worst clean interval: some 1000 ms (20.0 %), full 500 ms (10.0 %) of the 5 s from +5 s");
        assert!(m.json().ends_with("\"cgroup_pressure\":{\"total\":{\"at_s\":0.0,\"seconds\":20.0,\"some_ms\":2100.0,\"full_ms\":1150.0},\"unavailable\":null,\"peak\":{\"at_s\":5.0,\"seconds\":5.0,\"some_ms\":1000.0,\"full_ms\":500.0}}}"), "{}", m.json());
    }

    #[test]
    fn a_missing_or_replaced_cgroup_is_unavailable_not_zero() {
        let none = MemStat { known: true, reclaim_stalls: 9, ..MemStat::default() };
        let m = window(&[(0.0, none), (5.0, none)]).unwrap();
        assert_eq!(m.pressure, PressureWindow { total: Err(Gap::Missing), peak: None });
        assert_eq!(m.lines()[1], "perf memory   cgroup pressure: unavailable (missing) | worst clean interval: unavailable");
        assert!(m.json().ends_with("\"cgroup_pressure\":{\"total\":null,\"unavailable\":\"missing\",\"peak\":null}}"), "{}", m.json());

        // One unread snapshot in the middle, the same cgroup at both ends: no total, the clean interval still counts.
        let m = window(&[(0.0, psi(7, 0, 0)), (5.0, psi(7, 20, 10)), (10.0, none), (15.0, psi(7, 90, 80))]).unwrap();
        assert_eq!(m.pressure.total, Err(Gap::Missing));
        assert_eq!(m.pressure.peak.map(|p| p.full_ms), Some(10.0));

        // Another cgroup with higher totals, and the same one with lower totals.
        let m = window(&[(0.0, psi(7, 5, 5)), (5.0, psi(8, 90, 90)), (10.0, psi(8, 91, 91)), (15.0, none)]).unwrap();
        assert_eq!((m.pressure.total, m.pressure.peak.map(|p| p.full_ms)), (Err(Gap::Rotated), Some(1.0)));
        assert!(m.lines()[1].contains("unavailable (rotated)"));
        let m = window(&[(0.0, psi(7, 50, 50)), (5.0, psi(7, 60, 10))]).unwrap();
        assert_eq!(m.pressure, PressureWindow { total: Err(Gap::Rotated), peak: None });
    }
}
