//! `perf memory`: whether the machine ran short of memory during the steady window.
//!
//! w255 ran at 10.9 fps and w254 at 17.5 on practically the same code. In the slow run the child's anonymous
//! memory left RAM halfway (cgroup `anon` -2.4 GB) with its own limit never reached. `perf host` sees only
//! CPU, so nothing in the report said so. Per snapshot this reads `/proc/vmstat` (the whole machine: swap traffic,
//! direct-reclaim and compaction stalls, page migrations) and the child's `VmSwap` and major faults.
//! Migrations and compaction stalls are kept apart from swap: they can come from our own `MADV_HUGEPAGE`
//! (`VICTORY_HUGEPAGES=0` turns the title-memory advice off), swap cannot.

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
    pub child_swap_kib: u64,
    pub child_major_faults: u64,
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
            k if k.starts_with("allocstall_") => m.reclaim_stalls += v,
            _ => {}
        }
    }
    m
}

/// `VmSwap` of a `/proc/<pid>/status` text, KiB (anonymous memory only; shared pages are not in it).
pub fn parse_vm_swap(status: &str) -> Option<u64> {
    status.lines().find_map(|l| l.strip_prefix("VmSwap:"))?.split_whitespace().next()?.parse().ok()
}

/// `majflt` of a `/proc/<pid>/stat` line, counted from the last `)` as the name may hold spaces.
pub fn parse_major_faults(stat: &str) -> Option<u64> {
    stat.get(stat.rfind(')')? + 1..)?.split_whitespace().nth(9)?.parse().ok()
}

impl MemStat {
    pub fn read(pid: u32) -> MemStat {
        #[cfg(target_os = "linux")]
        {
            let text = |path: String| std::fs::read_to_string(path).unwrap_or_default();
            MemStat {
                child_swap_kib: parse_vm_swap(&text(format!("/proc/{pid}/status"))).unwrap_or(0),
                child_major_faults: parse_major_faults(&text(format!("/proc/{pid}/stat"))).unwrap_or(0),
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

/// What happened between the first and the last snapshot of the steady window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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
    Some(Memory {
        seconds: last.0 - first.0,
        child_swap_peak_mib: most(|m| m.child_swap_kib) as f64 / 1024.0,
        child_major_faults: most(|m| m.child_major_faults).saturating_sub(first.1.child_major_faults),
        swap_in_mib: grown(|m| m.swap_in_pages) as f64 * PAGE_MIB,
        swap_out_mib: grown(|m| m.swap_out_pages) as f64 * PAGE_MIB,
        reclaim_stalls: grown(|m| m.reclaim_stalls),
        compact_stalls: grown(|m| m.compact_stalls),
        migrated_mib: grown(|m| m.migrated_pages) as f64 * PAGE_MIB,
    })
}

impl Memory {
    pub fn line(&self) -> String {
        format!(
            "perf memory   the child: {:.0} MiB in swap at most, {} major faults | whole machine over {:.0} s: swap in {:.0} MiB, out {:.0} MiB | stalls: {} reclaim, {} compaction | {:.0} MiB of pages migrated",
            self.child_swap_peak_mib,
            self.child_major_faults,
            self.seconds,
            self.swap_in_mib,
            self.swap_out_mib,
            self.reclaim_stalls,
            self.compact_stalls,
            self.migrated_mib,
        )
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"seconds\":{:.1},\"child_swap_peak_mib\":{:.1},\"child_major_faults\":{},\"swap_in_mib\":{:.1},\"swap_out_mib\":{:.1},\"reclaim_stalls\":{},\"compact_stalls\":{},\"migrated_mib\":{:.1}}}",
            self.seconds,
            self.child_swap_peak_mib,
            self.child_major_faults,
            self.swap_in_mib,
            self.swap_out_mib,
            self.reclaim_stalls,
            self.compact_stalls,
            self.migrated_mib,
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
        assert!(m.known && !parse_vmstat("").known);
    }

    #[test]
    fn the_childs_fields_are_read_past_a_name_with_spaces() {
        assert_eq!(parse_vm_swap("VmRSS:\t 10 kB\nVmSwap:\t  2048 kB\n"), Some(2048));
        // state ppid pgrp session tty tpgid flags minflt cminflt majflt
        assert_eq!(parse_major_faults("12 (a) b) S 1 2 3 4 5 6 100 101 42 0 9 9"), Some(42));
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
}
