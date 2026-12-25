//! A process's proportional memory without `smaps_rollup`.
//!
//! `/proc/<pid>/smaps_rollup` walks every page of the process under its `mmap_lock` (240-400 ms at 17 GiB, w296), so
//! every `mmap`/`mprotect` of the title queues behind the reader, and a reader in another process is not in the
//! `mmap_census`. `scripts/heavy` starts each job in a systemd scope of its own, and that scope's `memory.stat` holds
//! the same number: anonymous pages, plus shared memory counted once however often it is mapped. Only the mapped files
//! are missing; `RssFile` of the process stands in for them (never less than their share).

/// Bytes: `anon + shmem` of `pid`'s own scope and `pid`'s `RssFile`. `None` off Linux and where the cgroup is not a
/// transient scope (then it holds other programs too, and the caller has to walk). The rest of the scope is counted:
/// for a game load that is the soak itself, tens of MiB.
pub fn proportional(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let read = |p: String| std::fs::read_to_string(p).ok();
        let path = own_scope(&read(format!("/proc/{pid}/cgroup"))?)?.to_owned();
        let mut stat = crate::pagecache::Memcg::default();
        crate::pagecache::parse_stat(&read(format!("/sys/fs/cgroup{path}/memory.stat"))?, &mut stat);
        let files = rss_file(&read(format!("/proc/{pid}/status"))?)?;
        (stat.anon > 0).then_some(stat.anon + stat.shmem + files)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

/// The cgroup path of a `/proc/<pid>/cgroup` text when it is a scope `systemd-run --scope` made for one command.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn own_scope(cgroup: &str) -> Option<&str> {
    let path = cgroup.lines().find_map(|l| l.strip_prefix("0::"))?.trim();
    let leaf = path.rsplit('/').next()?;
    (leaf.starts_with("run-") && leaf.ends_with(".scope")).then_some(path)
}

/// `RssFile` of a `/proc/<pid>/status` text, in bytes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn rss_file(status: &str) -> Option<u64> {
    let kib = status.lines().find_map(|l| l.strip_prefix("RssFile:"))?.split_whitespace().next()?.parse::<u64>().ok()?;
    Some(kib << 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_transient_scope_is_one_job() {
        let heavy = "0::/user.slice/user@1000.service/victory.slice/victory-heavy.slice/run-p3823353-i75116808.scope\n";
        assert!(own_scope(heavy).is_some_and(|p| p.starts_with('/') && p.ends_with(".scope")));
        assert_eq!(own_scope("0::/user.slice/user@1000.service/app.slice/app-terminal.service\n"), None);
        assert_eq!(own_scope("0::/user.slice/session-2.scope\n"), None, "a login session holds many programs");
        assert_eq!(own_scope(""), None);
    }

    #[test]
    fn the_file_part_is_read_in_kib() {
        assert_eq!(rss_file("VmRSS:\t  900 kB\nRssAnon:\t 400 kB\nRssFile:\t  500 kB\n"), Some(500 << 10));
        assert_eq!(rss_file("VmRSS:\t 900 kB\n"), None);
    }
}
