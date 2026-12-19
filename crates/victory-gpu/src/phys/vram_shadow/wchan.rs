//! Where every thread of the process sits in the kernel, logged once when a shadow operation is stuck.
//!
//! w132 sides 1, 2 and 4 (`VICTORY_VRAM_SHADOW=1`): a demote on `heap-publish` and a creation on `vram-shadow`
//! stayed open 29 s, the demote past its readback (its bounded wait never gave up, so the copy had ended) and
//! the creation in `Protect`. The common call of the two is `mprotect`, and the readback's host write maps a
//! view (`mmap`): both take the process's address-space lock for writing. Which thread held that lock is not
//! in any log. This census answers it: each thread's name, state, kernel wait channel (`wchan`) and the system
//! call it is in (`syscall`: 9 mmap, 10 mprotect, 11 munmap, 16 ioctl, 28 madvise, 202 futex, 310
//! process_vm_readv), grouped by `(wchan, syscall)`. `VICTORY_VRAM_SHADOW_CENSUS_MS` (default 3000, `0` off): how
//! long a mark is open before the census runs; at most two censuses a run.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Milliseconds a mark is open before the census (`None`: off).
pub(super) fn after_ms() -> Option<u64> {
    static V: OnceLock<u64> = OnceLock::new();
    let ms = *V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_CENSUS_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3000));
    (ms != 0).then_some(ms)
}

/// One thread as `/proc` shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Thread {
    pub name: String,
    pub state: char,
    pub wchan: String,
    /// The system call number, `-1` when running in user space or not readable.
    pub syscall: i64,
}

/// The state letter of a `/proc/<pid>/task/<tid>/stat` line (the field after the `(comm)`).
pub(super) fn state_of(stat: &str) -> char {
    stat.rfind(')').and_then(|i| stat[i + 1..].trim_start().chars().next()).unwrap_or('?')
}

/// The system call number of a `/proc/.../syscall` line (`running` or unreadable: -1).
pub(super) fn syscall_of(line: &str) -> i64 {
    line.split_whitespace().next().and_then(|w| w.parse().ok()).unwrap_or(-1)
}

/// The groups of a census: `(wchan, syscall, state)` -> names, most threads first.
pub(super) fn groups(threads: &[Thread]) -> Vec<((String, i64, char), Vec<String>)> {
    let mut by: BTreeMap<(String, i64, char), Vec<String>> = BTreeMap::new();
    for t in threads {
        by.entry((t.wchan.clone(), t.syscall, t.state)).or_default().push(t.name.clone());
    }
    let mut out: Vec<_> = by.into_iter().collect();
    out.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
    out
}

#[cfg(target_os = "linux")]
fn read_threads() -> Vec<Thread> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/proc/self/task") else { return out };
    for e in dir.flatten() {
        let p = e.path();
        let read = |f: &str| std::fs::read_to_string(p.join(f)).unwrap_or_default();
        out.push(Thread {
            name: read("comm").trim().to_owned(),
            state: state_of(&read("stat")),
            wchan: match read("wchan").trim() {
                "" | "0" => "-".to_owned(),
                w => w.to_owned(),
            },
            syscall: syscall_of(&read("syscall")),
        });
    }
    out
}

#[cfg(not(target_os = "linux"))]
fn read_threads() -> Vec<Thread> {
    Vec::new()
}

/// Logs the census (at most twice a run). `why`: the stuck mark, for the log.
pub(super) fn census(why: &str) {
    static DONE: AtomicU32 = AtomicU32::new(0);
    if DONE.fetch_add(1, Relaxed) >= 2 {
        return;
    }
    let threads = read_threads();
    tracing::warn!(threads = threads.len(), why, "VICTORY_VRAM_SHADOW: thread census (a shadow operation is stuck)");
    for ((wchan, syscall, state), names) in groups(&threads) {
        let shown: Vec<&str> = names.iter().take(12).map(String::as_str).collect();
        tracing::warn!(wchan, syscall, state = %state, n = names.len(), names = shown.join(","), "VICTORY_VRAM_SHADOW: census");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_state_and_syscall_lines_parse() {
        assert_eq!(state_of("1234 (guest 2) D 1 2 3"), 'D');
        assert_eq!(state_of("1234 (a) b) S 1"), 'S', "a name with a paren: the last one ends it");
        assert_eq!(syscall_of("10 0x7 0x1000 0x0 0x0 0x0 0x0 0x7ffd 0x7f"), 10);
        assert_eq!(syscall_of("running"), -1);
        assert_eq!(syscall_of(""), -1);
    }

    #[test]
    fn groups_put_the_biggest_first() {
        let t = |n: &str, w: &str, s: i64| Thread { name: n.into(), state: 'S', wchan: w.into(), syscall: s };
        let g = groups(&[t("a", "futex_wait_queue", 202), t("b", "rwsem_down_write_slowpath", 10), t("c", "futex_wait_queue", 202)]);
        assert_eq!(g[0].1, vec!["a".to_string(), "c".to_string()]);
        assert_eq!(g[1].0, ("rwsem_down_write_slowpath".to_string(), 10, 'S'));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_census_of_this_process_finds_this_thread() {
        let me = std::thread::current().name().map(|n| n.chars().take(15).collect::<String>());
        let threads = read_threads();
        assert!(!threads.is_empty());
        if let Some(me) = me {
            assert!(threads.iter().any(|t| t.name == me), "{me} in {threads:?}");
        }
    }
}
