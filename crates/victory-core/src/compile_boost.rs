//! `VICTORY_COMPILE_CORES=auto` (the default): pipeline-compile workers live on
//! the E-cores while the title is busy, and spread over every core (at nice
//! +10) while it is not -- loading screens, intro movies, cutscenes, and the
//! world-load crawl where the title waits on our compiles with its P-core
//! threads idle.
//!
//! The title's demand is the CPU time of its own threads (`guest-*`, `title-main`)
//! from `/proc/self/task/*/stat`: compile workers and the driver's compiler
//! threads never read as "the title got busy" and flip the mode back (an
//! all-threads count read 22 "title" cores on a 16-thread P-core set).

use std::time::Duration;

#[cfg(target_os = "linux")]
use parking_lot::Mutex;

/// Registered compile-worker thread ids.
#[cfg(target_os = "linux")]
static WORKERS: Mutex<Vec<i32>> = Mutex::new(Vec::new());
pub(crate) static BOOSTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) const SAMPLE: Duration = Duration::from_millis(500);
/// Spread out below this share of the P-core threads (two samples running).
const BOOST_BELOW: f64 = 0.50;
/// Pull back above this share (one sample: the title gets its cores at once).
const RETREAT_ABOVE: f64 = 0.65;

/// What the governor does after one sample (`demand` in cores, out of `p_cores`).
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Step {
    Stay,
    Boost,
    Retreat,
}

/// The hysteresis: `quiet` counts consecutive quiet samples (updated in place).
pub fn decide(boosted: bool, demand: f64, p_cores: usize, quiet: &mut u32) -> Step {
    let share = demand / p_cores.max(1) as f64;
    if share < BOOST_BELOW {
        *quiet += 1;
    } else {
        *quiet = 0;
    }
    if boosted && share > RETREAT_ABOVE {
        Step::Retreat
    } else if !boosted && *quiet >= 2 {
        Step::Boost
    } else {
        Step::Stay
    }
}

pub fn boosted() -> bool {
    BOOSTED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use std::time::Instant;

    fn tid() -> i32 {
        // SAFETY: gettid has no preconditions.
        unsafe { libc::syscall(libc::SYS_gettid) as i32 }
    }

    fn mask_of(cpus: &[usize]) -> [u64; 16] {
        let mut mask = [0u64; 16];
        for &c in cpus.iter().filter(|&&c| c < 1024) {
            mask[c / 64] |= 1u64 << (c % 64);
        }
        mask
    }

    fn set_affinity(tid: i32, mask: &[u64; 16]) {
        unsafe extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        }
        // SAFETY: `mask` is a 128-byte cpu_set_t; a dead tid just fails.
        unsafe {
            sched_setaffinity(tid, std::mem::size_of_val(mask), mask.as_ptr());
        }
    }

    /// utime + stime ticks of one task's stat line (fields 14 and 15).
    pub(crate) fn ticks(stat: &str) -> Option<u64> {
        let rest = &stat[stat.rfind(')')? + 2..];
        let mut f = rest.split_whitespace();
        let utime: u64 = f.nth(11)?.parse().ok()?;
        let stime: u64 = f.next()?.parse().ok()?;
        Some(utime + stime)
    }

    /// Whether a thread name is the title's own (`guest-N`, `title-main`): the
    /// driver's compiler threads, stampers and precompilers are not demand.
    pub(crate) fn is_title(comm: &str) -> bool {
        comm.starts_with("guest-") || comm.starts_with("title-")
    }

    /// CPU ticks of the title's own threads (never a compile worker).
    fn title_ticks(skip: &[i32]) -> u64 {
        let Ok(dir) = std::fs::read_dir("/proc/self/task") else { return 0 };
        dir.flatten()
            .filter_map(|e| {
                let id: i32 = e.file_name().to_str()?.parse().ok()?;
                if skip.contains(&id) || !is_title(std::fs::read_to_string(e.path().join("comm")).ok()?.trim()) {
                    return None;
                }
                ticks(&std::fs::read_to_string(e.path().join("stat")).ok()?)
            })
            .sum()
    }

    pub fn register() {
        let id = tid();
        // SAFETY: `PRIO_PROCESS` with who = 0 is the calling thread on Linux.
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, 0, 10);
        }
        let topo = crate::topology::host();
        let cpus = if boosted() { all_cpus(topo) } else { topo.e_cores.clone() };
        if !cpus.is_empty() {
            set_affinity(id, &mask_of(&cpus));
        }
        WORKERS.lock().push(id);
        start();
    }

    fn all_cpus(topo: &crate::topology::Topology) -> Vec<usize> {
        topo.p_cores.iter().chain(&topo.e_cores).copied().collect()
    }

    fn start() {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let topo = crate::topology::host();
            if topo.e_cores.is_empty() || topo.p_cores.is_empty() {
                return;
            }
            let _ = std::thread::Builder::new().name("compile-boost".into()).spawn(move || {
                // SAFETY: sysconf has no preconditions.
                let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
                let (all, e) = (mask_of(&all_cpus(topo)), mask_of(&topo.e_cores));
                let mut last = (Instant::now(), title_ticks(&WORKERS.lock()));
                let mut quiet = 0;
                loop {
                    std::thread::sleep(SAMPLE);
                    let skip = WORKERS.lock().clone();
                    let now = (Instant::now(), title_ticks(&skip));
                    let secs = now.0.duration_since(last.0).as_secs_f64().max(1e-3);
                    let demand = now.1.saturating_sub(last.1) as f64 / hz / secs;
                    last = now;
                    let step = decide(boosted(), demand, topo.p_cores.len(), &mut quiet);
                    let mask = match step {
                        Step::Stay => continue,
                        Step::Boost => &all,
                        Step::Retreat => &e,
                    };
                    BOOSTED.store(step == Step::Boost, std::sync::atomic::Ordering::Relaxed);
                    for &t in &skip {
                        set_affinity(t, mask);
                    }
                    tracing::info!(
                        ?step,
                        title_cores = format_args!("{demand:.1}"),
                        workers = skip.len(),
                        "compile workers {}",
                        if step == Step::Boost { "spread over every core (the title is quiet)" } else { "back on the E-cores" }
                    );
                }
            });
        });
    }
}

#[cfg(target_os = "linux")]
pub use imp::register;

#[cfg(windows)]
pub use crate::compile_boost_win::{lower_current_thread, register};

#[cfg(not(any(target_os = "linux", windows)))]
pub fn register() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boosts_after_two_quiet_samples_and_retreats_at_once() {
        let mut q = 0;
        assert_eq!(decide(false, 2.0, 16, &mut q), Step::Stay);
        assert_eq!(decide(false, 2.0, 16, &mut q), Step::Boost);
        assert_eq!(decide(true, 9.0, 16, &mut q), Step::Stay, "between the thresholds");
        assert_eq!(decide(true, 11.0, 16, &mut q), Step::Retreat);
        assert_eq!(decide(false, 9.0, 16, &mut q), Step::Stay);
        assert_eq!(q, 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn task_stat_ticks_are_utime_plus_stime() {
        let line = "1234 (pipeline (1)) S 1 2 3 4 5 6 7 8 9 10 250 50 0 0 20 0";
        assert_eq!(imp::ticks(line), Some(300));
        assert!(imp::is_title("guest-19") && imp::is_title("title-main"));
        assert!(!imp::is_title("pipeline-0") && !imp::is_title("glcore-worker"));
    }
}
