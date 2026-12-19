//! The run's own VRAM: what the card says the soaked process (and anything it
//! started) holds, sampled while it runs.
//!
//! The guard in [`crate::vram`] reads the *card* before a run starts; nothing
//! read what the run itself took, so a change that doubled the title's GPU
//! memory moved no number a report printed. `rss` answers that for host memory;
//! this is its counterpart on the card.
//!
//! `nvidia-smi --query-compute-apps` lists every process with a context on the
//! card -- graphics clients too (type `C+G` for a Vulkan title) -- with its
//! `used_memory` in MiB. That is a ~36 ms process spawn, so it runs on its own
//! thread once a second ([`PERIOD`]) rather than in the soak's poll loop, which
//! polls every few milliseconds. The child's descendants are summed with it:
//! a soaked command may be a wrapper (`env`, a shell) around the process that
//! owns the context.
//!
//! As with the guard, a host with no `nvidia-smi` is not a failure: the
//! sampler finds nothing and the report says the VRAM was not measured.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// How often the card is asked.
const PERIOD: Duration = Duration::from_secs(1);

/// What the samples came to, in MiB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessVram {
    /// The most the process tree held at once.
    pub peak: u64,
    /// What it held at the last sample that found it.
    pub end: u64,
    /// When the peak was sampled, from the sampler's start.
    pub peak_at: Duration,
    /// Samples that found the process on the card.
    pub found: u32,
    /// Samples taken (a sample of a card that could not be asked is not one).
    pub samples: u32,
}

impl ProcessVram {
    /// The `report.txt` line.
    pub fn line(vram: Option<&ProcessVram>) -> String {
        match vram {
            Some(v) if v.found > 0 => format!(
                "vram          {} MiB at end, {} MiB peak (at {:.1}s) · this process tree, {} of {} samples on the card",
                v.end,
                v.peak,
                v.peak_at.as_secs_f64(),
                v.found,
                v.samples
            ),
            Some(v) => format!(
                "vram          0 MiB: the process never held card memory ({} samples)",
                v.samples
            ),
            None => "vram          not measured (no nvidia-smi answer)".to_owned(),
        }
    }

    /// The `report.json` value: an object, or `null` when nothing was measured.
    pub fn json(vram: Option<&ProcessVram>) -> String {
        vram.map_or_else(
            || "null".to_owned(),
            |v| {
                format!(
                    "{{\"peak_mib\":{},\"end_mib\":{},\"peak_at_s\":{:.3},\"found\":{},\"samples\":{}}}",
                    v.peak,
                    v.end,
                    v.peak_at.as_secs_f64(),
                    v.found,
                    v.samples
                )
            },
        )
    }

    /// Folds one sample in: `used` is the tree's MiB, `None` when it held none.
    fn add(&mut self, used: Option<u64>, at: Duration) {
        self.samples += 1;
        let Some(used) = used else { return };
        self.found += 1;
        self.end = used;
        if used > self.peak || self.found == 1 {
            self.peak = used;
            self.peak_at = at;
        }
    }
}

/// A sampler running beside one soak.
pub struct Sampler {
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<Option<ProcessVram>>>,
    clocks: Arc<Mutex<Vec<crate::gpu_clocks::Sample>>>,
    thread: Option<JoinHandle<()>>,
}

impl Sampler {
    /// Starts sampling `pid` and its descendants.
    pub fn start(pid: u32) -> Sampler {
        let stop = Arc::new(AtomicBool::new(false));
        let state: Arc<Mutex<Option<ProcessVram>>> = Arc::new(Mutex::new(None));
        let clocks: Arc<Mutex<Vec<crate::gpu_clocks::Sample>>> = Arc::new(Mutex::new(Vec::new()));
        let thread = {
            let (stop, state, clocks) = (Arc::clone(&stop), Arc::clone(&state), Arc::clone(&clocks));
            std::thread::Builder::new()
                .name("vram-sampler".to_owned())
                .spawn(move || {
                    let began = Instant::now();
                    let want_clocks = crate::gpu_clocks::enabled();
                    let mut tick = 0u32;
                    while !stop.load(Ordering::Acquire) {
                        tick += 1;
                        if want_clocks && tick % 2 == 0 {
                            let sample = crate::gpu_strikes::nvidia_smi(&crate::gpu_clocks::ARGS).and_then(|o| crate::gpu_clocks::first(&String::from_utf8_lossy(&o.stdout)));
                            clocks.lock().extend(sample);
                        }
                        if let Some(apps) = query() {
                            let used = tree_usage(&apps, &tree_of(pid));
                            state
                                .lock()
                                .get_or_insert_with(ProcessVram::default)
                                .add(used, began.elapsed());
                        }
                        // Sleep in slices, so `finish` is not held a second.
                        let next = Instant::now() + PERIOD;
                        while Instant::now() < next && !stop.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                    }
                })
                .ok()
        };
        Sampler {
            stop,
            state,
            clocks,
            thread,
        }
    }

    /// Stops asking the card: the run is in GPU trouble, and an `nvidia-smi`
    /// into a hung driver is one more RPC queued behind the hang (at 07:24 it
    /// was an `nvidia-smi` whose GSP call timed out).
    pub fn halt(&self) {
        self.stop.store(true, Ordering::Release);
    }

    /// Stops sampling and returns what was seen (`None`: no sample answered).
    /// Waits at most 2 s for the thread: one stuck in the driver is left
    /// behind rather than holding the report (`ab-off2` never wrote one).
    pub fn finish(self) -> Option<ProcessVram> {
        self.finish_with_clocks().0
    }

    /// [`finish`](Self::finish), plus the `nvidia-smi` clock samples taken on the way (`gpu_clocks`).
    pub fn finish_with_clocks(mut self) -> (Option<ProcessVram>, Vec<crate::gpu_clocks::Sample>) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let until = Instant::now() + Duration::from_secs(2);
            while !thread.is_finished() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(10));
            }
            if thread.is_finished() {
                let _ = thread.join();
            }
        }
        (*self.state.lock(), std::mem::take(&mut *self.clocks.lock()))
    }
}

/// `(pid, MiB)` for every process with a context on the card.
fn query() -> Option<Vec<(u32, u64)>> {
    let output = crate::gpu_strikes::nvidia_smi(&[
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ])?;
    output
        .status
        .success()
        .then(|| parse(&String::from_utf8_lossy(&output.stdout)))
}

/// Parses `nvidia-smi`'s `pid, used_memory` lines; one it cannot read is
/// skipped (a `[N/A]` the driver prints for a process it cannot account).
fn parse(text: &str) -> Vec<(u32, u64)> {
    text.lines()
        .filter_map(|line| {
            let mut parts = line.split(',').map(str::trim);
            Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
        })
        .collect()
}

/// The MiB the processes in `tree` hold, or `None` when none of them is on the card.
fn tree_usage(apps: &[(u32, u64)], tree: &HashSet<u32>) -> Option<u64> {
    let mut found = false;
    let total = apps
        .iter()
        .filter(|(pid, _)| tree.contains(pid))
        .inspect(|_| found = true)
        .map(|(_, mib)| mib)
        .sum();
    found.then_some(total)
}

/// `pid` and every process descended from it, from `/proc/<pid>/task/*/children`.
/// Windows: Toolhelp's parent ids.
#[cfg(windows)]
fn tree_of(pid: u32) -> HashSet<u32> {
    crate::winhost::proc::tree_of(pid)
}

#[cfg(not(windows))]
fn tree_of(pid: u32) -> HashSet<u32> {
    let mut tree = HashSet::from([pid]);
    let mut queue = vec![pid];
    while let Some(parent) = queue.pop() {
        let Ok(tasks) = std::fs::read_dir(format!("/proc/{parent}/task")) else {
            continue;
        };
        for task in tasks.flatten() {
            let Ok(children) = std::fs::read_to_string(task.path().join("children")) else {
                continue;
            };
            for child in children.split_whitespace().filter_map(|c| c.parse().ok()) {
                if tree.insert(child) {
                    queue.push(child);
                }
            }
        }
    }
    tree
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_query_answer_and_skips_what_it_cannot_read() {
        let text = "2276, 26\n19942, 322\n 777 , [N/A]\n\n";
        assert_eq!(parse(text), vec![(2276, 26), (19942, 322)]);
    }

    #[test]
    fn only_the_tree_is_counted_and_absence_is_not_zero() {
        let apps = [(1, 100), (2, 30), (3, 7)];
        assert_eq!(tree_usage(&apps, &HashSet::from([2, 3, 99])), Some(37));
        assert_eq!(tree_usage(&apps, &HashSet::from([42])), None);
    }

    #[test]
    fn peak_end_and_counts_fold_as_sampled() {
        let mut v = ProcessVram::default();
        v.add(None, Duration::from_secs(0));
        v.add(Some(10), Duration::from_secs(1));
        v.add(Some(322), Duration::from_secs(5));
        v.add(Some(273), Duration::from_secs(6));
        assert_eq!((v.peak, v.end, v.found, v.samples), (322, 273, 3, 4));
        assert_eq!(v.peak_at, Duration::from_secs(5));
        assert!(ProcessVram::line(Some(&v)).contains("273 MiB at end, 322 MiB peak"));
        assert!(ProcessVram::json(Some(&v)).contains("\"peak_mib\":322"));
        assert_eq!(ProcessVram::json(None), "null");
    }

    #[test]
    fn the_tree_holds_this_process() {
        assert!(tree_of(std::process::id()).contains(&std::process::id()));
    }
}
