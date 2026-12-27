//! Prepares the programs of a [`super::plan`] until the time is up.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_vulkan::pipeline_binary::{self, driver_cache};

use super::disk::{self, Disk};
use super::index::{Index, SUMMARY};
use super::{GROUPS, Job, Make, make_of};
use crate::pipeline::{compute, linked, vulkan, warm_index, warm_memory};

/// Default of `VICTORY_WARM_PARTS_S`.
const BUDGET_S: u64 = 180;
/// How long after the budget a program that was begun may still run.
const GRACE: Duration = Duration::from_secs(60);
/// A module above this takes the driver minutes and gigabytes: translated only.
const MAX_SPIRV: usize = 1 << 20;
/// Containers held at a time.
const SLICE: usize = 512;

/// Seconds one pass may take, from `VICTORY_WARM_PARTS_S`; 0 = no such step.
pub fn budget_s(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(BUDGET_S)
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Report {
    /// By group: prepared (now or before), given up, planned.
    pub groups: [[usize; 3]; GROUPS.len()],
    /// Done in this process.
    pub prepared: usize,
    pub parts: usize,
    pub refused: usize,
    /// On the disk by this step, this process and all before it.
    pub mib: u64,
    /// Bytes and count of stored part files (all processes) and SPIR-V files (all builds).
    pub part_bytes: u64,
    pub spirv_bytes: u64,
    pub part_count: u64,
    /// Bytes and count written by this process.
    pub run_part_bytes: u64,
    pub run_spirv_bytes: u64,
    pub run_part_count: u64,
    /// Why it stopped before the end, if it did.
    pub stopped: Option<String>,
    /// The driver trained its dictionary: a fresh process must go on.
    pub again: bool,
    /// Programs were still running when the grace was over: the process must end without waiting for them.
    pub stuck: usize,
    pub seconds: u64,
}

impl Report {
    /// The harness prints this line as it is.
    pub fn line(&self) -> String {
        let sum = |i: usize| self.groups.iter().map(|g| g[i]).sum::<usize>();
        let by: Vec<String> = GROUPS.iter().zip(&self.groups).filter(|(_, g)| g[2] > 0).map(|(n, g)| format!("{n} {}/{}", g[0], g[2])).collect();
        let bpp = self.part_bytes.checked_div(self.part_count).map_or_else(String::new, |b| format!(", {b} B/part"));
        format!(
            "{} of {} programs no load has bound are prepared ({}), {} given up, {} MiB on disk ({} MiB parts, {} MiB SPIR-V{bpp}){}",
            sum(0),
            sum(2),
            by.join(", "),
            sum(1),
            self.mib,
            self.part_bytes >> 20,
            self.spirv_bytes >> 20,
            self.stopped.as_ref().map_or_else(String::new, |w| format!("; stopped: {w}"))
        )
    }
}

/// What one program came to.
#[derive(Debug, PartialEq, Eq)]
enum Did {
    Parts(usize),
    /// Neither translator nor driver took it: asking again would say the same.
    Refused,
    /// Compiled after the dictionary appeared, so perhaps not stored.
    Lost,
}

/// `wrote` is told the size of a translation that is new on the disk.
fn prepare(job: &Job, container: &[u8], gate: &warm_memory::Gate, wrote: impl Fn(u64)) -> Did {
    let Ok((t, old)) = victory_shaders::fast_cache::translate_or_cached(&job.hash, container) else { return Did::Refused };
    if !old {
        wrote(disk::blocks(victory_shaders::fast_cache::entry_bytes(&job.hash)));
    }
    let make = make_of(victory_shaders::fast_cache::execution_model(&t.spirv), &job.bound);
    if make == Make::Nothing || t.spirv.len() > MAX_SPIRV {
        return Did::Parts(0);
    }
    drop(t);
    let Some(queue) = crate::record::shared() else { return Did::Lost };
    let device = queue.device();
    let Some(layout) = vulkan::layout_with_sets(device, &[]) else { return Did::Lost };
    let shader = |stage| crate::pipeline::shader(stage, container);
    let _admitted = gate.enter();
    let made: Vec<Result<(), String>> = match make {
        Make::Vertex(layouts) => {
            let vs = shader("vertex");
            layouts.iter().map(|(elements, topology)| linked::store_part::vertex(device, layout, &vs, elements, *topology)).collect()
        }
        Make::Mesh => vec![linked::store_part::mesh(device, layout, &shader("mesh"))],
        Make::Pixel(plain, dual) => {
            let ps = shader("pixel");
            [(plain, false), (dual, true)].into_iter().filter(|(on, _)| *on).map(|(_, dual)| linked::store_part::pixel(device, layout, &ps, dual)).collect()
        }
        Make::Compute => vec![if compute::warm(vec![shader("compute")]) { Ok(()) } else { Err("compute".to_owned()) }],
        Make::Nothing => Vec::new(),
    };
    if driver_cache::seen() {
        return Did::Lost;
    }
    if made.iter().any(Result::is_err) { Did::Refused } else { Did::Parts(made.len()) }
}

/// Counts of `jobs` by group from what is settled.
fn tally(jobs: &[Job], settled: impl Fn(&str) -> Option<bool>) -> [[usize; 3]; GROUPS.len()] {
    let mut out = [[0; 3]; GROUPS.len()];
    for j in jobs {
        let g = &mut out[j.group];
        g[2] += 1;
        match settled(&j.hash) {
            Some(true) => g[0] += 1,
            Some(false) => g[1] += 1,
            None => {}
        }
    }
    out
}

/// Prepares `jobs` in order on `threads` threads until `budget` is over. `fetch` gives the containers of some hashes.
pub fn run(jobs: &[Job], fetch: impl Fn(&BTreeSet<String>) -> HashMap<String, Vec<u8>>, threads: usize, budget: Duration) -> Result<Report, String> {
    let began = Instant::now();
    let queue = crate::record::shared().ok_or("no Vulkan device (run inside scripts/shell)")?;
    if !pipeline_binary::active(queue.device()) {
        return Err("needs the binary store (VICTORY_PIPELINE_STORE=binary)".to_owned());
    }
    let dir = victory_shaders::fast_cache::spirv_cache_dir().ok_or("no SPIR-V cache")?;
    let store = warm_index::dir().ok_or("no pipeline store")?;
    let disk = Disk::open(&store, &dir)?;
    let index = Index::open(&dir, &format!("{} | {} | {}", warm_index::salt(), warm_index::identity(&store), disk.id));
    let mut todo: Vec<&Job> = jobs.iter().filter(|j| index.settled(&j.hash).is_none()).collect();
    todo.sort_by_key(|j| index.tries(&j.hash));
    let job_mib = warm_memory::job_mib();
    let workers = warm_memory::workers_for(threads.clamp(1, todo.len().max(1)), warm_memory::headroom_mib(), 0, job_mib);
    crate::pipeline::big_gate::set_max(workers);

    // Threads that outlive the grace use these, so they live as long as the process.
    struct Shared {
        index: Index,
        disk: Disk,
        gate: warm_memory::Gate,
        now: Mutex<HashMap<String, bool>>,
        in_flight: Mutex<BTreeSet<String>>,
        parts: AtomicUsize,
        prepared: AtomicUsize,
        refused: AtomicUsize,
        stop: AtomicBool,
    }
    let sh: &'static Shared = Box::leak(Box::new(Shared {
        index,
        disk,
        gate: warm_memory::Gate::new(0, job_mib),
        now: Mutex::default(),
        in_flight: Mutex::default(),
        parts: AtomicUsize::new(0),
        prepared: AtomicUsize::new(0),
        refused: AtomicUsize::new(0),
        stop: AtomicBool::new(false),
    }));
    let work = |job: &Job, container: &[u8]| {
        sh.in_flight.lock().insert(job.hash.clone());
        sh.index.note('+', &job.hash);
        let did = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prepare(job, container, &sh.gate, |bytes| {
                sh.index.note('b', &bytes.to_string());
                sh.disk.translated(bytes);
            })
        })).unwrap_or(Did::Refused);
        sh.disk.settle();
        let (mark, settled) = match did {
            Did::Parts(n) => {
                sh.parts.fetch_add(n, Relaxed);
                sh.prepared.fetch_add(1, Relaxed);
                ('=', Some(true))
            }
            Did::Refused => {
                sh.refused.fetch_add(1, Relaxed);
                ('!', Some(false))
            }
            Did::Lost => ('-', None),
        };
        // Given up by the grace already: its line stands.
        if sh.in_flight.lock().remove(&job.hash) {
            sh.index.note(mark, &job.hash);
            if let Some(s) = settled {
                sh.now.lock().insert(job.hash.clone(), s);
            }
        }
    };
    let (mut stopped, mut stuck) = (None, 0);
    let enough = || if began.elapsed() >= budget { Some("the time is over".to_owned()) } else { sh.disk.full() };
    for slice in todo.chunks(SLICE) {
        stopped = stopped.or_else(enough);
        if stopped.is_some() || driver_cache::seen() {
            break;
        }
        let containers = fetch(&slice.iter().map(|j| j.hash.clone()).collect());
        let queue: Vec<(Job, Vec<u8>)> = slice.iter().filter_map(|j| Some(((*j).clone(), containers.get(&j.hash)?.clone()))).collect();
        drop(containers);
        let queue: std::sync::Arc<Vec<(Job, Vec<u8>)>> = std::sync::Arc::new(queue);
        let next = std::sync::Arc::new(AtomicUsize::new(0));
        let running: Vec<_> = (0..workers)
            .map(|_| {
                let (queue, next) = (queue.clone(), next.clone());
                std::thread::spawn(move || {
                    while !sh.stop.load(Relaxed)
                        && !driver_cache::seen()
                        && let Some((job, container)) = queue.get(next.fetch_add(1, Relaxed))
                    {
                        work(job, container);
                    }
                })
            })
            .collect();
        let mut beat = Instant::now();
        while !running.iter().all(std::thread::JoinHandle::is_finished) {
            std::thread::sleep(Duration::from_millis(50));
            sh.disk.settle();
            if stopped.is_none() {
                stopped = enough();
                sh.stop.store(stopped.is_some(), Relaxed);
            }
            if beat.elapsed() >= Duration::from_secs(30) {
                beat = Instant::now();
                println!("warm-parts   {} programs prepared so far, {:.0} s", sh.prepared.load(Relaxed), began.elapsed().as_secs_f64());
            }
            if began.elapsed() >= budget + GRACE {
                for hash in std::mem::take(&mut *sh.in_flight.lock()) {
                    println!("warm-parts   given up {}: over {} s", victory_shaders::names::label(&hash), GRACE.as_secs());
                    sh.index.note('!', &hash);
                    sh.now.lock().insert(hash, false);
                    stuck += 1;
                }
                break;
            }
        }
    }
    sh.disk.settle();
    let disk_stats = sh.disk.stats();
    let now = sh.now.lock().clone();
    let report = Report {
        groups: tally(jobs, |h| now.get(h).copied().or_else(|| sh.index.settled(h))),
        prepared: sh.prepared.load(Relaxed),
        parts: sh.parts.load(Relaxed),
        refused: sh.refused.load(Relaxed),
        mib: disk_stats.total_bytes() >> 20,
        part_bytes: disk_stats.part_bytes,
        spirv_bytes: disk_stats.spirv_bytes,
        part_count: disk_stats.part_count,
        run_part_bytes: disk_stats.run_part_bytes,
        run_spirv_bytes: disk_stats.run_spirv_bytes,
        run_part_count: disk_stats.run_part_count,
        again: driver_cache::seen() && stopped.is_none(),
        stopped,
        stuck,
        seconds: began.elapsed().as_secs(),
    };
    let _ = std::fs::write(dir.join(SUMMARY), report.line());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_time_is_three_minutes_unless_said_and_zero_is_off() {
        assert_eq!(budget_s(None), 180);
        assert_eq!(budget_s(Some(" 0 ")), 0);
        assert_eq!(budget_s(Some("600")), 600);
        assert_eq!(budget_s(Some("soon")), 180);
    }

    #[test]
    fn the_report_counts_by_family() {
        let job = |h: &str, group| Job { hash: h.into(), group, bound: Default::default() };
        let jobs = [job("a", 0), job("b", 0), job("c", 1), job("d", 1)];
        let groups = tally(&jobs, |h| match h {
            "a" | "c" => Some(true),
            "d" => Some(false),
            _ => None,
        });
        let r = Report {
            groups,
            mib: 7,
            part_bytes: 5 << 20,
            spirv_bytes: 2 << 20,
            part_count: 10,
            stopped: Some("the time is over".into()),
            ..Report::default()
        };
        assert_eq!(
            r.line(),
            "2 of 4 programs no load has bound are prepared (ptfx 1/2, siblings of bound programs 1/2), 1 given up, 7 MiB on disk (5 MiB parts, 2 MiB SPIR-V, 524288 B/part); stopped: the time is over"
        );
    }
}
