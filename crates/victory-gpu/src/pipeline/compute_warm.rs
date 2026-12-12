//! Offline compute warm (`victory precompile`): every compute pipeline a run
//! has seen, built into the *compute* `VkPipelineCache` file a run reads
//! (`vk_cache::compute_cache`), without booting the title.
//!
//! A game load queues ~200 giant (> 1 MiB SPIR-V) compute pipelines, 20-70 s
//! each in the driver, so a boot only gets through a few dozen. The driver's
//! cache does hit on a later boot (one kernel went 45 s -> 49 ms), so they are
//! compiled here once, on all cores, biggest first, and the cache file is
//! saved every [`SAVE_EVERY`] (an interrupted warm resumes from the file).
//!
//! Each pipeline is built by `compute::warm`, which runs the same `make` as a
//! run's bind: same translation (`compute::build_inputs`), layout, create
//! flags and cache, so a run's `Pipeline::compute` finds the entry.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::hot_pipelines::{Entry, parse_line};

/// How often the cache file is written while compiles go on.
pub const SAVE_EVERY: Duration = Duration::from_secs(300);

/// How often the warm looks at its own memory.
const WATCH_EVERY: Duration = Duration::from_secs(1);

/// The most resident + swapped memory the warm may hold:
/// `VICTORY_PRECOMPILE_MAX_MIB`, else half of `MemTotal` (`None` when neither
/// is known, i.e. off Linux).
fn memory_cap_mib() -> Option<u64> {
    if let Some(v) = std::env::var("VICTORY_PRECOMPILE_MAX_MIB").ok().and_then(|v| v.trim().parse().ok()) {
        return Some(v);
    }
    crate::host_os::memory_mib().map(|(_, total)| total / 2)
}

/// The log line a run writes when a compute compile starts.
const COMPILING: &str = "a title compute pipeline is being compiled";

/// A compute shader to build, with what is known of its size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wanted {
    pub hash: String,
    /// Translated SPIR-V size when a run log said it.
    pub spirv_bytes: Option<usize>,
}

fn is_hash(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// `text` without ANSI colour sequences (`ESC [ ... letter`).
fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for n in chars.by_ref() {
                if n.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// The value of `key=` in `line`.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = &line[line.find(key)? + key.len()..];
    rest.strip_prefix('=')?.split(|c: char| c.is_whitespace() || c == ',').next()
}

/// Shader hashes `text` names as candidates, in sorted order: a
/// `hot-shaders.txt` line that is a bare hash, a `hot-pipeline|c|<hash>`
/// entry, or a run log's "a title compute pipeline is being compiled
/// hash=... spirv_bytes=...". A hot-shaders hash may be a graphics shader:
/// the caller keeps only the ones whose container is a compute program.
pub fn extract_hashes(text: &str) -> Vec<Wanted> {
    let mut found: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut note = |hash: &str, bytes: Option<usize>| {
        let slot = found.entry(hash.to_ascii_lowercase()).or_default();
        *slot = (*slot).max(bytes);
    };
    for raw in text.lines() {
        let line = strip_ansi(raw);
        let trimmed = line.trim();
        if is_hash(trimmed) {
            note(trimmed, None);
        } else if let Some(Entry::Compute { hash }) = parse_line(&line) {
            note(&hash, None);
        } else if line.contains(COMPILING)
            && let Some(hash) = field(&line, "hash").filter(|h| is_hash(h))
        {
            note(hash, field(&line, "spirv_bytes").and_then(|n| n.parse().ok()));
        }
    }
    found.into_iter().map(|(hash, spirv_bytes)| Wanted { hash, spirv_bytes }).collect()
}

/// One build: the container and the best size estimate (translated SPIR-V
/// bytes when a log gave them, else the container's length).
pub struct Job {
    pub hash: String,
    pub container: Vec<u8>,
    pub size: usize,
}

impl Job {
    pub fn new(wanted: &Wanted, container: Vec<u8>) -> Job {
        let size = wanted.spirv_bytes.unwrap_or(container.len());
        Job { hash: wanted.hash.clone(), container, size }
    }
}

/// Biggest first (the long compiles start while every core is free and the
/// small ones fill the tail); ties by hash so the order is stable.
pub fn order_biggest_first(jobs: &mut [Job]) {
    order_with(jobs, super::compute::is_deferred_hash);
}

/// Suspects of a memory blow-up (`compute_poison`) last; before them the
/// deferred tier (`deferred`: ray-tracing resolves, ~200 of ~245 cold giants,
/// skipped live with `VICTORY_RAYTRACING=off`), then biggest first.
fn order_with(jobs: &mut [Job], deferred: impl Fn(&str) -> bool) {
    jobs.sort_by_cached_key(|j| {
        (super::compute_poison::suspect(&j.hash), deferred(&j.hash), std::cmp::Reverse(j.size), j.hash.clone())
    });
}

/// Keeps the jobs whose translated SPIR-V is giant (above the size that takes
/// a giant permit at run time, `compute::SERIALIZED_SPIRV`), each sized by its
/// SPIR-V, translated on `threads` threads (cached per translator build, as a
/// run translates). Answers the giants and how many did not translate.
pub fn keep_giants(jobs: Vec<Job>, threads: usize) -> (Vec<Job>, usize) {
    let next = AtomicUsize::new(0);
    let refused = AtomicUsize::new(0);
    let sizes: Vec<AtomicUsize> = jobs.iter().map(|_| AtomicUsize::new(0)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, jobs.len().max(1)) {
            s.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(at) else { break };
                    let shader = super::shader("compute", &job.container);
                    match victory_shaders::fast_cache::translate_or_cached(shader.hash(), shader.container()) {
                        Ok((t, _)) => {
                            sizes[at].store(t.spirv.len(), Ordering::Relaxed);
                        }
                        Err(_) => {
                            refused.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    let giants = jobs
        .into_iter()
        .zip(sizes)
        .filter_map(|(mut job, size)| {
            let size = size.into_inner();
            (size > super::compute::SERIALIZED_SPIRV).then(|| {
                job.size = size;
                job
            })
        })
        .collect();
    (giants, refused.into_inner())
}

/// `(hits, misses)` of the giant cache probe so far (`giant_probe`): a hit
/// is a giant already in the compute cache, skipped in milliseconds.
pub fn probe_counts() -> (u64, u64) {
    let c = super::giant_probe::counts();
    (c[0], c[1])
}

/// This process's resident and peak resident memory in MiB (`None` off Linux).
pub fn rss_mib() -> Option<(u64, u64)> {
    crate::host_os::own_resident_mib()
}

/// Whether `container` is a compute program (and only that).
pub fn is_compute(container: &[u8]) -> bool {
    super::compute::is_compute_container(container)
}

/// How a warm went.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Report {
    pub asked: usize,
    pub made: usize,
    pub refused: usize,
    pub seconds: u64,
}

impl Report {
    pub fn line(&self) -> String {
        format!(
            "compute        {} asked, {} in the compute cache, {} refused; {} s",
            self.asked, self.made, self.refused, self.seconds
        )
    }
}

/// One finished job, for the caller's progress line.
pub struct Done<'a> {
    pub hash: &'a str,
    pub size: usize,
    pub ok: bool,
    pub ms: f64,
    pub finished: usize,
    pub total: usize,
}

/// Builds `jobs` (in the order given: sort with [`order_biggest_first`]) on
/// `threads` threads against the run's device and writes the compute cache
/// every [`SAVE_EVERY`] and at the end. Giant compiles are bounded by
/// `giant_permit` (`threads` at once while `MemAvailable` allows).
pub fn build(jobs: &[Job], threads: usize, progress: impl Fn(&Done) + Sync) -> Report {
    let began = Instant::now();
    super::vk_cache::compute_saves_by_caller();
    let threads = threads.clamp(1, jobs.len().max(1));
    super::giant_permit::set_max_parallel(threads);
    let next = AtomicUsize::new(0);
    let finished = AtomicUsize::new(0);
    let made = AtomicUsize::new(0);
    let stop = parking_lot::Mutex::new(false);
    let wake = parking_lot::Condvar::new();
    let save = || {
        let Some(queue) = crate::record::shared() else { return };
        if let Some(cache) = super::vk_cache::compute_cache(queue.device())
            && let Err(why) = cache.save()
        {
            tracing::warn!(%why, "the warmed compute cache was not written");
        }
    };
    let cap = memory_cap_mib();
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut done = stop.lock();
            let mut saved = Instant::now();
            while !*done {
                if !wake.wait_for(&mut done, WATCH_EVERY).timed_out() {
                    continue;
                }
                if let (Some(cap), Some((rss, swap))) = (cap, super::giant_permit::own_rss_and_swap_mib())
                    && rss + swap > cap
                {
                    // Stop before the kernel's OOM killer does: it took the
                    // whole agent session at 25 GB + 52 GB swapped.
                    save();
                    super::compute_poison::blame_in_flight();
                    eprintln!(
                        "compute        stopped: this process holds {rss} MiB resident + {swap} MiB swapped, \
                         over the {cap} MiB cap (VICTORY_PRECOMPILE_MAX_MIB); the cache is saved, rerun to resume"
                    );
                    std::process::exit(3);
                }
                if saved.elapsed() >= SAVE_EVERY {
                    save();
                    saved = Instant::now();
                }
            }
        });
        std::thread::scope(|workers| {
            for _ in 0..threads {
                workers.spawn(|| {
                    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let at = Instant::now();
                        if super::compute_poison::suspect(&job.hash) {
                            // Suspects come last (`order_biggest_first`) and one at a
                            // time, so the next cap names the guilty one alone.
                            super::giant_permit::set_max_parallel(1);
                        }
                        let shader = super::shader("compute", &job.container);
                        let ok = super::compute::warm(vec![shader]);
                        made.fetch_add(usize::from(ok), Ordering::Relaxed);
                        let n = finished.fetch_add(1, Ordering::Relaxed) + 1;
                        progress(&Done {
                            hash: &job.hash,
                            size: job.size,
                            ok,
                            ms: at.elapsed().as_secs_f64() * 1e3,
                            finished: n,
                            total: jobs.len(),
                        });
                    }
                });
            }
        });
        *stop.lock() = true;
        wake.notify_all();
    });
    save();
    let made = made.load(Ordering::Relaxed);
    Report { asked: jobs.len(), made, refused: jobs.len() - made, seconds: began.elapsed().as_secs() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_come_from_hot_shaders_pipelines_and_run_logs() {
        let _serial = crate::test_serial::lock();
        let text = "\
5fdfc8d9993a7b3b
not a hash line
hot-pipeline|c|40e9956a6e4ab26a
hot-pipeline|g|97|-|3|-|vertex:a65d3d1c7388e353
2026-12-09T01:02:03Z  INFO victory_gpu::pipeline::compute: a title compute pipeline is being compiled hash=09df486f72209923 spirv_bytes=1500000
\u{1b}[2m2026\u{1b}[0m \u{1b}[32m INFO\u{1b}[0m a title compute pipeline is being compiled \u{1b}[3mhash\u{1b}[0m\u{1b}[2m=\u{1b}[0m02765e480405d562 \u{1b}[3mspirv_bytes\u{1b}[0m\u{1b}[2m=\u{1b}[0m2400000
a title compute pipeline is now a Vulkan pipeline hash=1111111111111111 ms=5
a title compute pipeline is being compiled hash=09df486f72209923 spirv_bytes=1600000
";
        let got = extract_hashes(text);
        let by: BTreeMap<_, _> = got.iter().map(|w| (w.hash.as_str(), w.spirv_bytes)).collect();
        assert_eq!(by.len(), 4, "{got:?}");
        assert_eq!(by["5fdfc8d9993a7b3b"], None);
        assert_eq!(by["40e9956a6e4ab26a"], None);
        assert_eq!(by["09df486f72209923"], Some(1_600_000), "the largest size seen");
        assert_eq!(by["02765e480405d562"], Some(2_400_000), "through colour codes");
        assert!(!by.contains_key("1111111111111111"), "a finished line is not a request");
    }

    #[test]
    fn jobs_run_biggest_first_with_a_stable_tie() {
        let _serial = crate::test_serial::lock();
        let w = |h: &str, b| Wanted { hash: h.into(), spirv_bytes: b };
        let mut jobs = vec![
            Job::new(&w("bbbbbbbbbbbbbbbb", None), vec![0; 10]),
            Job::new(&w("aaaaaaaaaaaaaaaa", Some(5_000_000)), vec![0; 10]),
            Job::new(&w("cccccccccccccccc", None), vec![0; 10]),
            Job::new(&w("dddddddddddddddd", Some(2_000_000)), vec![0; 10]),
        ];
        order_biggest_first(&mut jobs);
        let order: Vec<_> = jobs.iter().map(|j| j.hash.as_str()).collect();
        assert_eq!(
            order,
            ["aaaaaaaaaaaaaaaa", "dddddddddddddddd", "bbbbbbbbbbbbbbbb", "cccccccccccccccc"]
        );
        // A ray-tracing resolve goes after every other job, however big.
        order_with(&mut jobs, |h| h == "aaaaaaaaaaaaaaaa");
        let order: Vec<_> = jobs.iter().map(|j| j.hash.as_str()).collect();
        assert_eq!(order[3], "aaaaaaaaaaaaaaaa");
        assert_eq!(order[0], "dddddddddddddddd");
    }
}
