//! Building the hot pipelines offline (`hot_pipelines::build`): translate every
//! entry's shaders, drop the pipelines whose final SPIR-V and state were built
//! before ([`super::warm_index`]), compile the rest, write both caches and the
//! index (also every `VICTORY_WARM_CHECKPOINT_S`, default 900, so a killed
//! multi-hour warm keeps what it made). A quad-masked twin's entry (`|quad:`)
//! builds the twin the run would: same name, same rewritten pixel module.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::Shader;
use super::hot_pipelines::{Entry, discard_source, split_quad};
use super::record::STAGES;
use super::warm_index;

/// What [`build`] did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Report {
    pub asked: usize,
    pub made: usize,
    /// Refused by the translator or the driver.
    pub refused: usize,
    /// A shader of the entry was not among the containers given.
    pub missing: usize,
    /// Not compiled: the same SPIR-V and state is in the built index.
    pub unchanged: usize,
    pub seconds: u64,
    /// Wall seconds of the translate/key phase and of the compile phase.
    pub translate_seconds: u64,
    pub compile_seconds: u64,
    /// The slowest compiles: (milliseconds, `compute:HASH` or `stage:HASH+stage:HASH`), slowest first.
    pub slowest: Vec<(u64, String)>,
    /// Left for another process: the driver trained its dictionary here (`pipeline_binary::driver_cache`).
    pub left: usize,
    /// How many compile workers ran and why (`warm_memory`); empty when nothing was compiled.
    pub workers: String,
}

impl Report {
    /// One `pipelines     slow ...` line per slow compile (the harness's `warm` section reads them).
    /// `warm-up      N compile workers of M asked: ...`, when anything was compiled.
    pub fn workers_line(&self) -> Option<String> {
        (!self.workers.is_empty()).then(|| format!("warm-up      {}", self.workers))
    }

    pub fn slow_lines(&self) -> Vec<String> {
        self.slowest.iter().map(|(ms, what)| format!("pipelines     slow {ms} ms {what}")).collect()
    }

    /// The harness reads `N asked, M built ..., K refused, L missing` out of this.
    pub fn line(&self) -> String {
        format!(
            "pipelines     {} asked, {} built into the driver cache, {} refused, {} missing a shader; {} s \
             (translate {} s, compile {} s; {} unchanged: same SPIR-V as an earlier build)",
            self.asked,
            self.made,
            self.refused,
            self.missing,
            self.seconds,
            self.translate_seconds,
            self.compile_seconds,
            self.unchanged
        )
    }
}

/// Slow compiles kept in a [`Report`].
const SLOWEST: usize = 10;

fn entry_label(entry: &Entry) -> String {
    match entry {
        Entry::Compute { hash } => format!("compute:{hash}"),
        Entry::Graphics { shaders, .. } => shaders.iter().map(|(st, h)| format!("{st}:{h}")).collect::<Vec<_>>().join("+"),
    }
}

fn stage_static(name: &str) -> Option<&'static str> {
    STAGES.iter().copied().find(|s| *s == name)
}

/// The shader of one stage of an entry, the run's own twin for `<hash>@q<bits>`;
/// `None` when its container was not given.
fn stage_shader(stage: &str, hash: &str, containers: &HashMap<String, Vec<u8>>) -> Option<Arc<Shader>> {
    let (source, quad) = split_quad(hash);
    let stage = stage_static(stage)?;
    match quad {
        Some(bits) if source == discard_source() => Some(super::quad_mask::discard_only_twin(bits)),
        Some(bits) => Some(super::quad_mask::twin_of(&super::shader(stage, containers.get(source)?), bits)),
        None => Some(super::shader(stage, containers.get(source)?)),
    }
}

/// `containers` as `warm_index::entry_key` must see them for `entry`: a twin's
/// pixel stage is looked up under its `<hash>@q<bits>` name.
fn containers_for<'a>(entry: &Entry, containers: &'a HashMap<String, Vec<u8>>) -> Cow<'a, HashMap<String, Vec<u8>>> {
    let Entry::Graphics { shaders, .. } = entry else { return Cow::Borrowed(containers) };
    if !shaders.iter().any(|(_, h)| split_quad(h).1.is_some()) {
        return Cow::Borrowed(containers);
    }
    let of = |name: &str| {
        let source = split_quad(name).0;
        let bytes = if source == discard_source() {
            super::quad_mask::discard_only_container().to_vec()
        } else {
            containers.get(source)?.clone()
        };
        Some((name.to_owned(), bytes))
    };
    Cow::Owned(shaders.iter().filter_map(|(_, h)| of(h)).collect())
}

/// The module a twin builds from its source's translation, so that its key is
/// not the plain pipeline's (which would skip it as unchanged).
fn masked_module(hash: &str, container: &[u8], spirv: Vec<u8>) -> Vec<u8> {
    let (source, Some(bits)) = split_quad(hash) else { return spirv };
    let twin = stage_shader("pixel", hash, &HashMap::from([(source.to_owned(), container.to_vec())]));
    twin.and_then(|twin| {
        debug_assert_eq!(twin.quad_pixels(), Some(bits));
        super::quad_mask::pixel(&twin, &spirv)
    })
    .unwrap_or(spirv)
}

pub(super) fn interface_bytes(c: &victory_shaders::fast_cache::CachedSpirv) -> Vec<u8> {
    let mut out = Vec::new();
    for (loc, kind) in &c.vertex_inputs {
        out.extend_from_slice(&loc.to_le_bytes());
        out.push(*kind);
    }
    out.push(0xff);
    for o in &c.vertex_outputs {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.push(0xff);
    out.extend_from_slice(&c.root_cbvs);
    out.push(0xff);
    out.extend_from_slice(&c.root_srvs);
    out
}

fn save_caches() {
    if let Some(queue) = crate::record::shared() {
        let device = queue.device();
        for cache in [super::vk_cache::cache(device), super::vk_cache::compute_cache(device)].into_iter().flatten() {
            if let Err(why) = cache.save() {
                tracing::warn!(%why, "the warmed pipeline cache was not written");
            }
        }
    }
}

/// One entry's compile outcome (0 made, 1 refused, 2 missing); a panic in it
/// is a refusal logged with its message, so the worker goes on to the next entry.
fn catch_outcome(entry: &Entry, f: impl FnOnce() -> usize) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p.downcast_ref::<&str>().map(|s| (*s).to_owned()).or_else(|| p.downcast_ref::<String>().cloned());
        tracing::warn!(entry = %entry.format(), "translator panic: {}: the warm goes on", msg.unwrap_or_default());
        1
    })
}

#[cfg(test)]
mod panic_tests {
    use super::*;

    #[test]
    fn a_panicking_compile_is_counted_refused_and_the_worker_lives() {
        let e = Entry::Compute { hash: "00".into() };
        assert_eq!(catch_outcome(&e, || panic!("boom")), 1);
        assert_eq!(catch_outcome(&e, || 0), 0);
    }
}

/// Opens both caches (so the memory they hold is counted before the compile
/// workers are sized) and returns the larger one's loaded size in MiB: what a
/// checkpoint's save holds once more while it writes.
fn open_caches_mib() -> u64 {
    let Some(queue) = crate::record::shared() else { return 0 };
    let device = queue.device();
    [super::vk_cache::cache(device), super::vk_cache::compute_cache(device)]
        .into_iter()
        .flatten()
        .map(|c| c.loaded() as u64 >> 20)
        .max()
        .unwrap_or(0)
}

/// Builds `entries` against the run's device and caches, then writes both
/// caches out. `containers` maps shader hash -> bytes.
///
/// Translation runs on `threads` threads; compiles on as many of them as the
/// memory left once the caches are open allows ([`super::warm_memory`]); the
/// giant-compile permit of the normal path still bounds the multi-MiB ones
/// (`VICTORY_WARM_GIANT_PARALLEL`, default the compile workers).
pub fn build(entries: &[Entry], containers: &HashMap<String, Vec<u8>>, threads: usize) -> Report {
    let began = Instant::now();
    super::vk_cache::compute_saves_by_caller();
    let workers = threads.clamp(1, entries.len().max(1));
    // Before any key: opening the device sets how a twin's pixels are left out (`quad_mask::init`).
    let _ = crate::record::shared();

    // Phase 1: the final SPIR-V of every entry (translations come from the
    // translator build's cache; a new translator translates here) -> its key.
    let translator = victory_shaders::fast_cache::TRANSLATOR_HASH;
    let force = std::env::var_os("VICTORY_WARM_FORCE").is_some_and(|v| v != "0");
    let dir = warm_index::dir();
    let mut done = dir.as_deref().filter(|_| !force).map(warm_index::load).unwrap_or_default();
    let keys: Vec<Mutex<Option<String>>> = entries.iter().map(|_| Mutex::new(None)).collect();
    if dir.is_some() {
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= entries.len() {
                            break;
                        }
                        let key = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let containers = containers_for(&entries[i], containers);
                        let key = warm_index::entry_key(&entries[i], &containers, translator, |hash, c| {
                            let (t, _) = victory_shaders::fast_cache::translate_or_cached(split_quad(hash).0, c).ok()?;
                            let iface = interface_bytes(&t);
                            Some((masked_module(hash, c, t.spirv), iface))
                        });
                            key
                        }))
                        .unwrap_or_else(|_| {
                            tracing::warn!(entry = %entries[i].format(), "translator panic while keying a warm entry: left to the compile phase");
                            None
                        });
                        *keys[i].lock() = match key {
                            Some(Ok(k)) => Some(k),
                            // A refusal is retried by every compile of a new translator.
                            _ => None,
                        };
                    }
                });
            }
        });
    }
    let keys: Vec<Option<String>> = keys.into_iter().map(Mutex::into_inner).collect();
    use victory_vulkan::pipeline_binary::driver_cache;
    let (mut todo, unchanged) = if force { ((0..entries.len()).collect(), 0) } else { warm_index::plan(&keys, &done) };
    if driver_cache::off() {
        // Big programs last: one that is still compiling when the dictionary appears is lost and made again.
        todo.sort_by_cached_key(|&i| containers_for(&entries[i], containers).iter().filter(|(h, _)| entries[i].hashes().iter().any(|n| n == h)).map(|(_, c)| c.len()).sum::<usize>());
    }
    let translate_seconds = began.elapsed().as_secs();
    tracing::info!(entries = entries.len(), unchanged, todo = todo.len(), translate_seconds, "warm: keys computed");

    if !todo.is_empty() && crate::record::shared().is_none() {
        // b26c: outside `scripts/shell` every compile below is refused at once, exit 0.
        println!("warm-up      no Vulkan device: all {} compiles will be refused (run inside scripts/shell)", todo.len());
    }

    // Phase 2: compile what the index does not cover, on as many workers as
    // the memory left with both caches open holds.
    let job_mib = super::warm_memory::job_mib();
    let save_mib = if todo.is_empty() { 0 } else { open_caches_mib() };
    let (compilers_n, memory) = if todo.is_empty() {
        (1, String::new())
    } else {
        let headroom = super::warm_memory::headroom_mib();
        let n = super::warm_memory::workers_for(workers.min(todo.len()), headroom, save_mib, job_mib);
        let note = format!(
            "{n} compile workers of {} asked: {} MiB free once the caches are open, {save_mib} MiB kept for a \
             cache save + {} slack, {job_mib} MiB per compile (VICTORY_WARM_JOB_MIB)",
            workers.min(todo.len()),
            headroom.map_or_else(|| "unlimited".to_owned(), |h| h.to_string()),
            super::warm_memory::SLACK_MIB,
        );
        tracing::info!(workers = n, asked = workers, ?headroom, save_mib, job_mib, "warm: compile workers sized to memory");
        (n, note)
    };
    super::big_gate::set_max(compilers_n);
    let giant = std::env::var("VICTORY_WARM_GIANT_PARALLEL").ok().and_then(|v| v.parse().ok()).unwrap_or(compilers_n);
    super::giant_permit::set_max_parallel(giant.max(1));
    let gate = super::warm_memory::Gate::new(save_mib, job_mib);
    let compile_began = Instant::now();
    let next = AtomicUsize::new(0);
    let counts = [const { AtomicUsize::new(0) }; 3];
    let stored = AtomicUsize::new(0);
    let completed: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let timed: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());
    let finished = AtomicBool::new(false);
    // `+ entry` before a compile, `- entry` after it: a crash inside the driver's compiler leaves the entries it was
    // at, which `scripts/warmd` prints. Nothing else names them.
    let journal = dir.as_deref().and_then(|d| std::fs::File::create(d.join("warm-inflight.txt")).ok()).map(Mutex::new);
    let note = |mark: char, entry: &Entry| {
        use std::io::Write;
        if let Some(j) = &journal {
            let _ = j.lock().write_all(format!("{mark} {}\n", entry.format()).as_bytes());
        }
    };
    let checkpoint = Duration::from_secs(
        std::env::var("VICTORY_WARM_CHECKPOINT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(900),
    );
    let shader_of = |stage: &str, hash: &str| stage_shader(stage, hash, containers);
    std::thread::scope(|s| {
        // A line whenever the counts moved: the harness stops a warm that prints nothing for 20 min.
        s.spawn(|| {
            let mut last = (usize::MAX, 0);
            let mut waited = 0;
            while !finished.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                waited += 1;
                if waited % 60 != 0 {
                    continue;
                }
                let now = counts.iter().map(|c| c.load(Ordering::Relaxed)).sum::<usize>();
                let started = next.load(Ordering::Relaxed).min(todo.len());
                if (now, started) != last {
                    println!("warm-up      {now} of {} pipelines compiled so far, {} started", todo.len(), started);
                    last = (now, started);
                }
            }
        });
        if let Some(dir) = dir.as_deref() {
            let (completed, finished, done) = (&completed, &finished, &done);
            s.spawn(move || {
                let mut last = Instant::now();
                while !finished.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(500));
                    if last.elapsed() < checkpoint {
                        continue;
                    }
                    let snapshot = completed.lock().clone();
                    save_caches();
                    let mut now = done.clone();
                    now.extend(snapshot);
                    let _ = warm_index::save(dir, &now);
                    last = Instant::now();
                }
            });
        }
        let compilers: Vec<_> = (0..compilers_n)
            .map(|_| {
                s.spawn(|| {
                    while let Some(&i) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if driver_cache::seen() {
                            break;
                        }
                        let entry = &entries[i];
                        let _admitted = gate.enter();
                        let started = Instant::now();
                        note('+', entry);
                        let outcome = catch_outcome(entry, || match entry {
                            Entry::Compute { hash } => match shader_of("compute", hash) {
                                Some(sh) => usize::from(!super::compute::warm(vec![sh])),
                                None => 2,
                            },
                            Entry::Graphics { color, depth, topology, elements, shaders, dual } => {
                                let all: Option<Vec<_>> = shaders.iter().map(|(st, h)| shader_of(st, h)).collect();
                                match all {
                                    Some(all) => usize::from(!super::vulkan::warm(&all, color, *depth, *topology, elements, *dual)),
                                    None => 2,
                                }
                            }
                        });
                        note('-', entry);
                        if outcome == 0 {
                            super::slow_list::note(&entry.format(), started.elapsed());
                        }
                        timed.lock().push((started.elapsed().as_millis() as u64, entry_label(entry)));
                        // 0 made, 1 refused, 2 missing
                        counts[outcome].fetch_add(1, Ordering::Relaxed);
                        // Built after the dictionary appeared: perhaps not stored, so the next process looks again.
                        if let (0, false, Some(k)) = (outcome, driver_cache::seen(), keys[i].as_ref()) {
                            stored.fetch_add(1, Ordering::Relaxed);
                            completed.lock().push(k.clone());
                        }
                    }
                })
            })
            .collect();
        for c in compilers {
            let _ = c.join();
        }
        finished.store(true, Ordering::Relaxed);
    });
    save_caches();
    if let Some(dir) = dir.as_deref() {
        done.extend(completed.into_inner());
        if let Err(why) = warm_index::save(dir, &done) {
            tracing::warn!(%why, "the warm index was not written");
        }
    }
    let [made, refused, missing] = [0, 1, 2].map(|i| counts[i].load(Ordering::Relaxed));
    Report {
        asked: entries.len(),
        made,
        refused,
        missing,
        unchanged,
        left: if driver_cache::seen() { todo.len().saturating_sub(stored.load(Ordering::Relaxed) + refused + missing) } else { 0 },
        seconds: began.elapsed().as_secs(),
        translate_seconds,
        compile_seconds: compile_began.elapsed().as_secs(),
        workers: memory,
        slowest: {
            let mut t = timed.into_inner();
            t.sort_by(|a, b| b.0.cmp(&a.0));
            t.truncate(SLOWEST);
            t
        },
    }
}

#[cfg(test)]
mod quad_tests {
    use super::*;

    /// What a run records for a twin builds the run's twin in a warm, under a key of its own.
    #[test]
    fn a_recorded_twin_warms_the_runs_twin_under_its_own_key() {
        let _serial = crate::test_serial::lock();
        let container = super::super::quad_mask::discard_only_container().to_vec();
        let vs = super::super::shader("vertex", b"warm quad vs");
        let ps = super::super::shader("pixel", b"warm quad ps");
        let containers = HashMap::from([
            (vs.hash().to_owned(), b"warm quad vs".to_vec()),
            (ps.hash().to_owned(), b"warm quad ps".to_vec()),
        ]);
        let run = [
            [vs.clone(), ps.clone()],
            [vs.clone(), super::super::quad_mask::twin_of(&ps, 0b0101)],
            [vs.clone(), super::super::quad_mask::twin_of(&ps, 0b1010)],
            [vs.clone(), super::super::quad_mask::discard_only_twin(0b0011)],
        ];
        // With run-time masks a book's fixed twins all read as the one (`hot_pipelines` tests that).
        let dynamic = super::super::quad_mask::dynamic();
        let run = if dynamic {
            vec![
                [vs.clone(), ps.clone()],
                [vs.clone(), super::super::quad_mask::twin_of(&ps, super::super::quad_mask::DYNAMIC)],
                [vs.clone(), super::super::quad_mask::discard_only_twin(super::super::quad_mask::DYNAMIC)],
            ]
        } else {
            run.to_vec()
        };
        // An empty pixel module stands for every stage's translation.
        let spirv = victory_spirv_emit::translate(&container).expect("translates").spirv;
        let mut keys = std::collections::HashSet::new();
        for shaders in &run {
            let entry = Entry::graphics(shaders, &[97], None, 4, &[], false);
            let parsed = super::super::hot_pipelines::parse_line(&entry.format()).expect("reads back");
            let Entry::Graphics { shaders: named, .. } = &parsed else { panic!("graphics") };
            for ((stage, hash), ran) in named.iter().zip(shaders) {
                let warmed = stage_shader(stage, hash, &containers).expect("has a container");
                assert_eq!(warmed.hash(), ran.hash());
                assert_eq!(warmed.quad_pixels(), ran.quad_pixels());
            }
            let seen = containers_for(&parsed, &containers);
            let key = warm_index::entry_key(&parsed, &seen, "t", |hash, c| {
                Some((masked_module(hash, c, spirv.clone()), Vec::new()))
            });
            assert!(keys.insert(key.expect("keyed").expect("translated")), "{}", entry.format());
        }
    }
}
