//! Boot prefetch of the binary store's graphics library parts, and the fast path for binds
//! whose parts it made (`VICTORY_PIPELINE_STORE=binary`).
//!
//! `b17`: the store served 1960 of 1961 pipelines, yet 853 graphics pipelines were waited on by
//! binds (4659 dropped binds, bind->made p50 0.29 s, p99 1.49 s), mostly *queue* time (e.g.
//! `PS_LinearDepthOpaque` queue 0.47 s, work 0.02 s): a burst of binds at the first world frame
//! met 3-4 workers per lane, each import ~17 ms (a 2 MB binary read and handed to the driver).
//!
//! Nothing needs to wait for the first bind. The books the soak writes name the pipelines
//! earlier runs bound (`<cache>/hot-pipelines.txt`) and waited on (`<cache>/waited-pipelines.txt`,
//! most dropped binds first). Once the device is up, a pool of threads (`VICTORY_STORE_PREFETCH_THREADS`,
//! default a quarter of the cores, 2..=8, at idle priority) walks those graphics entries, waited
//! first, and makes each one's parts (pre-rasterization, fragment, vertex input, fragment
//! output) *from the store only* ([`victory_vulkan::pipeline_binary::store_only`]: a miss is
//! never compiled here) into the run's part maps (`linked`). A bind that comes later finds its
//! parts made and only links (sub-millisecond, no store read).
//!
//! The fast path: a bind whose parts already exist is a link, so it goes to the front of the
//! fast lane and stays on it whatever the shaders weigh (`vulkan::bind_for`, `build_async`)
//! instead of queueing behind compiles of a bigger tier.
//!
//! Switches: `VICTORY_STORE_PREFETCH=0` no prefetch, `VICTORY_STORE_PREFETCH_MAX=<n>` entries
//! (default 3000), `VICTORY_STORE_PREFETCH_THREADS=<n>`, `VICTORY_STORE_PREFETCH_IDLE=0` normal
//! priority, `VICTORY_STORE_PREFETCH_MIN_MIB=<n>` stop below this much available RAM (default
//! 6144), `VICTORY_STORE_PREFETCH_SCOPE=hot` also the hot book (default: the waited book only, b18: 1972
//! imported, 724 bound, driver host memory ~+1.2 GiB), `VICTORY_STORE_PREFETCH_MAX_PSS_MIB=<n>` stop
//! importing once our PSS passes it (default 9216, 0 = no cap), `VICTORY_STORE_FASTPATH=0` no front-of-queue / no tier hop for ready parts.
//! VICTORY_STORE_PRELINK=0 disables early fast links and single-stage depth imports.
//! Both use the existing binary-store prefetch budget.
//! Counters: `store_prefetch.{planned,done,imported,prelinked,reused,missed,no_container,front,stopped,ms}`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::hot_pipelines::{Entry, parse_text};

/// Whether binds with ready parts jump the queue (`VICTORY_STORE_FASTPATH=0` = off).
pub(super) fn fastpath() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STORE_FASTPATH").map_or(true, |v| v.trim() != "0"))
}

/// Whether the prefetch runs (`VICTORY_STORE_PREFETCH=0` = off).
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STORE_PREFETCH").map_or(true, |v| v.trim() != "0"))
}

pub(super) fn prelink_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STORE_PRELINK").map_or(true, |v| v.trim() != "0"))
        && !victory_vulkan::pipeline_library::optimized()
        && super::async_make::enabled()
}

// A slow cold compile tells us nothing about the cost of importing its binary.
// This exception is limited to the path that requires both cached SPIR-V and a binary.
fn depth_import(token: &str) -> bool {
    matches!(super::hot_pipelines::parse_line(token),
        Some(Entry::Graphics { color, shaders, dual: false, .. })
        if color.is_empty() && matches!(shaders.as_slice(), [(stage, _)] if matches!(stage.as_str(), "vertex" | "mesh")))
}

fn env_num(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

pub(super) static PRELINKED: AtomicU64 = AtomicU64::new(0);
pub(super) static REUSED: AtomicU64 = AtomicU64::new(0);
static PLANNED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static IMPORTED: AtomicU64 = AtomicU64::new(0);
static MISSED: AtomicU64 = AtomicU64::new(0);
static NO_CONTAINER: AtomicU64 = AtomicU64::new(0);
static FRONT: AtomicU64 = AtomicU64::new(0);
static STOPPED: AtomicU64 = AtomicU64::new(0);
static MS: AtomicU64 = AtomicU64::new(0);

/// A bind went to the front of the queue because its parts were made.
pub(super) fn note_front() {
    FRONT.fetch_add(1, Relaxed);
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, cell) in [
        ("prelinked", &PRELINKED),
        ("reused", &REUSED),
        ("planned", &PLANNED),
        ("done", &DONE),
        ("imported", &IMPORTED),
        ("missed", &MISSED),
        ("no_container", &NO_CONTAINER),
        ("front", &FRONT),
        ("stopped", &STOPPED),
        ("ms", &MS),
    ] {
        out.push((format!("store_prefetch.{name}"), cell.load(Relaxed)));
    }
}

/// The graphics entries to prefetch: the waited book's first (its order is most dropped
/// binds first), then the hot book's, each once, at most `max`; entries the slow list names
/// (a build that took seconds is not a store hit) are left out.
pub(super) fn plan(waited: &str, hot: &str, max: usize, slow: impl Fn(&str) -> bool) -> Vec<Entry> {
    plan_scope(waited, hot, max, true, slow)
}

/// [`plan`], with the hot book left out unless `with_hot` (the default scope is the waited book only).
pub(super) fn plan_scope(waited: &str, hot: &str, max: usize, with_hot: bool, slow: impl Fn(&str) -> bool) -> Vec<Entry> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let hot = if with_hot { parse_text(hot) } else { Vec::new() };
    for entry in parse_text(waited).into_iter().chain(hot) {
        if out.len() >= max {
            break;
        }
        if !matches!(entry, Entry::Graphics { .. }) {
            continue;
        }
        let token = entry.format();
        if slow(&token) || !seen.insert(token) {
            continue;
        }
        out.push(entry);
    }
    out
}

/// The 16-hex hash of a container, as `Shader::hash`.
fn hash16(bytes: &[u8]) -> String {
    victory_core::hash::hash(bytes).to_hex()[..16].to_owned()
}

/// Containers of `wanted` hashes: first from what earlier runs kept (a hash of a few thousand
/// small buffers, no inflating), then the rest from the archive on `threads` threads.
fn containers(wanted: &HashSet<String>, archive: &std::path::Path, threads: usize) -> HashMap<String, Vec<u8>> {
    let mut found: HashMap<String, Vec<u8>> = HashMap::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !super::native_unpacked::opened() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
    }
    super::native_unpacked::for_each(|bytes| {
        let hash = hash16(bytes);
        if wanted.contains(&hash) {
            found.entry(hash).or_insert_with(|| bytes.to_vec());
        }
    });
    if found.len() >= wanted.len() {
        return found;
    }
    let Ok(file) = std::fs::File::open(archive) else { return found };
    // SAFETY: `archive` is the title's static `shaders.rpf` asset file.
    let Ok(map) = (unsafe { memmap2::Mmap::map(&file) }) else { return found };
    let sources = victory_shaders::sources::sources(&map);
    let next = AtomicUsize::new(0);
    let more = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                crate::host_os::idle_priority();
                while let Some(source) = sources.get(next.fetch_add(1, Relaxed)) {
                    let Some(bytes) = source.bytes() else { continue };
                    let hash = hash16(&bytes);
                    if wanted.contains(&hash) {
                        more.lock().push((hash, bytes.into_owned()));
                    }
                }
            });
        }
    });
    for (hash, bytes) in more.into_inner() {
        found.entry(hash).or_insert(bytes);
    }
    found
}

/// Starts the prefetch thread once, for the title's shader `archive`.
pub(super) fn start(archive: PathBuf) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !enabled() || !super::linked::enabled() {
        return;
    }
    STARTED.call_once(|| {
        crate::counters::register_provider(fields);
        let _ = std::thread::Builder::new().name("store-prefetch".into()).spawn(move || run(&archive));
    });
}

fn run(archive: &std::path::Path) {
    // The device, and the translation key it implies (wave width, float controls).
    let deadline = Instant::now() + Duration::from_secs(180);
    let queue = loop {
        if let Some(q) = crate::record::shared()
            && victory_shader::emit::host_max_wave() != 0
            && victory_shader::float_mode::float_controls_stated()
        {
            break q;
        }
        if Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let device = queue.device();
    if !victory_vulkan::pipeline_binary::active(device) {
        tracing::info!("store prefetch: the binary store is not active (VICTORY_PIPELINE_STORE=binary), nothing to import");
        return;
    }
    let Some(dir) = victory_core::Config::load().ok().map(|c| c.cache_dir) else { return };
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap_or_default();
    super::slow_list::load();
    let max = env_num("VICTORY_STORE_PREFETCH_MAX", 3000) as usize;
    // Scope (b18): the book of every pipeline an earlier run bound imported 1972 libraries of which
    // 724 were bound, and the driver keeps each imported library in host memory (~+1.2 GiB PSS).
    let with_hot = std::env::var("VICTORY_STORE_PREFETCH_SCOPE").is_ok_and(|v| v.trim() == "hot");
    let entries = plan_scope(&read(super::waited_book::FILE), &read("hot-pipelines.txt"), max, with_hot, |token| {
        super::slow_list::contains(token) && !(prelink_enabled() && depth_import(token))
    });
    PLANNED.store(entries.len() as u64, Relaxed);
    if entries.is_empty() {
        return;
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let threads = env_num("VICTORY_STORE_PREFETCH_THREADS", (cores / 4).clamp(2, 8) as u64) as usize;
    let began = Instant::now();
    let wanted: HashSet<String> = entries.iter().flat_map(|e| e.hashes().into_iter().map(str::to_owned)).collect();
    let containers = containers(&wanted, archive, threads);
    tracing::info!(
        entries = entries.len(), hashes = wanted.len(), found = containers.len(), threads,
        ms = began.elapsed().as_millis() as u64,
        "store prefetch: containers found, importing the book's graphics parts from the binary store"
    );
    let min_mib = env_num("VICTORY_STORE_PREFETCH_MIN_MIB", 6144);
    let max_pss = env_num("VICTORY_STORE_PREFETCH_MAX_PSS_MIB", 9216);
    let idle = std::env::var("VICTORY_STORE_PREFETCH_IDLE").map_or(true, |v| v.trim() != "0");
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for n in 0..threads {
            let (entries, containers, next) = (&entries, &containers, &next);
            let _ = std::thread::Builder::new().name(format!("store-prefetch-{n}")).spawn_scoped(s, move || {
                if idle {
                    crate::host_os::idle_priority();
                }
                while let Some(entry) = entries.get(next.fetch_add(1, Relaxed)) {
                    let i = DONE.load(Relaxed);
                    if i % 32 == 0 && (crate::host_os::memory_mib().is_some_and(|(avail, _)| avail < min_mib) || over_pss(crate::host_os::own_pss_mib(), max_pss)) {
                        STOPPED.store(1, Relaxed);
                        break;
                    }
                    prefetch_one(entry, containers);
                    DONE.fetch_add(1, Relaxed);
                }
            });
        }
    });
    MS.store(began.elapsed().as_millis() as u64, Relaxed);
    // The imports read ~2 MB binaries through glibc; hand the freed pages back before the world loads.
    victory_core::arena::trim();
    tracing::info!(
        planned = entries.len(), done = DONE.load(Relaxed), imported = IMPORTED.load(Relaxed),
        prelinked = PRELINKED.load(Relaxed), reused = REUSED.load(Relaxed),
        missed = MISSED.load(Relaxed), no_container = NO_CONTAINER.load(Relaxed),
        stopped_low_memory = STOPPED.load(Relaxed) != 0, ms = MS.load(Relaxed),
        "store prefetch: finished"
    );
}

/// Whether our own PSS passed `cap` MiB (`0` = no cap): the prefetch stops importing, the driver keeps
/// every imported library in host memory.
fn over_pss(pss: Option<u64>, cap: u64) -> bool {
    cap != 0 && pss.is_some_and(|p| p >= cap)
}

fn prefetch_one(entry: &Entry, containers: &HashMap<String, Vec<u8>>) {
    let Entry::Graphics { color, depth, topology, elements, shaders, dual } = entry else { return };
    let mut all = Vec::with_capacity(shaders.len());
    for (stage, hash) in shaders {
        let stage = super::record::STAGES.iter().copied().find(|s| *s == stage.as_str());
        match (stage, containers.get(hash)) {
            (Some(stage), Some(bytes)) => all.push(super::shader(stage, bytes)),
            _ => {
                NO_CONTAINER.fetch_add(1, Relaxed);
                return;
            }
        }
    }
    if super::vulkan::prefetch(&all, color, *depth, *topology, elements, *dual) {
        IMPORTED.fetch_add(1, Relaxed);
    } else {
        MISSED.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
#[path = "store_prefetch_tests.rs"]
mod tests;
