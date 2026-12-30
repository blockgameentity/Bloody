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
//! (default 3000), `VICTORY_STORE_PREFETCH_RAM_WAIT_S=<s>` (default 20: low available RAM is waited out
//! before the job gives up, the PSS cap is not), `VICTORY_STORE_PREFETCH_THREADS=<n>`, `VICTORY_STORE_PREFETCH_IDLE=0` normal
//! priority, `VICTORY_STORE_PREFETCH_MIN_MIB=<n>` stop below this much available RAM (default
//! 6144), `VICTORY_STORE_PREFETCH_SCOPE=hot` also the hot book (default: the waited book only, b18: 1972
//! imported, 724 bound, driver host memory ~+1.2 GiB), `VICTORY_STORE_PREFETCH_MAX_PSS_MIB=<n>` stop
//! importing once our PSS passes it (default 9216, 0 = no cap), `VICTORY_STORE_FASTPATH=0` no front-of-queue / no tier hop for ready parts.
//! VICTORY_STORE_PRELINK=0 disables early fast links and single-stage depth imports.
//! Both use the existing binary-store prefetch budget.
//! `VICTORY_STORE_PREFETCH_MISS_STOP=<n>` ends the job after n consecutive store misses (default 256, 0 = never),
//! `VICTORY_STORE_PREFETCH_ABSENT=0` scans the archive for every wanted hash (see `store_prefetch_absent`).
//! `VICTORY_STORE_PREFETCH_BOOK_SHADERS=0` skips the `pipeline-book/known-shaders.bin` fallback (see `store_prefetch_book`).
//! Since 2026-12-27 the plan is the book of what the last loads bound (`recent_book`), when there is one; the waited book is the old plan.
//! Counters: `store_prefetch.{planned,done,imported,prelinked,reused,missed,no_container,book_found,front,stopped,ms}`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use budget::*;
use plan::*;

use super::hot_pipelines::{Entry, discard_source, parse_text, split_quad};

/// Whether binds with ready parts jump the queue (`VICTORY_STORE_FASTPATH=0` = off).
#[inline]
pub(super) fn fastpath() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    atomic_env_flag(&ON, "VICTORY_STORE_FASTPATH", true)
}

/// Whether the prefetch runs (`VICTORY_STORE_PREFETCH=0` = off).
#[inline]
fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    atomic_env_flag(&ON, "VICTORY_STORE_PREFETCH", true)
}

/// Whether prefetch keeps running once the title draws world-sized frames
/// (`VICTORY_STORE_PREFETCH_IN_WORLD=1` opts in; default off so background
/// imports never contend with steady-state gameplay threads).
#[inline]
fn in_world_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    atomic_env_flag(&ON, "VICTORY_STORE_PREFETCH_IN_WORLD", false)
}

#[inline]
pub(super) fn prelink_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    atomic_env_flag(&ON, "VICTORY_STORE_PRELINK", true)
        && !victory_vulkan::pipeline_library::optimized()
        && super::async_make::enabled()
}

/// A vertex or mesh program alone: a depth-only draw, or one that writes no colour of its pass (stencil and occlusion volumes).
fn is_single(entry: &Entry) -> bool {
    matches!(entry, Entry::Graphics { shaders, dual: false, .. }
        if matches!(shaders.as_slice(), [(stage, _)] if matches!(stage.as_str(), "vertex" | "mesh")))
}

// A slow cold compile tells us nothing about the cost of importing its binary.
// This exception is limited to the path that requires both cached SPIR-V and a binary.
fn depth_import(token: &str) -> bool {
    super::hot_pipelines::parse_line(token).as_ref().is_some_and(is_single)
}

/// Only 2-stage vertex/mesh+pixel (GPL) and single-stage entries can be prefetched.
fn can_prefetch(entry: &Entry) -> bool {
    let Entry::Graphics { shaders, .. } = entry else { return false };
    if is_single(entry) {
        return true;
    }
    matches!(
        shaders.as_slice(),
        [(a, _), (b, _)]
            if (a == "pixel" && matches!(b.as_str(), "vertex" | "mesh"))
                || (b == "pixel" && matches!(a.as_str(), "vertex" | "mesh"))
    )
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
static BOOK_FOUND: AtomicU64 = AtomicU64::new(0);
static FRONT: AtomicU64 = AtomicU64::new(0);
static STOPPED: AtomicU64 = AtomicU64::new(0);
static MS: AtomicU64 = AtomicU64::new(0);
/// CPU time (ms) of every prefetch thread, added as each ends: the job's whole cost, to read beside the
/// `store-prefetch` row of `perf cpu` (w92 showed that row at 52 % of a core in the steady window, 40 s
/// after this job logged "finished").
static CPU_MS: AtomicU64 = AtomicU64::new(0);
/// 1 once the coordinator thread has returned from `run` (its stack is gone from then on).
static EXITED: AtomicU64 = AtomicU64::new(0);
/// Consecutive store misses (any import resets it) and 1 once they ended the job (`VICTORY_STORE_PREFETCH_MISS_STOP`).
static MISS_STREAK: AtomicU64 = AtomicU64::new(0);
static MISS_STOPPED: AtomicU64 = AtomicU64::new(0);

/// Adds the CPU time of the thread that holds it to `CPU_MS` when that thread ends.
struct CpuClock;

impl Drop for CpuClock {
    fn drop(&mut self) {
        CPU_MS.fetch_add(crate::host_os::thread_cpu_us() / 1000, Relaxed);
    }
}

/// A bind went to the front of the queue because its parts were made.
pub(super) fn note_front() {
    FRONT.fetch_add(1, Relaxed);
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, cell) in [
        ("prelinked", &PRELINKED), ("reused", &REUSED), ("planned", &PLANNED),
        ("done", &DONE), ("imported", &IMPORTED), ("missed", &MISSED),
        ("no_container", &NO_CONTAINER), ("book_found", &BOOK_FOUND), ("front", &FRONT),
        ("stopped", &STOPPED), ("ms", &MS), ("cpu_ms", &CPU_MS),
        ("coordinator_exited", &EXITED), ("miss_stopped", &MISS_STOPPED),
    ] {
        out.push((format!("store_prefetch.{name}"), cell.load(Relaxed)));
    }
    boot_fast_v2::append_counters(out);
}

/// The 16-hex hash of a container, as `Shader::hash`.
#[cfg_attr(not(test), allow(dead_code))]
fn hash16(bytes: &[u8]) -> String {
    victory_core::hash::hash(bytes).to_hex()[..16].to_owned()
}

/// The first 8 bytes of a container's XXH3-128 hash as a big-endian `u64`,
/// matching [`hash16`] without allocating a `String`.
#[inline]
fn hash16_u64(bytes: &[u8]) -> u64 {
    let h = victory_core::hash::hash(bytes);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

#[inline]
fn parse_hash16(hex: &str) -> Option<u64> {
    (hex.len() == 16).then(|| u64::from_str_radix(hex, 16).ok()).flatten()
}

/// A matched shader container: borrowed zero-copy from `native_unpacked` when possible,
/// or owned when decompressed from `shaders.rpf`.
enum ContainerBytes {
    Borrowed(&'static [u8]),
    Owned(Vec<u8>),
}

/// Containers of `wanted` hashes: first from what earlier runs kept (a hash of a few thousand
/// small buffers, no inflating or copying), then the rest from the archive on `threads` threads.
fn containers(
    wanted_hex: &FxHashSet<String>,
    archive: &std::path::Path,
    threads: usize,
) -> (FxHashMap<u64, ContainerBytes>, bool) {
    let mut wanted: FxHashSet<u64> = FxHashSet::with_capacity_and_hasher(wanted_hex.len(), Default::default());
    for h in wanted_hex {
        if let Some(k) = parse_hash16(h) {
            wanted.insert(k);
        }
    }
    let mut found: FxHashMap<u64, ContainerBytes> =
        FxHashMap::with_capacity_and_hasher(wanted.len(), Default::default());
    let deadline = Instant::now() + Duration::from_secs(30);
    while !super::native_unpacked::opened() && Instant::now() < deadline {
        if !in_world_enabled() && super::bg_world::world_now() {
            return (found, false);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    super::native_unpacked::for_each(|bytes| {
        let key = hash16_u64(bytes);
        if wanted.contains(&key) {
            found.entry(key).or_insert(ContainerBytes::Borrowed(bytes));
        }
    });
    if found.len() >= wanted.len() || (!in_world_enabled() && super::bg_world::world_now()) {
        return (found, false);
    }
    let Ok(file) = std::fs::File::open(archive) else { return (found, false) };
    // SAFETY: `archive` is the title's static `shaders.rpf` asset file.
    let Ok(map) = (unsafe { memmap2::Mmap::map(&file) }) else { return (found, false) };
    let sources = victory_shaders::sources::sources(&map);
    let missing: FxHashSet<u64> = wanted.into_iter().filter(|k| !found.contains_key(k)).collect();
    let remaining = AtomicUsize::new(missing.len());
    let next = AtomicUsize::new(0);
    let aborted = std::sync::atomic::AtomicBool::new(false);
    let more = Mutex::new(Vec::new());
    let allow_world = in_world_enabled();
    std::thread::scope(|s| {
        for n in 0..threads.max(1) {
            let scan = std::thread::Builder::new().name(format!("store-scan-{n}"));
            let missing = &missing;
            let remaining = &remaining;
            let next = &next;
            let aborted = &aborted;
            let more = &more;
            let sources = &sources;
            let _ = scan.spawn_scoped(s, move || {
                let _clock = CpuClock;
                crate::host_os::idle_priority();
                let mut seen_calls = 0usize;
                while remaining.load(Relaxed) != 0 {
                    if !allow_world && seen_calls % 64 == 0 && super::bg_world::world_now() {
                        aborted.store(true, Relaxed);
                        break;
                    }
                    seen_calls += 1;
                    let Some(source) = sources.get(next.fetch_add(1, Relaxed)) else { break };
                    let Some(bytes) = source.bytes() else { continue };
                    let key = hash16_u64(&bytes);
                    if missing.contains(&key) {
                        more.lock().push((key, bytes.into_owned()));
                        #[allow(deprecated)]
                        let _ = remaining.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(1)));
                    }
                }
                crate::target::alias_census::mem_slim_v3::mem_seriesx_v4::purge_worker_exit();
            });
        }
    });
    drop(sources);
    crate::host_os::release_mapped_pages(&map);
    drop(map);
    for (key, bytes) in more.into_inner() {
        found.entry(key).or_insert(ContainerBytes::Owned(bytes));
    }
    (found, !aborted.load(Relaxed))
}

/// Default entry cap for store prefetch (`VICTORY_STORE_PREFETCH_MAX` overrides; `3000` restores old).
/// `prioritize_core` puts the `< 850` core hot graphics entries first, so `1024` covers them plus
/// top waited entries without importing the long cold tail of permanently retained GPL parts.
const DEFAULT_MAX_ENTRIES: u64 = 1024;

#[inline]
fn max_entries_from(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        None | Some("") => DEFAULT_MAX_ENTRIES as usize,
        Some(v) => v.parse::<usize>().unwrap_or(DEFAULT_MAX_ENTRIES as usize),
    }
}

use super::thread_name::ScopedThreadName;

/// Starts the prefetch thread once, for the title's shader `archive`.
pub(super) fn start(archive: PathBuf) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !enabled() || !super::linked::enabled() {
        return;
    }
    STARTED.call_once(|| {
        crate::counters::register_provider(fields);
        let _ = std::thread::Builder::new().name("store-prefetch".into()).spawn(move || {
            let _clock = CpuClock;
            crate::host_os::idle_priority();
            crate::host_os::lowest_priority();
            run(&archive);
            // The coordinator is done: a thread still named `store-prefetch` after this is not it.
            EXITED.store(1, Relaxed);
            tracing::info!("store prefetch coordinator exited");
        });
    });
}

fn run(archive: &std::path::Path) {
    let allow_world = in_world_enabled();
    // The device, and the translation key it implies (wave width, float controls).
    let deadline = Instant::now() + Duration::from_secs(180);
    let queue = loop {
        if !allow_world && super::bg_world::world_now() {
            return;
        }
        if let Some(q) = crate::record::shared_if_open()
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
    let binary_active = {
        // Any Vulkan driver worker cloned inside `pipeline_binary::active` ->
        // `get_physical_device_properties2` / `Shared::open` will show as `vk-drv-pf`
        // in perf/mmap_census instead of masquerading as `store-prefetch`.
        let _name = ScopedThreadName::enter(c"vk-drv-pf");
        victory_vulkan::pipeline_binary::active(device)
    };
    if !binary_active {
        tracing::info!("store prefetch: the binary store is not active (VICTORY_PIPELINE_STORE=binary), nothing to import");
        return;
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    boot_fast_v2::maybe_warm_index(device, cores);
    let Some(dir) = victory_core::Config::load().ok().map(|c| c.cache_dir) else { return };
    let min_mib = env_num("VICTORY_STORE_PREFETCH_MIN_MIB", 6144);
    let max_pss = env_num("VICTORY_STORE_PREFETCH_MAX_PSS_MIB", 9216);
    let ram_wait = Duration::from_secs(env_num("VICTORY_STORE_PREFETCH_RAM_WAIT_S", 20));
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap_or_default();
    super::slow_list::load();
    let max_raw = std::env::var("VICTORY_STORE_PREFETCH_MAX").ok();
    let max = max_entries_from(max_raw.as_deref());
    // What the last loads bound, all of it (`recent_book`); without that book, what the last one waited for.
    let recent = super::recent_book::load();
    let keep = !recent.is_empty();
    // Scope (b18): the book of every pipeline an earlier run bound imported 1972 libraries of which
    // 724 were bound, and the driver keeps each imported library in host memory (~+1.2 GiB PSS).
    let with_hot = std::env::var("VICTORY_STORE_PREFETCH_SCOPE").is_ok_and(|v| v.trim() == "hot");
    let hot_text = read("hot-pipelines.txt");
    let prelink = prelink_enabled();
    let mut entries = if keep {
        let max = if max_raw.is_some_and(|v| !v.trim().is_empty()) { max } else { super::recent_book::MAX_ENTRIES };
        plan_recent(&recent.graphics, max)
    } else {
        plan_scope(&read(super::waited_book::FILE), &hot_text, max, with_hot, |token| {
            super::slow_list::contains(token) && !(prelink && depth_import(token))
        })
    };
    if !prelink {
        entries.retain(|e| !is_single(e));
    }
    if !keep {
        prioritize_core(&mut entries, &hot_text);
    }
    // The name table loads on a thread of its own.
    let named = Instant::now() + Duration::from_secs(10);
    while !victory_shaders::names::loaded() && Instant::now() < named {
        std::thread::sleep(Duration::from_millis(20));
    }
    let bakes = bakes_first(&mut entries, &hot_text, |h| super::bind_wait::drawn_once(std::iter::once(h)));
    if boot_fast_v2::enabled() && keep && (with_hot || boot_fast_v2::prefetch_hot_enabled()) {
        let hot_cap = boot_fast_v2::prefetch_max(super::recent_book::MAX_ENTRIES.max(entries.len()));
        let added = boot_fast_v2::append_hot_deduped(&mut entries, &hot_text, hot_cap, can_prefetch);
        boot_fast_v2::note_hot_added(added);
    }
    tracing::info!(bakes, entries = entries.len(), "store prefetch: the pipelines of bakes come first");
    drop(hot_text);
    PLANNED.store(entries.len() as u64, Relaxed);
    if entries.is_empty() {
        return;
    }
    // Check world state and PSS/RAM budget before hashing unpacked containers,
    // mapping shaders.rpf, or spawning scan/import workers.
    if !allow_world && super::bg_world::world_now() {
        STOPPED.store(1, Relaxed);
        tracing::info!(at_entry = 0, "store prefetch: world frames started before scan, skipping");
        return;
    }
    let began = Instant::now();
    if let Some(stop) = check_budget_now(min_mib, max_pss, ram_wait, allow_world) {
        STOPPED.store(1, Relaxed);
        MS.store(began.elapsed().as_millis() as u64, Relaxed);
        tracing::info!(?stop, at_entry = 0, "store prefetch: stopped before scan, the book is imported on demand");
        return;
    }
    let threads = env_num("VICTORY_STORE_PREFETCH_THREADS", (cores / 4).clamp(2, 8) as u64) as usize;
    let wanted: FxHashSet<String> = entries.iter().flat_map(|e| e.hashes().into_iter().map(str::to_owned)).collect();
    let wanted_len = wanted.len();
    let stamp = absent::enabled().then(|| absent::stamp(archive)).flatten();
    let absent_known = stamp
        .as_deref()
        .map(|s| absent::parse(&read(absent::FILE), s))
        .unwrap_or_default();
    let to_scan = absent::left_to_scan(&wanted, &absent_known);
    let (mut containers, scanned) = containers(&to_scan, archive, threads);
    if let (true, Some(stamp)) = (scanned, stamp.as_deref()) {
        let found: FxHashSet<String> = containers.keys().map(|k| format!("{k:016x}")).collect();
        let now_absent = absent::after_scan(&to_scan, &found);
        let mut all = absent_known.clone();
        all.extend(now_absent);
        if all != absent_known {
            let _ = std::fs::write(dir.join(absent::FILE), absent::render(stamp, &all));
        }
    }
    let book_found = if book::enabled() && (allow_world || !super::bg_world::world_now()) {
        book::fill(&dir.join("pipeline-book"), &wanted, &mut containers)
    } else {
        0
    };
    BOOK_FOUND.store(book_found as u64, Relaxed);
    drop(wanted);
    drop(absent_known);
    drop(to_scan);
    tracing::info!(
        entries = entries.len(), hashes = wanted_len, found = containers.len(), book_found, threads,
        ms = began.elapsed().as_millis() as u64,
        "store prefetch: containers found, importing the book's graphics parts from the binary store"
    );
    // Re-check before spawning import workers so none race past idx=0 when already over budget.
    if !allow_world && super::bg_world::world_now() {
        STOPPED.store(1, Relaxed);
        drop(containers);
        MS.store(began.elapsed().as_millis() as u64, Relaxed);
        tracing::info!(at_entry = 0, "store prefetch: world frames started before import, stopping");
        return;
    }
    if let Some(stop) = check_budget_now(min_mib, max_pss, ram_wait, allow_world) {
        STOPPED.store(1, Relaxed);
        drop(containers);
        MS.store(began.elapsed().as_millis() as u64, Relaxed);
        tracing::info!(?stop, at_entry = 0, "store prefetch: stopped before import, the book is imported on demand");
        return;
    }
    let idle = std::env::var("VICTORY_STORE_PREFETCH_IDLE").map_or(true, |v| v.trim() != "0");
    let miss_stop = env_num("VICTORY_STORE_PREFETCH_MISS_STOP", 256);
    let stage_idx = keep.then(super::warm_book::stage_cached_index).flatten();
    let sched = boot_fast_v2::enabled().then(|| {
        let s = boot_fast_v2::build_schedule(&entries, bakes);
        boot_fast_v2::note_schedule(&s);
        s
    });
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for n in 0..threads {
            let (entries, containers, next, sched, stage_idx) =
                (&entries, &containers, &next, &sched, &stage_idx);
            let _ = std::thread::Builder::new().name(format!("store-pf-{n}")).spawn_scoped(s, move || {
                let _clock = CpuClock;
                if idle { crate::host_os::idle_priority(); }
                let run_idx = |entry_idx: usize, pos: usize| -> bool {
                    if !allow_world && super::bg_world::world_now() {
                        if STOPPED.swap(1, Relaxed) == 0 {
                            tracing::info!(at_entry = pos, "store prefetch: world frames started, stopping so gameplay threads stay uncontended");
                        }
                        return false;
                    }
                    if pos > 0 && pos % 8 == 0 && let Some(stop) = check_budget(min_mib, max_pss, ram_wait, allow_world) {
                        if STOPPED.swap(1, Relaxed) == 0 {
                            tracing::info!(?stop, at_entry = pos, "store prefetch: stopped, the rest of the book is imported on demand");
                        }
                        return false;
                    }
                    if STOPPED.load(Relaxed) != 0 || MISS_STOPPED.load(Relaxed) != 0 { return false; }
                    if let Some(hit) = prefetch_one(&entries[entry_idx], containers, keep, stage_idx.as_ref()) {
                        if miss_streak_over(&MISS_STREAK, hit, miss_stop) { MISS_STOPPED.store(1, Relaxed); }
                        if hit { boot_fast_v2::trim_after_cache_hit(); }
                    }
                    DONE.fetch_add(1, Relaxed);
                    true
                };
                while STOPPED.load(Relaxed) == 0 && MISS_STOPPED.load(Relaxed) == 0 {
                    let slot = next.fetch_add(1, Relaxed);
                    if let Some(sched) = sched.as_ref() {
                        let Some(batch) = sched.batches.get(slot) else { break };
                        if batch.clone().any(|pos| !run_idx(sched.order[pos], pos)) { break; }
                    } else if slot < entries.len() {
                        if !run_idx(slot, slot) { break; }
                    } else {
                        break;
                    }
                }
                victory_pipeline::binary_zstd::clear_thread_cache();
                crate::target::alias_census::mem_slim_v3::mem_seriesx_v4::purge_worker_exit();
            });
        }
    });
    let planned = entries.len();
    drop(stage_idx);
    drop(sched);
    drop(entries);
    drop(containers);
    MS.store(began.elapsed().as_millis() as u64, Relaxed);
    boot_fast_v2::trim_after_prefetch_done(IMPORTED.load(Relaxed), scanned);
    crate::target::alias_census::mem_slim_v3::mem_seriesx_v4::purge_after_boot_phase("store_prefetch");
    tracing::info!(
        planned, done = DONE.load(Relaxed), imported = IMPORTED.load(Relaxed),
        prelinked = PRELINKED.load(Relaxed), reused = REUSED.load(Relaxed),
        missed = MISSED.load(Relaxed), no_container = NO_CONTAINER.load(Relaxed),
        stopped_low_memory = STOPPED.load(Relaxed) != 0, ms = MS.load(Relaxed),
        "store prefetch: finished"
    );
}

/// `Some(imported)` when the store was asked, `None` when it was not (no container, not graphics).
/// `keep`: the pipeline is not evicted while it waits for its first bind.
fn prefetch_one(
    entry: &Entry,
    containers: &FxHashMap<u64, ContainerBytes>,
    keep: bool,
    stage_idx: Option<&super::warm_book::v3::StageCachedIndex>,
) -> Option<bool> {
    let Entry::Graphics { color, depth, topology, elements, shaders, dual } = entry else { return None };
    // Nothing is translated here: check stage-aware SPIR-V cache before building `Arc<Shader>` wrappers.
    if keep && !entry_shaders_cached(entry, stage_idx) {
        MISSED.fetch_add(1, Relaxed);
        return Some(false);
    }
    let mut all = Vec::with_capacity(shaders.len());
    for (stage, hash) in shaders {
        let stage = super::record::STAGES.iter().copied().find(|s| *s == stage.as_str());
        let (source, quad) = split_quad(hash);
        if let (Some(_), Some(bits)) = (stage, quad)
            && source == discard_source()
        {
            all.push(super::quad_mask::discard_only_twin(bits));
            continue;
        }
        let key = parse_hash16(source);
        let plain = match (stage, key.and_then(|k| containers.get(&k))) {
            (Some(stage), Some(ContainerBytes::Borrowed(bytes))) => super::archived_shader(stage, bytes),
            (Some(stage), Some(ContainerBytes::Owned(bytes))) => super::shader(stage, bytes),
            _ => {
                NO_CONTAINER.fetch_add(1, Relaxed);
                return None;
            }
        };
        all.push(match quad {
            Some(bits) => super::quad_mask::twin_of(&plain, bits),
            None => plain,
        });
    }
    let hit = {
        let _name = ScopedThreadName::enter(c"vk-drv-pf");
        super::vulkan::prefetch(&all, color, *depth, *topology, elements, *dual, keep)
    };
    if hit {
        IMPORTED.fetch_add(1, Relaxed);
    } else {
        MISSED.fetch_add(1, Relaxed);
    }
    Some(hit)
}

/// Whether `limit` consecutive misses (`limit == 0`: never) have now ended the job: a hit resets
/// `streak`, a miss adds one. w95, w97, w98: 793-1,178 of 1,184 entries missed (the binary store held
/// none of that run's keys) and every miss still built shaders and asked the driver, 4-10 s of CPU
/// during the title's boot.
fn miss_streak_over(streak: &AtomicU64, hit: bool, limit: u64) -> bool {
    if hit {
        streak.store(0, Relaxed);
        return false;
    }
    streak.fetch_add(1, Relaxed) + 1 >= limit && limit != 0
}

#[path = "boot_fast_v2.rs"]
pub(crate) mod boot_fast_v2;
#[path = "store_prefetch_absent.rs"]
mod absent;
#[path = "store_prefetch_book.rs"]
mod book;
#[path = "store_prefetch_budget.rs"]
mod budget;
#[path = "store_prefetch_plan.rs"]
mod plan;

#[cfg(test)]
#[path = "store_prefetch_tests.rs"]
mod tests;
