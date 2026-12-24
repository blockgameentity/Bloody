//! Library parts that every pipeline made from them is already linked from.
//!
//! A pre-rasterization or fragment part is a `VkPipeline` the driver keeps host memory for (w116,
//! binary store: 474 + 727 parts of the 2,143 imported binaries, ~1.4 MB each on disk and ~1.1
//! bytes of driver host memory per byte, `pipelines.live.*`). The part maps keep every part for
//! the run, but a part is only read while a pipeline is *linked* from it (`library::link` takes
//! the handles; a fast link compiles nothing, and relinks are off with the binary store): once
//! the pipelines that use it are linked it is dead weight unless a later key shares it. In w116
//! 727 fragment parts served 870 links.
//!
//! With the default (keep all) every part made stays for the run: `pipeline::cold_evict` retires
//! cold links, compute and whole pipelines, never parts, and with relinks off the part maps are the
//! only holders (w244 at 90 s: 476 pre-raster + 830 fragment live, none destroyed, 206 links
//! destroyed). Destroying only parts with no live link is not known to be safe either: the
//! recorded NVIDIA faults were in pipeline *creation* after parts were destroyed, which a use of
//! the part by a live link does not by itself explain. Gate G20 phase 3 is the place to test that
//! before any eviction.
//!
//! `VICTORY_GPL_PART_KEEP=<n>` (default off): after each link made on the bind path, the least
//! recently linked parts beyond `n` pre-raster and `n` fragment parts leave the maps. An evicted
//! part is destroyed when the last `Arc<Part>` goes (a link in progress holds one); a later key
//! that needs it makes it again (an import from the binary store, ~20 ms). A part made by the boot
//! prefetch is not counted until a link used it, so the prefetch never evicts itself.

use std::collections::VecDeque;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

/// Default per-kind GPL part retention when `VICTORY_PIPELINE_STORE=binary` is active
/// and `VICTORY_GPL_PART_KEEP` is unset.
///
/// Kept `0` (off) by default: live `w241` reproduced the `w122 side 4` NVIDIA driver
/// SIGSEGV (`libnvidia-glcore+0xe8592f/35`, fault during part eviction under live
/// fast-linked pipelines) even when part destruction is deferred via `crate::remap::retire`.
/// Explicit `VICTORY_GPL_PART_KEEP=<n>` remains available for opt-in testing.
const DEFAULT_KEEP_BINARY: usize = 0;

/// `VICTORY_GPL_PART_KEEP`: parts of each shader kind kept, 0 = all (off, default).
/// Explicit positive values enable LRU part eviction; below 8 is raised to 8 so
/// the four parts of the pipeline being linked are never the ones to go.
#[inline]
pub(super) fn keep() -> usize {
    static N: AtomicUsize = AtomicUsize::new(usize::MAX);
    let v = N.load(Relaxed);
    if v != usize::MAX {
        return v;
    }
    let binary_active = super::super::cold_evict::binary_store_active();
    let raw = std::env::var("VICTORY_GPL_PART_KEEP").ok();
    let v = keep_from_with(raw.as_deref(), binary_active);
    if raw.is_some() || crate::record::shared().is_some() {
        N.store(v, Relaxed);
    }
    v
}

#[cfg(test)]
fn keep_from(value: Option<&str>) -> usize {
    keep_from_with(value, false)
}

fn keep_from_with(value: Option<&str>, binary_store_active: bool) -> usize {
    match value.map(str::trim) {
        None | Some("") => {
            if binary_store_active {
                DEFAULT_KEEP_BINARY
            } else {
                0
            }
        }
        Some(v) => match v.parse::<usize>() {
            Ok(0) | Err(_) => 0,
            Ok(n) => n.max(8),
        },
    }
}

/// Optional PSS pressure threshold in MiB (`VICTORY_GPL_PART_EVICT_PSS_MIB`, default `0` = no extra
/// gate when `VICTORY_GPL_PART_KEEP` is set). When non-zero, eviction only runs once process PSS
/// reaches this threshold (using a cheap `VmRSS` fast-path before reading `/proc/self/smaps_rollup`).
#[inline]
fn evict_pss_mib() -> u64 {
    static N: AtomicU64 = AtomicU64::new(u64::MAX);
    let v = N.load(Relaxed);
    if v != u64::MAX {
        return v;
    }
    init_evict_pss_mib(&N)
}

#[cold]
fn init_evict_pss_mib(cell: &AtomicU64) -> u64 {
    let v = std::env::var("VICTORY_GPL_PART_EVICT_PSS_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    cell.store(v, Relaxed);
    v
}

const PSS_CHECK_COOLDOWN: Duration = Duration::from_millis(500);
const RSS_MARGIN_MIB: u64 = 64;

fn pss_allows_with(
    threshold_mib: u64,
    rss: impl Fn() -> Option<u64>,
    pss: impl Fn() -> Option<u64>,
) -> bool {
    if threshold_mib == 0 {
        return true;
    }
    // `Pss <= VmRSS` (plus small margin for SMP per-task rss_stat drift).
    if rss().is_some_and(|r| r.saturating_add(RSS_MARGIN_MIB) < threshold_mib) {
        return false;
    }
    pss().is_some_and(|p| p >= threshold_mib)
}

fn pss_pressure_allows(threshold_mib: u64) -> bool {
    if threshold_mib == 0 {
        return true;
    }
    static CACHE: Mutex<Option<(Instant, bool)>> = Mutex::new(None);
    let mut guard = CACHE.lock();
    if let Some((at, allowed)) = *guard
        && at.elapsed() < PSS_CHECK_COOLDOWN
    {
        return allowed;
    }
    let allowed = pss_allows_with(
        threshold_mib,
        || crate::host_os::own_resident_mib().map(|(rss, _)| rss),
        crate::host_os::own_pss_mib,
    );
    *guard = Some((Instant::now(), allowed));
    allowed
}

/// Least-recently-used order of keys with lazy deletion: `touch` stamps a key, `over` pops the
/// oldest while more than `keep` are held.
pub(super) struct Lru<K: Hash + Eq + Clone> {
    order: VecDeque<(K, u64)>,
    stamp: FxHashMap<K, u64>,
    seq: u64,
}

impl<K: Hash + Eq + Clone> Default for Lru<K> {
    fn default() -> Self {
        Lru { order: VecDeque::new(), stamp: FxHashMap::default(), seq: 0 }
    }
}

impl<K: Hash + Eq + Clone> Lru<K> {
    pub(super) fn touch(&mut self, key: &K) {
        self.seq += 1;
        self.stamp.insert(key.clone(), self.seq);
        self.order.push_back((key.clone(), self.seq));
        // Stale entries (a key touched again) are skipped when popped; keep the queue bounded.
        if self.order.len() > 4 * self.stamp.len() + 64 {
            let stamp = &self.stamp;
            self.order.retain(|(k, s)| stamp.get(k) == Some(s));
        }
    }

    pub(super) fn len(&self) -> usize {
        self.stamp.len()
    }

    /// The oldest keys beyond `keep`, forgotten here.
    pub(super) fn over(&mut self, keep: usize) -> Vec<K> {
        let mut out = Vec::new();
        while self.stamp.len() > keep {
            let Some((k, s)) = self.order.pop_front() else { break };
            if self.stamp.get(&k) == Some(&s) {
                self.stamp.remove(&k);
                out.push(k);
            }
        }
        out
    }

    /// Forgets `key` (a part that is gone from the map another way).
    pub(super) fn forget(&mut self, key: &K) {
        self.stamp.remove(key);
    }
}

static PRE: Mutex<Option<Lru<String>>> = Mutex::new(None);
static FRAGMENT: Mutex<Option<Lru<String>>> = Mutex::new(None);
static EVICTED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static SKIPPED_IN_USE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PSS_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// glibc bytes in use (`uordblks + hblkhd`) that fell / rose across the evicting `remove` calls, per
/// kind: what destroying a part gave back of the driver's host memory (other threads' small
/// allocations add noise; a part another link still holds frees nothing).
static FREED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static GREW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Records glibc host memory delta measured inside `RetiredPart::drop` when
/// the timeline-safe deferred retire queue finally destroys an evicted part.
pub(super) fn note_part_drop_mem(kind: usize, freed: u64, grew: u64) {
    if let Some(slot) = FREED.get(kind) {
        slot.fetch_add(freed, Relaxed);
    }
    if let Some(slot) = GREW.get(kind) {
        slot.fetch_add(grew, Relaxed);
    }
}

/// `pipelines.parts.evicted_{pre_raster,fragment}`, skip counters, and `pipelines.parts.linked_{...}`
/// (parts the eviction is counting).
pub(crate) fn counts() -> Vec<(String, u64)> {
    let n = |m: &Mutex<Option<Lru<String>>>| m.lock().as_ref().map_or(0, |l| l.len() as u64);
    vec![
        ("pipelines.parts.evicted_pre_raster".to_owned(), EVICTED[0].load(Relaxed)),
        ("pipelines.parts.evicted_fragment".to_owned(), EVICTED[1].load(Relaxed)),
        ("pipelines.parts.evict_skipped_in_use_pre_raster".to_owned(), SKIPPED_IN_USE[0].load(Relaxed)),
        ("pipelines.parts.evict_skipped_in_use_fragment".to_owned(), SKIPPED_IN_USE[1].load(Relaxed)),
        ("pipelines.parts.evict_pss_skipped".to_owned(), PSS_SKIPPED.load(Relaxed)),
        ("pipelines.parts.evict_freed_kib_pre_raster".to_owned(), FREED[0].load(Relaxed) >> 10),
        ("pipelines.parts.evict_freed_kib_fragment".to_owned(), FREED[1].load(Relaxed) >> 10),
        ("pipelines.parts.evict_grew_kib_pre_raster".to_owned(), GREW[0].load(Relaxed) >> 10),
        ("pipelines.parts.evict_grew_kib_fragment".to_owned(), GREW[1].load(Relaxed) >> 10),
        ("pipelines.parts.linked_pre_raster".to_owned(), n(&PRE)),
        ("pipelines.parts.linked_fragment".to_owned(), n(&FRAGMENT)),
    ]
}

/// A pipeline was linked from the pre-rasterization part `pre` and the fragment part `fragment`
/// (their map keys): count them as used, then drop the least recently used ones past
/// [`keep`] from the part maps (gated by `VICTORY_GPL_PART_EVICT_PSS_MIB` when non-zero).
pub(super) fn linked(pre: &str, fragment: &str) {
    let limit = keep();
    if limit == 0 {
        return;
    }
    if !pss_pressure_allows(evict_pss_mib()) {
        // Still record LRU recency so the oldest parts go first once pressure arrives.
        for (lru, key) in [(&PRE, pre), (&FRAGMENT, fragment)] {
            let mut guard = lru.lock();
            guard.get_or_insert_with(Lru::default).touch(&key.to_owned());
        }
        PSS_SKIPPED.fetch_add(1, Relaxed);
        return;
    }
    linked_with(limit, pre, fragment, |kind, key| super::drop_part(kind, key));
}

/// [`linked`] with the limit and the removal given (tests).
pub(super) fn linked_with(keep: usize, pre: &str, fragment: &str, mut remove: impl FnMut(usize, &str) -> bool) {
    if keep == 0 {
        return;
    }
    for (i, (lru, key)) in [(&PRE, pre), (&FRAGMENT, fragment)].into_iter().enumerate() {
        let victims = {
            let mut guard = lru.lock();
            let lru = guard.get_or_insert_with(Lru::default);
            lru.touch(&key.to_owned());
            lru.over(keep)
        };
        let mut deferred = Vec::new();
        for victim in victims {
            // Destruction is deferred through `crate::remap::retire`, so `FREED`/`GREW`
            // are recorded inside `RetiredPart::drop` via `note_part_drop_mem` to avoid
            // double-counting.
            let removed = remove(i, &victim);
            if removed {
                EVICTED[i].fetch_add(1, Relaxed);
                super::super::cold_evict::note_part_evicted();
            } else {
                SKIPPED_IN_USE[i].fetch_add(1, Relaxed);
                deferred.push(victim);
            }
        }
        if !deferred.is_empty() {
            // Re-track skipped in-use victims at the back of the LRU so they are retried
            // on later links instead of silently leaking out of tracking forever.
            let mut guard = lru.lock();
            let lru = guard.get_or_insert_with(Lru::default);
            for victim in deferred {
                if !lru.stamp.contains_key(&victim) {
                    lru.touch(&victim);
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) fn reset_for_test() {
    *PRE.lock() = None;
    *FRAGMENT.lock() = None;
    PSS_SKIPPED.store(0, Relaxed);
    for e in EVICTED.iter().chain(&SKIPPED_IN_USE).chain(&FREED).chain(&GREW) {
        e.store(0, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unset_zero_or_junk_and_never_below_eight() {
        assert_eq!(keep_from(None), 0);
        assert_eq!(keep_from(Some("0")), 0);
        assert_eq!(keep_from(Some("many")), 0);
        assert_eq!(keep_from(Some("2")), 8);
        assert_eq!(keep_from(Some(" 400 ")), 400);
        assert_eq!(DEFAULT_KEEP_BINARY, 0, "GPL part eviction stays off by default (NVIDIA UAF)");
        assert_eq!(keep_from_with(None, true), DEFAULT_KEEP_BINARY);
        assert_eq!(keep_from_with(Some(""), true), DEFAULT_KEEP_BINARY);
        assert_eq!(keep_from_with(Some("0"), true), 0, "explicit 0 rolls back binary-store default");
        assert_eq!(keep_from_with(Some("many"), true), 0);
        assert_eq!(keep_from_with(Some("2"), true), 8);
        assert_eq!(keep_from_with(Some(" 400 "), true), 400);
    }

    #[test]
    fn the_oldest_goes_first_and_a_touched_key_stays() {
        let mut lru = Lru::<&str>::default();
        for k in ["a", "b", "c", "d"] {
            lru.touch(&k);
        }
        lru.touch(&"a");
        assert_eq!(lru.over(3), vec!["b"]);
        assert_eq!(lru.over(3), Vec::<&str>::new());
        assert_eq!(lru.over(1), vec!["c", "d"]);
        assert_eq!(lru.len(), 1);
        lru.touch(&"a");
        assert_eq!(lru.len(), 1, "one key, however often touched");
    }

    #[test]
    fn a_forgotten_key_is_not_evicted_and_the_queue_stays_bounded() {
        let mut lru = Lru::<u32>::default();
        for i in 0..1000 {
            lru.touch(&(i % 5));
        }
        assert!(lru.order.len() <= 4 * 5 + 64 + 1, "stale entries are compacted: {}", lru.order.len());
        lru.forget(&0);
        let gone = lru.over(0);
        assert_eq!(gone.len(), 4);
        assert!(!gone.contains(&0));
    }

    #[test]
    fn linking_beyond_the_limit_removes_the_least_recently_linked_part_of_each_kind() {
        let _s = crate::test_serial::lock();
        reset_for_test();
        let removed = Mutex::new(Vec::<(usize, String)>::new());
        for i in 0..10 {
            // Pipeline i links vertex shader `v{i}` with one of three pixel shaders.
            linked_with(8, &format!("v{i}"), &format!("p{}", i % 3), |k, key| {
                removed.lock().push((k, key.to_owned()));
                true
            });
        }
        let got = removed.lock().clone();
        assert_eq!(got, vec![(0, "v0".to_owned()), (0, "v1".to_owned())], "only pre-raster parts overflow; the 3 pixel shaders are reused");
        let c = counts();
        let get = |n: &str| c.iter().find(|(k, _)| k == n).unwrap().1;
        assert_eq!(get("pipelines.parts.evicted_pre_raster"), 2);
        assert_eq!(get("pipelines.parts.evicted_fragment"), 0);
        assert_eq!(get("pipelines.parts.linked_pre_raster"), 8);
        assert_eq!(get("pipelines.parts.linked_fragment"), 3);
        // Off: nothing is counted or removed.
        linked_with(0, "x", "y", |_, _| panic!("off removes nothing"));
        reset_for_test();
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn an_eviction_that_frees_a_mapped_chunk_is_counted_as_freed_kib() {
        let _s = crate::test_serial::lock();
        reset_for_test();
        let big = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut::<libc::c_void>());
        // 64 MiB is a mapped chunk; the "part" is the allocation and `remove` frees it.
        // SAFETY: malloc/free of one pointer, freed once in the closure.
        big.store(std::hint::black_box(unsafe { libc::malloc(64 << 20) }), Relaxed);
        for i in 0..9 {
            linked_with(8, &format!("v{i}"), "p", |k, _| {
                if k == 0 {
                    let around = crate::counters::driver_mem::Around::begin();
                    let p = big.swap(std::ptr::null_mut(), Relaxed);
                    // SAFETY: `p` is the pointer malloc returned above, swapped out so it is freed once.
                    unsafe { libc::free(p) };
                    let (freed, grew) = around.end();
                    note_part_drop_mem(k, freed, grew);
                }
                true
            });
        }
        let c = counts();
        let get = |n: &str| c.iter().find(|(k, _)| k == n).unwrap().1;
        assert_eq!(get("pipelines.parts.evicted_pre_raster"), 1);
        assert!(get("pipelines.parts.evict_freed_kib_pre_raster") >= 32 << 10, "{c:?}");
        reset_for_test();
    }

    #[test]
    fn skipped_in_use_victim_stays_tracked_until_removable() {
        let _s = crate::test_serial::lock();
        reset_for_test();
        let allow_v0 = std::cell::Cell::new(false);
        for i in 0..9 {
            linked_with(8, &format!("v{i}"), "p", |k, key| {
                k == 0 && (key != "v0" || allow_v0.get())
            });
        }
        let c = counts();
        let get = |n: &str| c.iter().find(|(k, _)| k == n).unwrap().1;
        assert_eq!(get("pipelines.parts.evicted_pre_raster"), 0);
        assert_eq!(get("pipelines.parts.evict_skipped_in_use_pre_raster"), 1);
        assert_eq!(get("pipelines.parts.linked_pre_raster"), 9, "v0 must remain tracked");

        // Once v0 is no longer referenced, later overflow retries and evicts it.
        allow_v0.set(true);
        for i in 9..18 {
            linked_with(8, &format!("v{i}"), "p", |k, _| k == 0);
        }
        let c = counts();
        let get = |n: &str| c.iter().find(|(k, _)| k == n).unwrap().1;
        assert_eq!(get("pipelines.parts.evicted_pre_raster"), 10);
        assert_eq!(get("pipelines.parts.linked_pre_raster"), 8);
        reset_for_test();
    }

    #[test]
    fn pss_gate_uses_rss_fast_path_and_allows_when_threshold_zero() {
        use std::cell::Cell;
        assert!(pss_allows_with(0, || None, || None));
        let pss_calls = Cell::new(0usize);
        assert!(!pss_allows_with(
            13500,
            || Some(8000),
            || {
                pss_calls.set(pss_calls.get() + 1);
                Some(20000)
            }
        ));
        assert_eq!(pss_calls.get(), 0, "VmRSS well below threshold skips smaps_rollup");
        assert!(pss_allows_with(
            13500,
            || Some(14000),
            || {
                pss_calls.set(pss_calls.get() + 1);
                Some(14000)
            }
        ));
        assert_eq!(pss_calls.get(), 1);
        assert!(!pss_allows_with(13500, || Some(13500), || Some(12000)));
    }
}
