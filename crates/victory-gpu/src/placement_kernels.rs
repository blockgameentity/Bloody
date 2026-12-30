//! `VICTORY_PLACEMENT_KERNELS=<hash prefix|name:<shader name text>,...>`: which view of a named kernel is host memory, and why.
//!
//! The `placement.*` counters sum every dispatch of a census frame; they cannot say that `fa264909`'s UAV
//! is the one view over PCIe. For the named compute programs each census-frame dispatch logs, once per
//! distinct view and class, `placement-kernel|` lines: the view's address, length, offset inside its 64 KiB
//! page, access, class (`tile`, `pool`, `host.<why>`), the first page that keeps it off the tiles and what
//! the *other views of the same dispatch* share that page (a 3 KB UAV beside a CPU-written constants
//! buffer is a page the CPU keeps cooling). Cost: nothing while the variable is unset.
//!
//! `VICTORY_PLACEMENT_RANGES=0xstart+bytes,...` also reports any compute view intersecting
//! those title addresses, regardless of kernel. A view is a possible access, not proof
//! that a shader read or wrote it. Placement is sampled when recording the dispatch.
//! `VICTORY_PLACEMENT_FOLLOW_MAX=N` watches up to 64 additional ranges discovered
//! from named kernels' writes of at most N bytes. Addresses can change between
//! loads. Reuse of an address may bring unrelated views into the log.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{LazyLock, OnceLock};

use parking_lot::Mutex;
use victory_devmem::GRANULE;

use crate::placement::{Access, Class, Why};

/// 0 = uninitialized, 1 = empty, 2 = non-empty.
static HAS_KERNELS: AtomicU8 = AtomicU8::new(0);
/// 0 = uninitialized, 1 = hash-prefix filters only, 2 = contains at least one `name:` filter.
static HAS_NAME_FILTERS: AtomicU8 = AtomicU8::new(0);

fn kernels() -> &'static [String] {
    static V: OnceLock<Vec<String>> = OnceLock::new();
    V.get_or_init(|| {
        let parsed = parse(std::env::var("VICTORY_PLACEMENT_KERNELS").ok().as_deref());
        let has_name = parsed.iter().any(|p| p.starts_with("name:"));
        HAS_NAME_FILTERS.store(if has_name { 2 } else { 1 }, Ordering::Relaxed);
        HAS_KERNELS.store(if parsed.is_empty() { 1 } else { 2 }, Ordering::Relaxed);
        parsed
    })
}

fn parse(v: Option<&str>) -> Vec<String> {
    v.map(|s| s.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect()).unwrap_or_default()
}

/// Zero-allocation case-insensitive ASCII substring search (`needle_lower` is already ASCII-lowercased).
#[inline]
fn contains_ascii_ignore_case(haystack: &str, needle_lower: &str) -> bool {
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return false;
    }
    let h = haystack.as_bytes();
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

/// Whether a filter entry names this program: a hash prefix, or `name:<text>` for a substring of its shader name
/// (`name:smh_sim` = the whole hair-simulation family, whose hashes differ per kernel and per sim width).
#[inline]
fn filter_matches(entry: &str, hash: &str, label: &str) -> bool {
    match entry.strip_prefix("name:") {
        Some(text) => contains_ascii_ignore_case(label, text),
        None => hash.starts_with(entry),
    }
}

fn ranges() -> &'static [(u64, u64)] {
    static R: OnceLock<Vec<(u64, u64)>> = OnceLock::new();
    R.get_or_init(|| {
        let Some(spec) = std::env::var("VICTORY_PLACEMENT_RANGES").ok() else {
            return Vec::new();
        };
        spec.split(',')
            .filter_map(|s| {
                let range = parse_range(s);
                if range.is_none() {
                    tracing::warn!(range = s, "ignoring invalid placement range");
                }
                range
            })
            .collect()
    })
}

fn parse_range(s: &str) -> Option<(u64, u64)> {
    let number = |s: &str| {
        let s = s.trim();
        match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u64::from_str_radix(hex, 16).ok(),
            None => s.parse::<u64>().ok(),
        }
    };
    let (a, n) = s.split_once('+')?;
    let (a, n) = (number(a)?, number(n)?);
    Some((a, a.checked_add(n.checked_sub(1)?)?))
}

// Inclusive endpoints keep the last address representable.
fn watched(ranges: &[(u64, u64)], a: u64, n: u64) -> bool {
    n != 0
        && ranges
            .iter()
            .any(|&(lo, hi)| a <= hi && a.saturating_add(n - 1) >= lo)
}

fn follow_max() -> u64 {
    static MAX: OnceLock<u64> = OnceLock::new();
    *MAX.get_or_init(|| std::env::var("VICTORY_PLACEMENT_FOLLOW_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(0))
}

fn learn(spans: &mut Vec<(u64, u64)>, writes: &[(u64, u64)], max: u64) {
    for &(a, n) in writes {
        if spans.len() >= 64 {
            break;
        }
        if a >= 0x10000 && n != 0 && n <= max && let Some(end) = a.checked_add(n - 1) && !spans.contains(&(a, end)) {
            spans.push((a, end));
        }
    }
}

/// Whether `VICTORY_PLACEMENT_KERNELS` names any kernel (one `Relaxed` atomic load).
#[inline]
pub(crate) fn has_kernels() -> bool {
    match HAS_KERNELS.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => !kernels().is_empty(),
    }
}

/// Test hook: 0 = env decides, 1 = on, 2 = off.
#[cfg(test)]
pub(crate) static AUDIT_LABEL_CACHE_FORCE: AtomicU8 = AtomicU8::new(0);

/// `VICTORY_AUDIT_LABEL_CACHE` (default on; `=0` = old uncached shader-label/audit paths).
#[inline]
pub(crate) fn audit_label_cache_on() -> bool {
    #[cfg(test)]
    match AUDIT_LABEL_CACHE_FORCE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_AUDIT_LABEL_CACHE").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// The label (`hash(name)`) of the compute program bound on `list` when `VICTORY_PLACEMENT_KERNELS` names it (`vram_shadow/audit.rs`).
#[cfg(test)]
pub(crate) fn named_label(list: usize) -> Option<String> {
    if !has_kernels() {
        return None;
    }
    if audit_label_cache_on() {
        return named_label_arc(list).map(|a| a.as_ref().to_owned());
    }
    let filter = kernels();
    if HAS_NAME_FILTERS.load(Ordering::Relaxed) == 1 {
        let (hash, _) = crate::indirect_audit::matching_compute(list, filter, true)?;
        return Some(victory_shaders::names::label(&hash));
    }
    let (hash, label, _) = crate::indirect_audit::current_compute_shader(list)?;
    filter.iter().any(|p| filter_matches(p, &hash, &label)).then_some(label)
}

/// Whether `hash` matches `VICTORY_PLACEMENT_KERNELS` (hash prefix or `name:<text>`).
pub(crate) fn matches_compute(hash: &str) -> bool {
    if !has_kernels() {
        return false;
    }
    let filter = kernels();
    if HAS_NAME_FILTERS.load(Ordering::Relaxed) == 1 {
        return filter.iter().any(|p| hash.starts_with(p));
    }
    let label = victory_shaders::names::label(hash);
    filter.iter().any(|p| filter_matches(p, hash, &label))
}

/// Zero-alloc cached counterpart to [`named_label`] for the per-flush audit path (`scratch_audit.rs`).
pub(crate) fn named_label_arc(list: usize) -> Option<std::sync::Arc<str>> {
    use std::cell::RefCell;
    use std::sync::Arc;
    if !has_kernels() {
        return None;
    }
    let filter = kernels();
    if !audit_label_cache_on() {
        if HAS_NAME_FILTERS.load(Ordering::Relaxed) == 1 {
            let (hash, _) = crate::indirect_audit::matching_compute(list, filter, true)?;
            return Some(Arc::from(victory_shaders::names::label(&hash)));
        }
        let (hash, label, _) = crate::indirect_audit::current_compute_shader(list)?;
        return filter.iter().any(|p| filter_matches(p, &hash, &label)).then(|| Arc::from(label));
    }
    const CACHE_LEN: usize = 64;
    struct Entry {
        loaded: bool,
        hash: Option<Arc<str>>,
        matched: Option<Arc<str>>,
    }
    impl Entry {
        const fn empty() -> Self {
            Self { loaded: false, hash: None, matched: None }
        }
    }
    thread_local! {
        static CACHE: RefCell<Option<Box<[Entry; CACHE_LEN]>>> = const { RefCell::new(None) };
    }
    #[inline]
    fn slot_of(hash: &str) -> usize {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        hash.hash(&mut h);
        (h.finish() >> 58) as usize
    }
    let loaded = victory_shaders::names::loaded();
    let hash_only = HAS_NAME_FILTERS.load(Ordering::Relaxed) == 1;
    crate::indirect_audit::with_compute_shader_arc(list, |hash, _| {
        let idx = slot_of(hash.as_ref());
        let cached = CACHE.with(|c| {
            let guard = c.borrow();
            let entry = &guard.as_deref()?[idx];
            if entry.loaded != loaded {
                return None;
            }
            let ch = entry.hash.as_ref()?;
            if Arc::ptr_eq(ch, hash) || ch.as_ref() == hash.as_ref() {
                Some(entry.matched.clone())
            } else {
                None
            }
        });
        if let Some(hit) = cached {
            return hit;
        }
        let matched: Option<Arc<str>> = if hash_only {
            filter
                .iter()
                .any(|p| hash.starts_with(p))
                .then(|| Arc::from(victory_shaders::names::label(hash.as_ref())))
        } else {
            let label = victory_shaders::names::label(hash.as_ref());
            filter
                .iter()
                .any(|p| filter_matches(p, hash.as_ref(), &label))
                .then(|| Arc::from(label))
        };
        let hash_clone = Arc::clone(hash);
        let matched_clone = matched.clone();
        CACHE.with(|c| {
            let mut guard = c.borrow_mut();
            let arr = guard.get_or_insert_with(|| Box::new(std::array::from_fn(|_| Entry::empty())));
            arr[idx] = Entry { loaded, hash: Some(hash_clone), matched: matched_clone };
        });
        matched
    })
    .flatten()
}

/// A view of the dispatch: `(access, start, len)`.
pub(crate) type View = (Access, u64, u64);

/// The other views that have a byte in a 64 KiB page `[start, start + len)` touches.
pub(crate) fn page_mates(views: &[View], at: usize) -> Vec<View> {
    let (_, start, len) = views[at];
    let (lo, hi) = (start / GRANULE, start.saturating_add(len.max(1) - 1) / GRANULE);
    views
        .iter()
        .enumerate()
        .filter(|&(i, &(_, s, l))| i != at && s / GRANULE <= hi && s.saturating_add(l.max(1) - 1) / GRANULE >= lo)
        .map(|(_, &v)| v)
        .collect()
}

static SAID: LazyLock<Mutex<HashMap<(String, u64, u64, bool), (String, u64)>>> = LazyLock::new(Default::default);

/// A compute dispatch of `list` on a census frame resolved these views.
pub(crate) fn on_dispatch(list: usize, writes: &[(u64, u64)], reads: &[(u64, u64)], skipped: bool, mut classify: impl FnMut(u64, u64) -> Class) {
    let filter = kernels();
    let spans = ranges();
    if filter.is_empty()
        && (spans.is_empty()
            || !writes
                .iter()
                .chain(reads)
                .any(|&(a, n)| watched(spans, a, n)))
    {
        return;
    }
    let Some((hash, label, _)) = crate::indirect_audit::current_compute_shader(list) else {
        return;
    };
    let named = filter.iter().any(|p| filter_matches(p, &hash, &label));
    static LEARNED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    let max = follow_max();
    let mut learned = smallvec::SmallVec::<[(u64, u64); 8]>::new();
    if max != 0 {
        let mut current = LEARNED.lock();
        if named {
            learn(&mut current, writes, max);
        } else {
            learned.extend_from_slice(&current);
        }
    }
    let matches = |a, n| watched(spans, a, n) || watched(&learned, a, n);
    if !named && !writes.iter().chain(reads).any(|&(a, n)| matches(a, n)) {
        return;
    }
    let mut views: Vec<View> = writes.iter().map(|&(a, n)| (Access::Write, a, n)).collect();
    views.extend(reads.iter().map(|&(a, n)| (Access::Read, a, n)));
    views.retain(|&(_, a, n)| a >= 0x10000 && n != 0);
    for i in 0..views.len() {
        let (access, a, n) = views[i];
        if !named && !matches(a, n) {
            continue;
        }
        let class = classify(a, n);
        let cell = match class {
            Class::Tile if crate::phys::vram_shadow::serves(a, n) => "shadow".to_owned(),
            Class::Tile => "tile".to_owned(),
            Class::Pool => "pool".to_owned(),
            Class::Host(w) => format!("host.{}", w.slug()),
        };
        let key = (hash.clone(), a, n, access == Access::Write);
        {
            let mut said = SAID.lock();
            if said.len() > 4096 {
                said.clear();
            }
            let e = said.entry(key).or_insert_with(|| (String::new(), 0));
            e.1 += 1;
            if e.0 == cell {
                continue;
            }
            e.0 = cell.clone();
        }
        let host = matches!(class, Class::Host(w) if w != Why::Pool);
        let (reason, page) = if host {
            crate::phys::vram_tiles::uncovered_reason_at(a, n)
        } else {
            ("-", 0)
        };
        // All the pages of a host view, not only the first: an edge page shared with a neighbour, or the whole view.
        let [granules, tiles, banned, cooling] = if host { crate::phys::vram_tiles::granule_census(a, n) } else { [0; 4] };
        let args_arena = host && crate::phys::vram_tiles::written::no_hitch::overlaps_args_arena(a, n);
        let split_suffix = split_diag_suffix(a, n, host);
        let mates: Vec<String> = page_mates(&views, i)
            .iter()
            .map(|&(x, s, l)| format!("{}:{s:#x}+{l}", if x == Access::Write { "W" } else { "R" }))
            .collect();
        tracing::info!(
            "placement-kernel|{hash}|{label}|{}|{a:#x}+{n}|page_off={:#x}|{cell}|first_blocking_page={page:#x} reason={reason}|page_mates=[{}]|granules={granules} tiles={tiles} banned={banned} cooling={cooling}{}{split_suffix}{}",
            if access == Access::Write { "W" } else { "R" },
            a % GRANULE,
            mates.join(" "),
            if args_arena { "|args_arena=1" } else { "" },
            if skipped { "|skipped" } else { "" }
        );
    }
}

/// Optional `|args_split=<decision>|args_exempt=<0|1>` suffix for `placement-kernel` lines when
/// `VICTORY_ARGS_SHADOW_SPLIT=1` is active (empty string when disabled or not host-placed).
#[inline]
fn split_diag_suffix(a: u64, n: u64, host: bool) -> String {
    if !host {
        return String::new();
    }
    match crate::phys::vram_tiles::written::args::split_wire::split_diag(a, n) {
        Some((label, exempt)) => format!("|args_split={label}|args_exempt={exempt}"),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learn_tracks_bounded_distinct_writes_across_load_addresses() {
        let mut spans = Vec::new();
        let writes = [(0x734ec9f6c0, 480), (0x734c43fe90, 52), (0x10000, 57600), (0, 1), (0x20000, 0), (u64::MAX, 2)];
        for _ in 0..2 {
            learn(&mut spans, &writes, 480);
        }
        assert_eq!(spans.len(), 2);
        assert!(watched(&spans, 0x734ec9f6d0, 4));
        assert!(watched(&spans, 0x734c43fe8c, 8));
        assert!(!watched(&spans, 0x734c43ff10, 12));
        for i in 0..100 {
            learn(&mut spans, &[(0x30000 + i, 1)], 480);
        }
        assert_eq!(spans.len(), 64);
    }

    #[test]
    fn watch_includes_partial_aliases_but_excludes_adjacent_counters() {
        let r = [parse_range(" 0x7340e4ff30 + 52 ").unwrap()];
        assert!(watched(&r, 0x7340e4ff2f, 2));
        assert!(watched(&r, 0x7340e4ff63, 4));
        assert!(watched(&r, 0x7340e40000, GRANULE));
        assert!(!watched(&r, 0x7340e4ff20, 16));
        assert!(!watched(&r, 0x7340e4ff64, 4));
        assert!(!watched(&r, 0x7340e4ff30, 0));
        assert_eq!(parse_range("123+0X10"), Some((123, 138)));
        assert_eq!(parse_range("1+0"), None);
        assert_eq!(parse_range("0xffffffffffffffff+2"), None);
        assert!(watched(
            &[parse_range("0xffffffffffffffff+1").unwrap()],
            u64::MAX,
            1
        ));
    }

    #[test]
    fn the_filter_is_a_comma_list_of_lowercase_prefixes() {
        assert_eq!(parse(Some("FA264909, eed314ce,,")), vec!["fa264909", "eed314ce"]);
        assert!(parse(None).is_empty());
        assert!(parse(Some("")).is_empty());
    }

    #[test]
    fn a_name_entry_matches_the_shader_name_not_the_hash() {
        let label = "4105abc0ddf4ac32(smh_sim_3:CS_SolvePerVertConstraint)";
        assert!(filter_matches("name:smh_sim", "4105abc0ddf4ac32", label));
        assert!(filter_matches("name:cs_solvepervert", "4105abc0ddf4ac32", label));
        assert!(!filter_matches("name:smh_sim", "fa264909039d99a6", "fa264909039d99a6(deferred_tiled:CS_ComputeDerivedLightClusters)"));
        assert!(!filter_matches("name:", "4105abc0ddf4ac32", label));
        assert!(filter_matches("4105abc0", "4105abc0ddf4ac32", label));
        assert!(!filter_matches("smh_sim", "4105abc0ddf4ac32", label));
        assert_eq!(parse(Some("Name:SMH_sim, fa264909")), vec!["name:smh_sim", "fa264909"]);
    }

    #[test]
    fn page_mates_are_the_other_views_sharing_a_64k_page() {
        let g = GRANULE;
        // A 3 KB UAV and a 6 KB SRV and a 544 B constants view in one page; a 6 MB SRV elsewhere.
        let views: Vec<View> = vec![
            (Access::Write, 7 * g + 0xf150, 3072),
            (Access::Read, 7 * g + 0xc150, 6144),
            (Access::Read, 7 * g + 0xfd70, 544),
            (Access::Read, 40 * g, 6 << 20),
        ];
        assert_eq!(page_mates(&views, 0), vec![views[1], views[2]]);
        assert_eq!(page_mates(&views, 3), vec![]);
        // A view that ends exactly at the page's end does not reach the next page.
        let views = vec![(Access::Write, 3 * g, g), (Access::Read, 4 * g, 4)];
        assert!(page_mates(&views, 0).is_empty());
        let views = vec![(Access::Write, 3 * g + 1, g), (Access::Read, 4 * g, 4)];
        assert_eq!(page_mates(&views, 0).len(), 1);
    }

    #[test]
    fn contains_ascii_ignore_case_handles_edges() {
        assert!(contains_ascii_ignore_case("4105abc0(SMH_Sim_3:CS_Solve)", "smh_sim"));
        assert!(contains_ascii_ignore_case("ABC", "abc"));
        assert!(contains_ascii_ignore_case("xABC", "abc"));
        assert!(contains_ascii_ignore_case("ABCx", "abc"));
        assert!(!contains_ascii_ignore_case("ab", "abc"));
        assert!(!contains_ascii_ignore_case("ABC", ""));
        assert!(!contains_ascii_ignore_case("deferred_tiled", "smh_sim"));
    }

    #[test]
    fn cached_named_label_matches_uncached_path() {
        let _serial = crate::test_serial::lock();
        // Ensure `kernels()` initializes with a `name:` filter if unset.
        let list = 0x9991usize;
        crate::indirect_audit::note_compute_pipeline(list, "fa264909039d99a6", true);
        AUDIT_LABEL_CACHE_FORCE.store(2, Ordering::Relaxed);
        let old = named_label(list);
        AUDIT_LABEL_CACHE_FORCE.store(1, Ordering::Relaxed);
        let new1 = named_label_arc(list).map(|a| a.as_ref().to_owned());
        let new2 = named_label_arc(list).map(|a| a.as_ref().to_owned());
        assert_eq!(old, new1);
        assert_eq!(old, new2);
        crate::indirect_audit::clear_compute_list(list);
        AUDIT_LABEL_CACHE_FORCE.store(0, Ordering::Relaxed);
    }

    #[test]
    fn split_diag_suffix_reports_subpage_and_exempt_states_only_when_enabled() {
        let _serial = crate::test_serial::lock();
        let args = crate::phys::vram_tiles::written::args::test_mark_range;
        let forget = crate::phys::vram_tiles::written::args::test_forget_page;
        let page = 0xf54f_0000u64;
        let exact = 0xf54f_dc00u64;
        let mate = 0xf54f_59e0u64;
        let sub_mate = 0xf54f_d000u64;
        let eed = 0x73_4b25_0000u64;
        let eed_len = 1_835_008u64;
        let eed_args_page = 0x73_4b41_0000u64;

        crate::phys::vram_shadow::args::split::set_test_override(Some(false));
        assert_eq!(split_diag_suffix(exact, 480, true), "");
        assert_eq!(split_diag_suffix(mate, 128, false), "");

        crate::phys::vram_shadow::args::split::set_test_override(Some(true));
        args(exact, 480);
        args(eed_args_page, 16_384);
        assert_eq!(split_diag_suffix(exact, 480, true), "|args_split=exact_args|args_exempt=0");
        assert_eq!(split_diag_suffix(mate, 128, true), "|args_split=page_mate_disjoint|args_exempt=0");
        assert_eq!(split_diag_suffix(sub_mate, 128, true), "|args_split=subpage_mate_disjoint|args_exempt=0");
        assert_eq!(split_diag_suffix(eed, eed_len, true), "|args_split=clear|args_exempt=1");
        assert_eq!(split_diag_suffix(exact, 480, false), "");

        forget(page, 1);
        forget(eed_args_page, 1);
        crate::phys::vram_shadow::args::split::set_test_override(None);
    }

    #[test]
    #[ignore = "bench: VICTORY_PLACEMENT_KERNELS=fa264909,name:smh_sim cargo nextest run --release -p victory-gpu named_label_bench --run-ignored all --no-capture"]
    fn named_label_bench() {
        let _serial = crate::test_serial::lock();
        // SAFETY: benchmark test run in its own nextest process before kernels() init.
        unsafe { std::env::set_var("VICTORY_PLACEMENT_KERNELS", "fa264909,name:smh_sim") };
        let list = 0x9992usize;
        crate::indirect_audit::note_compute_pipeline(list, "4105abc0ddf4ac32", true);
        const ITERS: usize = 300_000;
        for round in 0..4u32 {
            let order = if round % 2 == 0 { [2u8, 1u8] } else { [1u8, 2u8] };
            for mode in order {
                AUDIT_LABEL_CACHE_FORCE.store(mode, Ordering::Relaxed);
                let t0 = std::time::Instant::now();
                let mut hits = 0usize;
                for _ in 0..ITERS {
                    if std::hint::black_box(named_label_arc(list)).is_some() {
                        hits += 1;
                    }
                }
                let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
                println!("named_label round={round} cached={}: {ns:.1} ns/call (hits={hits})", mode == 1);
            }
        }
        crate::indirect_audit::clear_compute_list(list);
        AUDIT_LABEL_CACHE_FORCE.store(0, Ordering::Relaxed);
    }
}
