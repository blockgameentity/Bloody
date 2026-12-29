//! Which of our render-target images share console memory, and which the title has declared dead
//! (`VICTORY_ALIAS_CENSUS=1`, off by default, runtime, no warm; it frees nothing).
//!
//! The title places its targets in pools whose 64 KiB pages it maps at several addresses. Every target is an image
//! of its own here, so memory the console uses twice a frame is held twice. The addresses differ: only the
//! backing pages (`phys::backing_of`) show it.
//!
//! The title also says when a target's contents end: an enhanced texture barrier over all subresources to
//! `LayoutAfter = UNDEFINED` (`off`), and one from `LayoutBefore = UNDEFINED` before the next use (`on`). By D3D12's
//! rules what the texture held is undefined between the two. Barriers are counted when recorded, not when they run.
//!
//! Read `alias_census.*` in the counters, and `alias-census.tsv` beside them (one line an image).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{DESCRIPTIONS, TARGETS};
use crate::object::This;

#[path = "mem_slim_v3.rs"]
pub(crate) mod mem_slim_v3;

const PAGE: u64 = 64 << 10;
/// Frames without a use (or since the title's `off`) before an image counts as idle (or dead).
const IDLE_FRAMES: u64 = 600;
/// Tighter barrier-dead horizon under `VICTORY_VRAM_COMPACT_4K=1`.
const DEAD_COMPACT_FRAMES: u64 = 120;
/// Conservative idle horizon before reclaiming an aliased target whose pages are overwritten by an active target.
const COVERED_COMPACT_FRAMES: u64 = 300;
/// Dead-only reclaim horizon under `VICTORY_MEM_SLIM_V3=1` (never touches live/uncovered textures).
const DEAD_SLIM_V3_FRAMES: u64 = 60;
/// Covered-idle reclaim horizon under `VICTORY_MEM_SLIM_V3=1`.
const COVERED_SLIM_V3_FRAMES: u64 = 180;
/// Cap retirements per periodic sweep so frame pacing never spikes.
const MAX_RECLAIM_PER_SWEEP: usize = 64;
const UNDEFINED: u32 = u32::MAX;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_ALIAS_CENSUS").is_ok_and(|v| v.trim() == "1")
            || victory_vulkan::vram_ledger::compact_4k()
            || mem_slim_v3::enabled()
    })
}

fn compact_reclaim_on() -> bool {
    victory_vulkan::vram_ledger::compact_4k() || mem_slim_v3::enabled()
}

/// Reclaim policy parameters (deterministic for CPU tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReclaimPolicy {
    dead_frames: u64,
    covered_frames: u64,
    max_per_sweep: usize,
}

impl ReclaimPolicy {
    const COMPACT_4K: Self = Self {
        dead_frames: DEAD_COMPACT_FRAMES,
        covered_frames: COVERED_COMPACT_FRAMES,
        max_per_sweep: MAX_RECLAIM_PER_SWEEP,
    };
    const MEM_SLIM_V3: Self = Self {
        dead_frames: DEAD_SLIM_V3_FRAMES,
        covered_frames: COVERED_SLIM_V3_FRAMES,
        max_per_sweep: MAX_RECLAIM_PER_SWEEP,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReclaimReason {
    /// Title signalled `LayoutAfter = UNDEFINED` on all subresources and never reused it.
    DeadBarrier,
    /// Idle target whose entire backing page set is actively used by newer target(s).
    IdleCovered,
    /// Older duplicate image at the exact same console address and identical backing pages.
    SameStartStale,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReclaimCandidate {
    key: u64,
    bytes: u64,
    expected_last_use: u64,
    reason: ReclaimReason,
}

/// What the title's barriers said of one resource.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Signals {
    /// The texture's console address.
    start: u64,
    ons: u64,
    offs: u64,
    last_on: u64,
    last_off: u64,
    /// The last signal was an `off`.
    dead: bool,
}

impl Signals {
    fn note(&mut self, signal: Signal, frame: u64) {
        match signal {
            Signal::On => (self.ons, self.last_on, self.dead) = (self.ons + 1, frame, false),
            Signal::Off => (self.offs, self.last_off, self.dead) = (self.offs + 1, frame, true),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Signal {
    On,
    Off,
}

/// The signal of a texture barrier: its layouts, and whether it names every subresource.
fn signal_of(layout_before: u32, layout_after: u32, range: [u32; 6]) -> Option<Signal> {
    // `NumMipLevels == 0`: the first word is a subresource index, all ones for every one.
    if range[0] != u32::MAX || range[1] != 0 {
        return None;
    }
    match (layout_before == UNDEFINED, layout_after == UNDEFINED) {
        (true, false) => Some(Signal::On),
        (false, true) => Some(Signal::Off),
        _ => None,
    }
}

static SIGNALS: Mutex<Option<FxHashMap<usize, Signals>>> = Mutex::new(None);
/// Signals of some subresources only: left out.
static PARTIAL: AtomicU64 = AtomicU64::new(0);
static RECLAIMED_N: AtomicU64 = AtomicU64::new(0);
static RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);
static RECLAIMED_DEAD_N: AtomicU64 = AtomicU64::new(0);
static RECLAIMED_COVERED_N: AtomicU64 = AtomicU64::new(0);
static RECLAIMED_SAME_START_N: AtomicU64 = AtomicU64::new(0);
static RECLAIMED_SKIPPED_RACED_N: AtomicU64 = AtomicU64::new(0);

/// One texture barrier of the title: `resource` is live for the call.
pub(crate) fn note_barrier(resource: This, header: [u32; 6], range: [u32; 6]) {
    if header[4] != UNDEFINED && header[5] != UNDEFINED {
        return;
    }
    let Some(signal) = signal_of(header[4], header[5], range) else {
        PARTIAL.fetch_add(1, Relaxed);
        return;
    };
    let Some((at, _)) = crate::resource::texture_memory(resource) else { return };
    let mut all = SIGNALS.lock();
    let s = all.get_or_insert_with(FxHashMap::default).entry(resource as usize).or_default();
    if s.start != at as u64 {
        // Another texture in the memory of a released resource object.
        *s = Signals { start: at as u64, ..Signals::default() };
    }
    s.note(signal, crate::frame::current());
}

/// One writable image.
#[derive(Default, Clone, Debug)]
struct Row {
    key: u64,
    start: u64,
    len: u64,
    /// The 64 KiB backing pages, empty = not known.
    pages: Vec<(u64, u64)>,
    /// What the driver allocated, and what the texels take.
    alloc: u64,
    texels: u64,
    last_use: u64,
    signals: Option<Signals>,
    /// True when multiple live keys in `TARGETS` reference the same `VkImage`.
    shared_image: bool,
    shape: String,
}

impl Row {
    fn idle(&self, now: u64) -> bool {
        now.saturating_sub(self.last_use) >= IDLE_FRAMES
    }

    /// Declared dead by the title for [`IDLE_FRAMES`], and not used by us since.
    fn dead(&self, now: u64) -> bool {
        self.dead_after(now, IDLE_FRAMES)
    }

    fn dead_after(&self, now: u64, frames: u64) -> bool {
        self.signals.is_some_and(|s| s.dead && s.offs > 0 && now.saturating_sub(s.last_off) >= frames && self.last_use <= s.last_off)
    }
}

#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
struct Tally {
    n: u64,
    bytes: u64,
}

impl Tally {
    fn add(&mut self, bytes: u64) {
        self.n += 1;
        self.bytes += bytes;
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Summary {
    images: Tally,
    texel_bytes: u64,
    /// No console pages known.
    unknown: Tally,
    /// Console memory the images show, each image's own pages added up, and each page once.
    shown_bytes: u64,
    union_bytes: u64,
    /// At least one page is another image's too.
    shared: Tally,
    /// Another image starts at the same address (a texture held under two keys, or an alias of the same place).
    same_start: Tally,
    /// The title's barriers end and begin its contents.
    signalled: Tally,
    idle: Tally,
    /// Idle, and every page is also an image's that is not idle.
    idle_covered: Tally,
    /// [`Row::dead`]: the title itself gave the contents up.
    dead: Tally,
}

/// The totals, and for each row how many of its pages another row shows too.
fn summarize(rows: &[Row], now: u64) -> (Summary, Vec<u64>) {
    let mut owners: FxHashMap<(u64, u64), (u32, bool)> = FxHashMap::default();
    let mut starts: FxHashMap<u64, u32> = FxHashMap::default();
    for r in rows {
        for &p in &r.pages {
            let o = owners.entry(p).or_default();
            o.0 += 1;
            o.1 |= !r.idle(now);
        }
        if r.start != 0 {
            *starts.entry(r.start).or_default() += 1;
        }
    }
    let mut s = Summary { union_bytes: owners.len() as u64 * PAGE, ..Summary::default() };
    let mut shared_pages = Vec::with_capacity(rows.len());
    for r in rows {
        s.images.add(r.alloc);
        s.texel_bytes += r.texels;
        s.shown_bytes += r.pages.len() as u64 * PAGE;
        let shared = r.pages.iter().filter(|p| owners[*p].0 > 1).count() as u64;
        shared_pages.push(shared);
        if r.pages.is_empty() {
            s.unknown.add(r.alloc);
        }
        if shared > 0 {
            s.shared.add(r.alloc);
        }
        if starts.get(&r.start).is_some_and(|&n| n > 1) {
            s.same_start.add(r.alloc);
        }
        if r.signals.is_some_and(|x| x.ons > 0 && x.offs > 0) {
            s.signalled.add(r.alloc);
        }
        if r.idle(now) {
            s.idle.add(r.alloc);
            if !r.pages.is_empty() && r.pages.iter().all(|p| owners[p].1) {
                s.idle_covered.add(r.alloc);
            }
        }
        if r.dead(now) {
            s.dead.add(r.alloc);
        }
    }
    (s, shared_pages)
}

/// Selects provably dead or aliased-overwritten writable targets for safe deferred retirement.
/// Never picks rows sharing a `VkImage` handle with another live key, and sorts largest-first.
fn reclaim_candidates(rows: &[Row], now: u64, policy: ReclaimPolicy) -> Vec<ReclaimCandidate> {
    // Track the newest active `last_use` per backing 64 KiB page.
    let mut page_newest_active: FxHashMap<(u64, u64), u64> = FxHashMap::default();
    let mut by_start_active: FxHashMap<u64, Vec<(u64, &[ (u64, u64) ])>> = FxHashMap::default();
    for r in rows {
        let active = now.saturating_sub(r.last_use) < policy.dead_frames;
        if active {
            for &p in &r.pages {
                let entry = page_newest_active.entry(p).or_insert(0);
                *entry = (*entry).max(r.last_use);
            }
            if r.start != 0 && !r.pages.is_empty() {
                by_start_active.entry(r.start).or_default().push((r.last_use, &r.pages));
            }
        }
    }
    let mut out = Vec::new();
    for r in rows {
        if r.shared_image || r.key == 0 {
            continue;
        }
        let reason = if r.dead_after(now, policy.dead_frames) {
            Some(ReclaimReason::DeadBarrier)
        } else if r.start != 0
            && !r.pages.is_empty()
            && now.saturating_sub(r.last_use) >= policy.dead_frames
            && by_start_active
                .get(&r.start)
                .is_some_and(|others| others.iter().any(|&(lu, ps)| lu > r.last_use && ps == r.pages.as_slice()))
        {
            Some(ReclaimReason::SameStartStale)
        } else if !r.pages.is_empty()
            && now.saturating_sub(r.last_use) >= policy.covered_frames
            && r.pages
                .iter()
                .all(|p| page_newest_active.get(p).is_some_and(|&lu| lu > r.last_use))
        {
            Some(ReclaimReason::IdleCovered)
        } else {
            None
        };
        if let Some(reason) = reason {
            out.push(ReclaimCandidate {
                key: r.key,
                bytes: r.alloc,
                expected_last_use: r.last_use,
                reason,
            });
        }
    }
    // Reclaim largest dead targets first to drop VRAM peak fastest under the per-sweep cap.
    out.sort_unstable_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.key.cmp(&b.key)));
    out.truncate(policy.max_per_sweep);
    out
}

fn reclaim(candidates: &[ReclaimCandidate]) {
    let mut retired = 0u64;
    let mut bytes = 0u64;
    for c in candidates {
        let key = c.key as usize;
        // Re-check `last_used_frame` right before retiring so a concurrent bind never loses its target.
        let still_stale = TARGETS
            .with_ref(key, |t| t.last_used_frame.load(Relaxed) == c.expected_last_use)
            .unwrap_or(false);
        if !still_stale {
            RECLAIMED_SKIPPED_RACED_N.fetch_add(1, Relaxed);
            continue;
        }
        super::made::retire(key);
        retired += 1;
        bytes = bytes.saturating_add(c.bytes);
        match c.reason {
            ReclaimReason::DeadBarrier => RECLAIMED_DEAD_N.fetch_add(1, Relaxed),
            ReclaimReason::IdleCovered => RECLAIMED_COVERED_N.fetch_add(1, Relaxed),
            ReclaimReason::SameStartStale => RECLAIMED_SAME_START_N.fetch_add(1, Relaxed),
        };
    }
    if retired > 0 {
        RECLAIMED_N.fetch_add(retired, Relaxed);
        RECLAIMED_BYTES.fetch_add(bytes, Relaxed);
        mem_slim_v3::note_targets_reclaimed(retired, bytes);
        tracing::info!(
            retired,
            reclaimed_mib = bytes / (1 << 20),
            "reclaimed dead/aliased render targets via deferred retirement"
        );
    }
}

/// The distinct 64 KiB pages behind `[start, start + len)`, sorted for deterministic comparison.
fn pages_of(start: u64, len: u64) -> Vec<(u64, u64)> {
    let mut seen = FxHashSet::default();
    if let Some(backing) = crate::phys::backing_of(start, len) {
        backing.for_each_page(len, |p| {
            seen.insert(p);
        });
    }
    let mut out: Vec<(u64, u64)> = seen.into_iter().collect();
    out.sort_unstable();
    out
}

fn scan() -> Vec<Row> {
    let mut images = Vec::new();
    let mut raw_refs: FxHashMap<u64, u32> = FxHashMap::default();
    TARGETS.for_each(|key, t| {
        let raw = t.image.raw();
        *raw_refs.entry(raw).or_default() += 1;
        images.push((key, std::sync::Arc::clone(&t.image), t.vram_bytes, t.last_used_frame.load(Relaxed)));
    });
    let signals = SIGNALS.lock().clone().unwrap_or_default();
    let by_start: FxHashMap<u64, Signals> = signals.values().map(|s| (s.start, *s)).collect();
    let mut seen = FxHashSet::default();
    let mut rows = Vec::new();
    for (key, image, texels, last_use) in images {
        let Some(desc) = DESCRIPTIONS.get(key).filter(|d| d.gpu_writable()) else { continue };
        let raw = image.raw();
        if !seen.insert(raw) {
            continue;
        }
        let own = signals.get(&key).copied();
        // A texture of a resource object has a record or a signal with its address; a placed view's key is the address.
        let (start, len) = super::made::span_of_made(key).map_or_else(
            || (own.map_or(key as u64, |s| s.start), super::made::span(&desc, texels)),
            |(start, end)| (start, end - start),
        );
        let pages = pages_of(start, len);
        let (_, dxgi, w, h, mips, flags) = desc.shape_summary();
        let d = image.description();
        rows.push(Row {
            key: key as u64,
            start: if pages.is_empty() { 0 } else { start },
            len,
            pages,
            alloc: image.allocated_bytes(),
            texels,
            last_use,
            signals: own.or_else(|| by_start.get(&start).copied()),
            shared_image: raw_refs.get(&raw).is_some_and(|&n| n > 1),
            shape: format!("{w}x{h}\t{}\t{mips}\t{dxgi}\t{:#x}\t{:?}\t{:#x}", d.array_layers(), flags, d.format, d.usage.as_raw()),
        });
    }
    rows.sort_by_key(|r| (r.start, r.key));
    rows
}

fn table(rows: &[Row], shared: &[u64], now: u64) -> String {
    use std::fmt::Write as _;
    let mut out = format!(
        "# frame {now}; pages of 64 KiB\nkey\taddress\tlen\tsize\tlayers\tmips\tdxgi\tflags\tformat\tusage\talloc\ttexels\tpages\tshared_pages\tfirst_backing\tfirst_page\tlast_use\tons\toffs\tlast_on\tlast_off\tdead\n"
    );
    for (r, shared) in rows.iter().zip(shared) {
        let s = r.signals.unwrap_or_default();
        let (backing, page) = r.pages.iter().min().copied().unwrap_or_default();
        let _ = writeln!(
            out,
            "{:#x}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{shared}\t{backing:#x}\t{page:#x}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.key, r.start, r.len, r.shape, r.alloc, r.texels, r.pages.len(), r.last_use, s.ons, s.offs, s.last_on, s.last_off,
            u8::from(r.dead(now)),
        );
    }
    out
}

/// The dump comes once a second; the walk is made again every tenth time (fifth under `VICTORY_MEM_SLIM_V3=1`).
fn fields(out: &mut Vec<(String, u64)>) {
    static LAST: Mutex<(u64, Vec<(String, u64)>)> = Mutex::new((0, Vec::new()));
    let mut last = LAST.lock();
    let stride = if mem_slim_v3::enabled() { 5 } else { 10 };
    if last.0.is_multiple_of(stride) {
        last.1 = measure();
    }
    last.0 += 1;
    out.extend(last.1.iter().cloned());
}

fn measure() -> Vec<(String, u64)> {
    let now = crate::frame::current();
    let rows = scan();
    let (s, shared) = summarize(&rows, now);
    if compact_reclaim_on() {
        let policy = if mem_slim_v3::enabled() {
            ReclaimPolicy::MEM_SLIM_V3
        } else {
            ReclaimPolicy::COMPACT_4K
        };
        let candidates = reclaim_candidates(&rows, now, policy);
        if !candidates.is_empty() {
            reclaim(&candidates);
        }
    }
    mem_slim_v3::sweep();
    if let Some(path) = std::env::var_os("VICTORY_COUNTERS") {
        let path = std::path::Path::new(&path).with_file_name("alias-census.tsv");
        if let Err(error) = std::fs::write(&path, table(&rows, &shared, now)) {
            tracing::warn!(%error, path = %path.display(), "alias census: the table was not written");
        }
    }
    let mut out = Vec::new();
    for (name, t) in [
        ("images", s.images),
        ("unknown", s.unknown),
        ("shared", s.shared),
        ("same_start", s.same_start),
        ("signalled", s.signalled),
        ("idle", s.idle),
        ("idle_covered", s.idle_covered),
        ("dead", s.dead),
    ] {
        out.push((format!("alias_census.{name}_n"), t.n));
        out.push((format!("alias_census.{name}_bytes"), t.bytes));
    }
    for (name, v) in [
        ("frame", now),
        ("texel_bytes", s.texel_bytes),
        ("shown_bytes", s.shown_bytes),
        ("union_bytes", s.union_bytes),
        ("partial_signals", PARTIAL.load(Relaxed)),
        ("compact_4k_on", u64::from(compact_reclaim_on())),
        ("reclaimed_n", RECLAIMED_N.load(Relaxed)),
        ("reclaimed_bytes", RECLAIMED_BYTES.load(Relaxed)),
        ("reclaimed_dead_n", RECLAIMED_DEAD_N.load(Relaxed)),
        ("reclaimed_covered_n", RECLAIMED_COVERED_N.load(Relaxed)),
        ("reclaimed_same_start_n", RECLAIMED_SAME_START_N.load(Relaxed)),
        ("reclaimed_skipped_raced_n", RECLAIMED_SKIPPED_RACED_N.load(Relaxed)),
    ] {
        out.push((format!("alias_census.{name}"), v));
    }
    out
}

/// Registers the census with the counters dump when it is on.
pub(crate) fn register() {
    if mem_slim_v3::enabled() {
        mem_slim_v3::register();
    }
    if on() {
        crate::counters::register_provider(fields);
    }
}

#[cfg(test)]
#[path = "alias_census_tests.rs"]
mod tests;
