//! `VICTORY_PHYS_TRIM`: import only the mapped part of a chunk (default off).
//!
//! A host-pointer import pins and commits every page of its range (G6: the driver faults the whole
//! range in at `vkAllocateMemory`; a hole punched before the import is refaulted by it, a hole
//! punched after it frees nothing). A chunk is 256 MiB of a *backing* (the memfd of one
//! `XMemAllocatePhysicalPages`), whether the title ever mapped those pages at an address or not.
//! A page that no address shows can never be read by a shader (every GPU access goes through a title
//! address) nor written by the title, so it is commit for nothing: w116 census, 11.1 GB pinned,
//! 7.85 GB of it forced (`phys.chunk_forced_commit_bytes`), 3.7 GB resident-and-all-zero.
//!
//! What it does: the plan `place` computed (a title window inside one chunk) is replaced by one over
//! the **hull of the mapped pages around the window**, in backing space:
//!
//! 1. the books say which backing bytes any address shows (`BACKING_VIEWS`, aliases collapse);
//! 2. ranges closer than [`gap`] (`VICTORY_PHYS_TRIM_GAP_MIB`, 8) are one range, so a title that maps
//!    a region page by page does not make one import per page (the `stamp_fill` failure: 12k imports,
//!    2.4 s/frame); the bridged gap is the only waste, at most `gap` per mapped range;
//! 3. the range holding the window, rounded outward to a multiple of [`gap`] (a run that grows page by
//!    page re-imports once per `gap`, not once per page) and cut to the standard chunk's bounds, is
//!    the import (a chunk id from [`super::clip::clipped_id`], so the standard
//!    chunk key is never reused for a part of it). A fully mapped chunk keeps its standard plan.
//!
//! **No view is cut.** The window handed back (`va_lo..va_hi`, a run inside one chunk) is the one the
//! standard plan has, byte for byte; the import only gets *smaller around* it, and the run's own pages
//! are mapped by definition, so the window is always inside the hull. What differs is the chunk's id and
//! its `into`. When the title maps more pages next to an imported range, a window that is no longer
//! inside any live part makes a new, larger part (old windows keep the old buffer until their import
//! retires; the same pages are pinned once). An address inside a live part is served from it, so the
//! growth of the hull does not re-import what is already served. A books hook that is missing, or a
//! window the books do not show (a remap in flight), keeps the standard plan.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::clip::clipped_id;
use super::vram::BACKING_VIEWS;
use super::{PhysRun, Plan};

/// `(address, len, offset in the backing)` of every address showing a byte range of a backing.
pub(crate) type Views = Vec<(u64, u64, u64)>;
pub(crate) type ViewsOf = fn(u64, u64, u64) -> Views;

/// Parts made per backing kept for reuse; the oldest are forgotten past this.
const KEEP_PER_BACKING: usize = 64;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PHYS_TRIM").is_ok_and(|v| matches!(v.trim(), "1" | "on")))
}

/// Gaps up to this many bytes between mapped ranges are imported too.
pub(crate) fn gap() -> u64 {
    static GAP: OnceLock<u64> = OnceLock::new();
    *GAP.get_or_init(|| std::env::var("VICTORY_PHYS_TRIM_GAP_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(8) << 20)
}

/// Parts of backings made so far, `(start, len)` in the backing: what a later window is looked up in.
static PARTS: Mutex<Option<HashMap<u64, Vec<(u64, u64)>>>> = Mutex::new(None);

static PLANS: AtomicU64 = AtomicU64::new(0);
static WHOLE: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static KEPT_STANDARD: AtomicU64 = AtomicU64::new(0);
static SAVED: AtomicU64 = AtomicU64::new(0);
static OVERLAP: AtomicU64 = AtomicU64::new(0);

pub(crate) fn fields() -> [(&'static str, u64); 7] {
    [
        ("trim_plans", PLANS.load(Relaxed)),
        ("trim_whole", WHOLE.load(Relaxed)),
        ("trim_parts_made", MADE.load(Relaxed)),
        ("trim_parts_reused", REUSED.load(Relaxed)),
        ("trim_kept_standard", KEPT_STANDARD.load(Relaxed)),
        ("trim_saved_bytes", SAVED.load(Relaxed)),
        ("trim_overlap_bytes", OVERLAP.load(Relaxed)),
    ]
}

/// The mapped byte ranges of `[lo, hi)` of a backing from its views, sorted, with ranges at most `gap`
/// apart joined.
pub(crate) fn mapped_ranges(views: &[(u64, u64, u64)], lo: u64, hi: u64, gap: u64) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = views
        .iter()
        .filter_map(|&(_, len, off)| {
            let (a, b) = (off.max(lo), off.saturating_add(len).min(hi));
            (a < b).then_some((a, b))
        })
        .collect();
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, b) in spans {
        match out.last_mut() {
            Some(last) if a <= last.1.saturating_add(gap) => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The range of `ranges` holding `need`, rounded outward to `quantum` (a multiple of the import
/// alignment: a growing run then re-imports once per quantum, not once per page) and cut to `[lo, hi)`.
pub(crate) fn hull(ranges: &[(u64, u64)], need: (u64, u64), lo: u64, hi: u64, quantum: u64) -> Option<(u64, u64)> {
    let &(a, b) = ranges.iter().find(|r| r.0 <= need.0 && need.1 <= r.1)?;
    let start = (a / quantum * quantum).max(lo);
    let end = b.next_multiple_of(quantum).min(hi);
    (start <= need.0 && need.1 <= end && start < end).then_some((start, end))
}

/// The plan over the part that serves `plan`'s window, `None` = keep the standard plan.
/// `align` is the import alignment (a power of two).
pub(crate) fn apply(run: &PhysRun, plan: &Plan, align: u64) -> Option<Plan> {
    if !enabled() {
        return None;
    }
    plan_with(run, plan, align, BACKING_VIEWS.get().copied(), gap())
}

pub(crate) fn plan_with(run: &PhysRun, plan: &Plan, align: u64, views_of: Option<ViewsOf>, gap: u64) -> Option<Plan> {
    let need = (plan.start + plan.into, plan.start + plan.into + (plan.va_hi - plan.va_lo));
    PLANS.fetch_add(1, Relaxed);
    let part = |s: u64, l: u64| -> Option<Plan> {
        // A chunk id packs `start / align` and `len / align` (17 bits).
        if l / align >= 1 << 17 || s / align >= 1 << 45 || plan.va_lo < need.0 - s {
            return None;
        }
        Some(Plan { chunk: clipped_id(s, l, align), start: s, len: l, va_lo: plan.va_lo, va_hi: plan.va_hi, into: need.0 - s })
    };
    // A live part that holds the window serves it, the smallest first.
    let covering = PARTS
        .lock()
        .as_ref()
        .and_then(|m| m.get(&run.backing))
        .and_then(|v| v.iter().filter(|p| p.0 <= need.0 && need.1 <= p.0 + p.1).min_by_key(|p| p.1).copied());
    if let Some((s, l)) = covering {
        if let Some(p) = part(s, l) {
            REUSED.fetch_add(1, Relaxed);
            return Some(p);
        }
    }
    let Some(views_of) = views_of else {
        KEPT_STANDARD.fetch_add(1, Relaxed);
        return None;
    };
    let views = views_of(run.backing, plan.start, plan.len);
    let ranges = mapped_ranges(&views, plan.start, plan.start + plan.len, gap);
    let quantum = gap.next_multiple_of(align).max(align);
    let Some((s, e)) = hull(&ranges, need, plan.start, plan.start + plan.len, quantum) else {
        KEPT_STANDARD.fetch_add(1, Relaxed);
        return None;
    };
    if (s, e - s) == (plan.start, plan.len) {
        WHOLE.fetch_add(1, Relaxed);
        return None;
    }
    let made = part(s, e - s).or_else(|| {
        KEPT_STANDARD.fetch_add(1, Relaxed);
        None
    })?;
    let mut all = PARTS.lock();
    let list = all.get_or_insert_with(HashMap::new).entry(run.backing).or_default();
    if !list.contains(&(s, e - s)) {
        OVERLAP.fetch_add(list.iter().map(|p| overlap(*p, (s, e - s))).sum(), Relaxed);
        list.push((s, e - s));
        if list.len() > KEEP_PER_BACKING {
            list.remove(0);
        }
        MADE.fetch_add(1, Relaxed);
        SAVED.fetch_add(plan.len - (e - s), Relaxed);
    }
    Some(made)
}

fn overlap(a: (u64, u64), b: (u64, u64)) -> u64 {
    (a.0 + a.1).min(b.0 + b.1).saturating_sub(a.0.max(b.0))
}

/// Whether a part inside standard chunk `chunk` (`size` bytes each) of `backing` is imported and alive,
/// asked by the VRAM pool (a VRAM copy of pages a live host import already pins holds them twice).
pub(crate) fn host_part_in(backing: u64, chunk: u64, size: u64, align: u64, ready: &dyn Fn(u64) -> bool) -> bool {
    let (lo, hi) = (chunk.saturating_mul(size), chunk.saturating_add(1).saturating_mul(size));
    PARTS
        .lock()
        .as_ref()
        .and_then(|m| m.get(&backing))
        .is_some_and(|v| v.iter().any(|&(s, l)| s < hi && lo < s + l && ready(clipped_id(s, l, align))))
}

#[cfg(test)]
pub(crate) fn reset() {
    *PARTS.lock() = None;
}

#[cfg(test)]
mod tests;
