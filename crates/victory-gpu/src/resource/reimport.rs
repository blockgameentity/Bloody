//! Why host-pointer imports pin the same pages again, and the plans that cut it
//! (`import.reimport.*`, `import.cause.*`; `docs/status/reimports-2026-12-20.md`).
//!
//! w216: `import.phase.bytes` 13.1 GB of which `reimported_bytes` 8.7 GB (two thirds) lay over ranges another
//! import already held, 62 imports of 32 MiB or more carrying 7.4 GB. A `VK_EXT_external_memory_host` import cannot be
//! extended or sliced: a bigger range is a new `vkAllocateMemory` that pins every page again (1.7 us a page, under
//! `mmap_lock`), and the import it covers is displaced. So the cuts are: make fewer, bigger-in-one-step imports
//! (**growth headroom**), never swallow imports that are not the reason for the new one (**chunk clip**), and keep the
//! unremapped rest of an import alive when a remap cuts a hole in it (**partial retire**, `resource.rs`).
//!
//! # Accounting (always on, one atomic add per import)
//! Every import has a [`Cause`]; its buffer handle is tagged with it, so a later import that lies over it
//! can say what it displaced: `import.reimport.<new>.<old>.bytes` (+ `.count`), `import.cause.<new>.{count,bytes}`,
//! `import.reimport.after_retire_bytes` (the overlap lay over a range a remap had retired shortly before: pages that
//! came back), `import.retire.{calls,whole_bytes,hole_bytes}` (what remaps retired against what they changed).
//!
//! # Switches (each `=0` = old behaviour; none is keyed, no warm)
//! - `VICTORY_IMPORT_GROW` (on): an import that extends an existing one is made `existing size` longer again (at most
//!   `VICTORY_IMPORT_GROW_MAX_MIB`, 64), so a buffer read further each frame is imported O(log n) times, not once per
//!   step. Never past the readable run, never over another import, and the live bytes of grown imports are bounded
//!   (`VICTORY_IMPORT_GROW_LIVE_MIB`, 2048; `import.grow.skipped_cap`).
//! - `VICTORY_IMPORT_CLIP` (on): a 64 MiB chunk over live imports is cut to the gap around the address when pinning
//!   those imports again (1.7 us a page) costs more than the other gaps' own imports would (`VICTORY_IMPORT_CLIP_FIXED_US`,
//!   1400, the fixed cost of one `vkAllocateMemory`; `import.clip.*`).
//! - `VICTORY_IMPORT_PARTIAL_RETIRE` (**off**, `=1`): a remap retires only the remapped window of an import.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Why an import was made, and what an import is remembered as when a later one covers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Cause {
    /// `import_at`: the 64 MiB chunk around an address nothing covered.
    Chunk = 0,
    /// `import_span`: a view that no import touched.
    SpanNew = 1,
    /// `import_span`: a view that runs past the end of the import under its address.
    SpanGrow = 2,
    /// `import_span`: no import under the address, but the view overlaps held ranges that were swallowed.
    SpanUnion = 3,
    /// `stamp_fill`: a cut view rounded out to a grid cell.
    Fill = 4,
    /// Anything else (a chunk window, a mirror, a replay's import): only ever an *old* kind.
    Other = 5,
}

const N: usize = 6;
const NAMES: [&str; N] = ["chunk", "span_new", "span_grow", "span_union", "fill", "other"];

static MADE: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static MADE_BYTES: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// `[new][old]`: bytes of a new import of cause `new` lying over an import tagged `old`, and how many imports.
static OVER_BYTES: [[AtomicU64; N]; N] = [const { [const { AtomicU64::new(0) }; N] }; N];
static OVER_COUNT: [[AtomicU64; N]; N] = [const { [const { AtomicU64::new(0) }; N] }; N];
static AFTER_RETIRE: AtomicU64 = AtomicU64::new(0);
static RETIRE_CALLS: AtomicU64 = AtomicU64::new(0);
static RETIRE_WHOLE: AtomicU64 = AtomicU64::new(0);
static RETIRE_HOLE: AtomicU64 = AtomicU64::new(0);
static GROWN: AtomicU64 = AtomicU64::new(0);
static GROWN_BYTES: AtomicU64 = AtomicU64::new(0);
static GROW_SKIP_CAP: AtomicU64 = AtomicU64::new(0);
static GROW_SKIP_ROOM: AtomicU64 = AtomicU64::new(0);
/// `skipped_room` by the limit that left no headroom: `[run_end, next_import, span_limit, headroom]`.
static GROW_SKIP_BY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static CLIPPED: AtomicU64 = AtomicU64::new(0);
static CLIP_SAVED: AtomicU64 = AtomicU64::new(0);
static PARTIAL: AtomicU64 = AtomicU64::new(0);
static PARTIAL_KEPT: AtomicU64 = AtomicU64::new(0);

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => v.trim() != "0" && (default || v.trim() == "1"),
        Err(_) => default,
    }
}

pub(super) fn grow_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_IMPORT_GROW", true))
}

pub(super) fn clip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_IMPORT_CLIP", true))
}

pub(super) fn partial_retire_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_IMPORT_PARTIAL_RETIRE", false))
}

fn grow_max() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("VICTORY_IMPORT_GROW_MAX_MIB", 64) << 20)
}

fn grow_live_cap() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("VICTORY_IMPORT_GROW_LIVE_MIB", 2048) << 20)
}

fn clip_fixed_us() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("VICTORY_IMPORT_CLIP_FIXED_US", 1400))
}

fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (i, name) in NAMES.iter().enumerate() {
        let (made, bytes) = (MADE[i].load(Relaxed), MADE_BYTES[i].load(Relaxed));
        if made > 0 {
            out.push((format!("import.cause.{name}.count"), made));
            out.push((format!("import.cause.{name}.bytes"), bytes));
        }
        for (j, old) in NAMES.iter().enumerate() {
            let (b, c) = (OVER_BYTES[i][j].load(Relaxed), OVER_COUNT[i][j].load(Relaxed));
            if c > 0 {
                out.push((format!("import.reimport.{name}.{old}.bytes"), b));
                out.push((format!("import.reimport.{name}.{old}.count"), c));
            }
        }
    }
    for (n, v) in [
        ("import.reimport.after_retire_bytes", &AFTER_RETIRE),
        ("import.retire.calls", &RETIRE_CALLS),
        ("import.retire.whole_bytes", &RETIRE_WHOLE),
        ("import.retire.hole_bytes", &RETIRE_HOLE),
        ("import.grow.made", &GROWN),
        ("import.grow.headroom_bytes", &GROWN_BYTES),
        ("import.grow.skipped_cap", &GROW_SKIP_CAP),
        ("import.grow.skipped_room", &GROW_SKIP_ROOM),
        ("import.grow.skipped_room.run_end", &GROW_SKIP_BY[0]),
        ("import.grow.skipped_room.next_import", &GROW_SKIP_BY[1]),
        ("import.grow.skipped_room.span_limit", &GROW_SKIP_BY[2]),
        ("import.grow.skipped_room.headroom", &GROW_SKIP_BY[3]),
        ("import.clip.clipped", &CLIPPED),
        ("import.clip.saved_bytes", &CLIP_SAVED),
        ("import.partial_retire.windows", &PARTIAL),
        ("import.partial_retire.kept_bytes", &PARTIAL_KEPT),
    ] {
        out.push((n.to_string(), v.load(Relaxed)));
    }
}

/// Buffer handle -> what made it. A recycled handle is overwritten by its next import.
static TAGS: parking_lot::Mutex<Option<HashMap<u64, Cause>>> = parking_lot::Mutex::new(None);

/// Recently retired title ranges `(start, end)`, oldest first (bounded): pages a remap changed.
static RETIRED: parking_lot::Mutex<VecDeque<(u64, u64)>> = parking_lot::Mutex::new(VecDeque::new());
const RETIRED_MAX: usize = 4096;

/// The driver's pin of a host-pointer import: 1.7 us a 4 KiB page (w215: 11.0 s over 6.35 M pages).
const PIN_US_PER_MIB: u64 = 435;

/// A remap retired `start..end` (the whole import range) of which `hole` bytes were the remapped window.
pub(super) fn retired(start: u64, end: u64, hole: u64) {
    register();
    RETIRE_WHOLE.fetch_add(end.saturating_sub(start), Relaxed);
    RETIRE_HOLE.fetch_add(hole, Relaxed);
    RETIRE_CALLS.fetch_add(1, Relaxed);
    let mut q = RETIRED.lock();
    if q.len() >= RETIRED_MAX {
        q.pop_front();
    }
    q.push_back((start, end));
}

/// Bytes of `base..end` lying over a recently retired range; the entries it touches are consumed.
fn take_retired_overlap(base: u64, end: u64) -> u64 {
    let mut q = RETIRED.lock();
    let mut sum = 0;
    q.retain(|&(s, e)| {
        let (a, b) = (s.max(base), e.min(end));
        if a < b {
            sum += b - a;
            false
        } else {
            true
        }
    });
    sum
}

/// The old kinds an import of `cause` at `base..end` lies over: `(old buffer, overlapped bytes)` per overlapped range.
pub(super) fn made(cause: Cause, base: u64, end: u64, buffer: u64, over: &[(u64, u64)]) {
    register();
    let i = cause as usize;
    MADE[i].fetch_add(1, Relaxed);
    MADE_BYTES[i].fetch_add(end.saturating_sub(base), Relaxed);
    let mut tags = TAGS.lock();
    let map = tags.get_or_insert_with(Default::default);
    let mut seen: [bool; N] = [false; N];
    for &(old, bytes) in over {
        let kind = map.get(&old).copied().unwrap_or(Cause::Other) as usize;
        OVER_BYTES[i][kind].fetch_add(bytes, Relaxed);
        if !std::mem::replace(&mut seen[kind], true) {
            OVER_COUNT[i][kind].fetch_add(1, Relaxed);
        }
    }
    map.insert(buffer, cause);
    drop(tags);
    if !over.is_empty() {
        AFTER_RETIRE.fetch_add(take_retired_overlap(base, end), Relaxed);
    }
}

/// Drops retired buffer handles that no live range names anymore so `TAGS` stays bounded.
pub(super) fn forget_buffers(buffers: &[u64]) {
    if buffers.is_empty() {
        return;
    }
    let mut tags = TAGS.lock();
    if let Some(map) = tags.as_mut() {
        for b in buffers {
            map.remove(b);
        }
    }
}

/// Imports made over growth headroom, live as `(base, end)`: bounded by [`grow_live_cap`].
static GROWN_LIVE: parking_lot::Mutex<BTreeMap<u64, u64>> = parking_lot::Mutex::new(BTreeMap::new());

pub(super) fn note_grown(base: u64, end: u64, headroom: u64) {
    GROWN.fetch_add(1, Relaxed);
    GROWN_BYTES.fetch_add(headroom, Relaxed);
    GROWN_LIVE.lock().insert(base, end);
}

/// Live bytes of grown imports, after dropping those `still(base, end)` no longer holds.
pub(super) fn grown_live(still: impl Fn(u64, u64) -> bool) -> u64 {
    let mut m = GROWN_LIVE.lock();
    m.retain(|&b, &mut e| still(b, e));
    m.iter().map(|(b, e)| e - b).sum()
}

/// Pure: where an import that extends `existing = (start, end)` to `target_end` should end.
///
/// `avail_end` is the end of the readable run (page-aligned), `next_start` the start of the first other import after
/// `existing`'s end (`u64::MAX`: none), `max_span` the largest import, `max_extra` the most headroom, `live` the live bytes
/// of grown imports and `live_cap` their bound. The headroom is the existing import's own length (doubling), so a buffer
/// read a little further every step is imported O(log n) times instead of once per step.
pub(super) struct Grow {
    pub existing: (u64, u64),
    pub target_end: u64,
    pub avail_end: u64,
    pub next_start: u64,
    pub max_span: u64,
    pub max_extra: u64,
    pub live: u64,
    pub live_cap: u64,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Grown {
    /// The end to import to (`>= target_end`), with the headroom beyond `target_end`.
    To(u64),
    NoRoom,
    OverCap,
}

/// Pure: which limit left no room for headroom beyond `target_end` (index into `GROW_SKIP_BY`): the end of the readable run,
/// the next import, the span limit, or the headroom cap itself (the existing import is too short to double past the view).
pub(super) fn binding_limit(g: &Grow) -> usize {
    let (es, ee) = g.existing;
    let extra = (ee - es.min(ee)).min(g.max_extra);
    let own = ee.saturating_add(extra);
    let span = es.saturating_add(g.max_span);
    let m = g.avail_end.min(g.next_start).min(span).min(own);
    if m == g.avail_end {
        0
    } else if m == g.next_start {
        1
    } else if m == span {
        2
    } else {
        3
    }
}

pub(super) fn grow_end(g: &Grow) -> Grown {
    let (es, ee) = g.existing;
    let want = g.target_end;
    if ee >= want || ee <= es {
        return Grown::NoRoom;
    }
    let extra = (ee - es).min(g.max_extra);
    // Up to the readable run, the next import and the span limit; never below what the view needs.
    let limit = g.avail_end.min(g.next_start).min(es.saturating_add(g.max_span));
    let desired = ee.saturating_add(extra).min(limit) & !4095;
    if desired <= want {
        return Grown::NoRoom;
    }
    if g.live.saturating_add(desired - es) > g.live_cap {
        return Grown::OverCap;
    }
    Grown::To(desired)
}

/// Grows `target_end` of an import that extends `existing`, counting why not.
pub(super) fn grow(address: u64, existing: Option<(u64, u64)>, target_end: u64, avail_end: u64) -> u64 {
    if !grow_on() {
        return target_end;
    }
    let Some((es, ee)) = existing else { return target_end };
    register();
    let next_limit = ee.saturating_add(grow_max().saturating_mul(2));
    let (next_start, live) = super::with_imports(|imports| {
        let next_start = imports
            .overlapping(&(ee..next_limit.max(ee + 1)))
            .map(|(r, _)| r.start.max(ee))
            .min()
            .unwrap_or(u64::MAX);
        let live = grown_live(|b, e| imports.get_key_value(&b).is_some_and(|(r, _)| r.start == b && r.end == e));
        (next_start, live)
    });
    let _ = address;
    let plan = Grow {
        existing: (es, ee),
        target_end,
        avail_end,
        next_start,
        max_span: 512 << 20,
        max_extra: grow_max(),
        live,
        live_cap: grow_live_cap(),
    };
    match grow_end(&plan) {
        Grown::To(end) => end,
        Grown::NoRoom => {
            GROW_SKIP_ROOM.fetch_add(1, Relaxed);
            GROW_SKIP_BY[binding_limit(&plan)].fetch_add(1, Relaxed);
            target_end
        }
        Grown::OverCap => {
            GROW_SKIP_CAP.fetch_add(1, Relaxed);
            target_end
        }
    }
}

/// Pure: a 64 MiB chunk `base..end` around `address`, of which `overlaps` (sorted, as `overlapping` gives them) are already
/// imported. Importing the chunk whole pins those imports again (`PIN_US_PER_MIB`); importing the gap around `address`
/// instead leaves every other gap of the chunk to an import of its own later (`fixed_us` each, the cost of one
/// `vkAllocateMemory` whatever its size). The gap is imported when the first costs more than the second (a chunk
/// pessimistically assumed to need all its gaps: dense swiss-cheese chunks stay whole). `None`: import the chunk whole.
pub(super) fn clip_chunk(
    base: u64,
    end: u64,
    address: u64,
    overlaps: &[(u64, u64)],
    fixed_us: u64,
    min_gap: u64,
) -> Option<(u64, u64)> {
    let over: u64 = overlaps.iter().map(|&(a, b)| b.min(end).saturating_sub(a.max(base))).sum();
    if over == 0 {
        return None;
    }
    let gaps = super::overlay::uncovered(overlaps.iter().map(|&(a, b)| a..b), base, end).len() as u64;
    let saved_us = over / (1 << 20) * PIN_US_PER_MIB;
    if saved_us <= gaps.saturating_sub(1) * fixed_us {
        return None;
    }
    // The gap around `address`: from the end of the last import before it to the start of the first after it.
    let (mut lo, mut hi) = (base, end);
    for &(a, b) in overlaps {
        if b <= address {
            lo = lo.max(b);
        } else if a > address {
            hi = hi.min(a);
            break;
        }
    }
    let (lo, hi) = (lo & !4095, hi & !4095);
    (lo < hi && lo <= address && address < hi && hi - lo >= min_gap).then_some((lo, hi))
}

/// [`clip_chunk`] with the live tables and switches; the span to import.
pub(super) fn clip(base: u64, end: u64, address: u64) -> (u64, u64) {
    if !clip_on() {
        return (base, end);
    }
    let overlaps = super::imported_overlaps(base, end);
    match clip_chunk(base, end, address, &overlaps, clip_fixed_us(), 256 << 10) {
        Some((lo, hi)) => {
            register();
            CLIPPED.fetch_add(1, Relaxed);
            let over: u64 = overlaps.iter().map(|&(a, b)| b.min(end).saturating_sub(a.max(base))).sum();
            // Bytes of imports not pinned again, against what the clipped import covers of them.
            let clipped_over: u64 = overlaps.iter().map(|&(a, b)| b.min(hi).saturating_sub(a.max(lo))).sum();
            CLIP_SAVED.fetch_add(over.saturating_sub(clipped_over), Relaxed);
            (lo, hi)
        }
        None => (base, end),
    }
}

pub(super) fn count_partial(kept: u64) {
    register();
    PARTIAL.fetch_add(1, Relaxed);
    PARTIAL_KEPT.fetch_add(kept, Relaxed);
}

#[cfg(test)]
#[path = "reimport_tests.rs"]
mod tests;
