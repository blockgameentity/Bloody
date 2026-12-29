//! `VICTORY_SHARED_COUNTERS` (default on, `=0` = the one counter of `raybin.rs`): every small counter the title's
//! compute programs add to is served from VRAM.
//!
//! **The price (gate G27, RTX 4090).** One `buffer_atomic_add` a workgroup on a counter in system memory costs 28 ns, one
//! after the other, whatever the counter (53 us for 2,560 groups, 402 for 14,400, 1,675 for 57,600); in video memory the
//! same dispatches take 3, 9 and 31 us. The counters stayed in system memory because their 64 KiB page also holds
//! indirect arguments (`vram_tiles_args.rs`): w276 logs 52, 64, 88, 4, 128 and 80 bytes, all
//! `host.not_promoted ... reason=indirect_args`. `CS_MaterialTilesInitial`, 14,400 groups with one add each, went from
//! 191 us (w47) to 590 (w220..w276): 399 us, the gate's figure. 91 programs of a frame add to such counters, 9.7 ms.
//!
//! **What this adds to the small shadows of `vram_shadow.rs`** (their coherence rules are unchanged): the programs
//! below propose every range of 4 bytes to 1 KiB they write; ten programs also their 16..256 KiB ranges (as trapped
//! "medium" shadows). A list recorded before a counter moved holds the old address: `stamp_trace` puts the new one in
//! when the list is issued, for every table of a dispatch or a draw that names a watched range. It looks at tables only while a counter may
//! move ([`armed`]): from its first sighting (at least `_DELAY_MS` before the move) until [`AFTER_MS`] after it, so a
//! settled scene pays one load of a word a dispatch.
//!
//! **What the trace loses** ([`lost`]) makes the lists recorded so far as good as not looked at: the ranges concerned wait
//! [`LOOK_MS`] again. From [`begin`] until [`AFTER_MS`] after a move the trace drops nothing.
//!
//! **Not covered**, as for tiles and large shadows: a root pointer (`vram_shadow.trace.raw_root`), a bindless heap record
//! recorded before the move and issued after it name the old copy once. Indirect arguments are repaired by `args.rs`.
//!
//! Counters `vram_shadow.shared.{sighted,watched,evicted,early,lost,put_off,armed}` (`early` = a move put off, once a tick, because its lists had
//! not been looked at; `put_off` = those of them that only a loss put off; `lost` = losses told).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, OnceLock};

use arc_swap::ArcSwap;
use parking_lot::Mutex;

/// The compute programs of w276's frames that have a buffer atomic (console code), by hash prefix, sorted.
pub(super) const KERNELS: &str = "\
     01de77a8,05a5cd9c,0c9f3d9e,0dcec482,0dd93c5a,0ec65b01,0f82c700,10c8e11b,12349d67,1436802b,151fe94a,19010d6e,199d6777,\
     19f092b5,1cb2c442,20319d6f,23423dfb,2bca053e,2f302729,30de849c,394150c6,3971f541,3ae8718a,3d66a6f4,3e239f11,3f197610,\
     3f37ec3d,3f425c44,4641096a,4f426e1f,50a0587a,525ed3d4,52ca6a87,53295aef,5c2aea34,5c96e78c,5ead1561,6397c5b9,667cc1a5,\
     682e3ecc,68fd7d30,6e91a64c,7428c920,78fea531,7a724c7f,7b819595,7de70a3e,81f80da3,8301c3da,88b0aa88,88fdebee,8bc3d516,\
     8ec5cd4c,92747d83,92ceac99,935274b5,947e0722,9c6a0916,9ca8a3e7,9cf2499b,9ff509f9,a638b583,ac4497d1,b2c93c42,b45e2f7f,\
     b6242075,b8eb4c35,ba9a2f0c,bc21738c,be6a7e38,c174a0d8,c4ffafd0,c92ddcce,ca099b3f,caf49d50,ce0eee49,d0719b77,d523a49e,\
     d7afc2a7,d90c6caa,d9653f9c,db0805b2,e72257ea,ebd0f308,ec3e6dbf,ee0e9720,f154ff53,f2c83cc9,f5ee6f5f,f8e9acf4,fc788baf";
/// Programs whose 16..256 KiB atomic targets are worth a trapped shadow too (w276: `host.cooling`, one dispatch a frame,
/// 65,540 to 233,280 bytes; `fc788baf` six a frame); the meshlet culling programs `05a5cd9c`, `4641096a`, `6336e4df` and `0e1636ad`, which write their lists of 32 to 125 KiB
/// beside indirect arguments (w305 against w303 and w304: `6336e4df` 278 us a frame, was 419 and 468, `05a5cd9c` 97, was 211 and 152);
/// and three writers of ranges the steady shadows had (result-265): `d0719b77` (117,760 bytes, read by `CS_SSSPrefilterHalf`), `b6242075` (65,540,
/// shader bins) and `6e91a64c` (65,280, ray coordinates).
const MEDIUM_KERNELS: &str = "05a5cd9c,0e1636ad,19f092b5,3ae8718a,3f425c44,4641096a,4f426e1f,6336e4df,6e91a64c,7de70a3e,b6242075,d0719b77,fc788baf";

/// The programs of `wide.rs` with the KiB of their longest small range: ranges written and read by the GPU alone, none of them ever
/// sent home by the CPU in w308, w309, w313, w314 or w323 (result-265.md has the bytes, readers and ms of each).
///
/// `CS_ResetShadowMaskScreenBounds` clears the 3,072 bytes of light bounds every frame. The light proxies add to them from the
/// pixel stage, which proposes nothing itself: two atomics a tile and light in system memory were 0.7 to 1.5 ms a frame (w303, w324,
/// w325), 0.1 to 0.3 in the runs that had them in video memory (w308..w313). `1436802b` UpdateVirtualTable (4 to 16 KiB tables of the probe cache),
/// `40c2f696` ClearShaderBins (11.5 KiB bin offsets), `d887f49d` FogVolumeMixer (2,560 bytes read per step by the sky and fog marches), `e6885664`
/// and `f2a28c4c` (28,800 and 14,400 bytes of the screen probe filters), `edf7426a` ClearRayBins (1,920).
pub(super) const WIDE_KERNELS: &str = "1436802b:16,40c2f696:12,d840c795:4,d887f49d:4,e6885664:32,edf7426a:2,f2a28c4c:16";

/// The longest range that is watched (a medium one is under the large minimum, 256 KiB).
pub(crate) const LONGEST: u64 = 256 << 10;

/// How long after a move lists recorded before it may still be issued.
const AFTER_MS: u64 = 2_000;
/// Watched ranges kept; a title has tens.
const WATCH_MOST: usize = 512;
/// How long lists must have been looked at before a range moves: longer than a list waits between its recording and its issue.
const LOOK_MS: u64 = 1_000;

/// Whether the preset applies.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHARED_COUNTERS").is_none_or(|v| v != "0") && super::raybin::enabled())
}

/// Whether a range with trapped pages of `len` bytes moves as a small one does: watched, and only while its lists can be repaired
/// (`VICTORY_SHADOW_MEDIUM_WATCH`, default on, `=0` = moved at once). Without it a list on its way wrote the poisoned edges and the open or trapped
/// pages behind the shadow: w309, w314 and w323 sent `0x737d2838a0+28800` home for that and banned it.
pub(crate) fn watches_medium(len: u64) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    len < LONGEST && enabled() && *ON.get_or_init(|| std::env::var("VICTORY_SHADOW_MEDIUM_WATCH").map_or(true, |v| v.trim() != "0"))
}

/// The preset's value of `name` (an explicit variable wins, `raybin::var`).
pub(super) fn preset(name: &str) -> Option<&'static str> {
    Some(match name {
        "VICTORY_VRAM_SHADOW_SMALL" => "1",
        "VICTORY_VRAM_SHADOW_SMALL_MIN" => "4",
        "VICTORY_VRAM_SHADOW_SMALL_MAX_KIB" => "1",
        "VICTORY_VRAM_SHADOW_SMALL_KERNELS" => KERNELS,
        "VICTORY_VRAM_SHADOW_SMALL_REFRESH" => "1",
        "VICTORY_VRAM_SHADOW_SMALL_CAP" => "192",
        "VICTORY_VRAM_SHADOW_MEDIUM" => "1",
        "VICTORY_VRAM_SHADOW_MEDIUM_KERNELS" => MEDIUM_KERNELS,
        "VICTORY_VRAM_SHADOW_WIDE_KERNELS" => WIDE_KERNELS,
        "VICTORY_VRAM_SHADOW_WIDE_MAX_KIB" => "4",
        "VICTORY_REPAIR_SMALL_STAMP" => "1",
        "VICTORY_REPAIR_SMALL_BYTES" => "watched",
        "VICTORY_REPAIR_SMALL_KERNELS" => "*",
        _ => return None,
    })
}

static UNTIL: AtomicU64 = AtomicU64::new(0);
/// Since when it has been armed without a break (`WRITE` held to change it).
static SINCE: AtomicU64 = AtomicU64::new(0);
static SIGHTED: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static EARLY: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);
static PUT_OFF: AtomicU64 = AtomicU64::new(0);
/// When the trace last lost samples of any range (ms).
static LOST_ALL: AtomicU64 = AtomicU64::new(0);
/// A move is under way ([`Moving`]; the shadow worker makes one at a time), and until when (ms) the last one's lists may still be issued.
static MOVING: AtomicBool = AtomicBool::new(false);
static HELD_UNTIL: AtomicU64 = AtomicU64::new(0);
/// Every range proposed as a small shadow, sorted by start. A range may move again, so one goes only for want of room ([`insert`]).
static WATCH: LazyLock<ArcSwap<Watch>> = LazyLock::new(Default::default);
static WRITE: Mutex<()> = Mutex::new(());
/// Large ranges watched at once (`large_move.rs`); those over it wait for a later tick.
const LARGE_MOST: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Watched {
    start: u64,
    end: u64,
    /// When it was first watched, and proposed last (ms).
    since: u64,
    last: u64,
    /// When the trace last lost a sample of it (ms; 0 = never).
    lost: u64,
}

/// Bits of [`Watch::pages`].
const PAGE_BITS: usize = 1 << 14;

/// The watched ranges, as the recording threads ask for them: once a slot of every table while armed.
#[derive(Default)]
pub(crate) struct Watch {
    ranges: Vec<Watched>,
    /// Those of [`LONGEST`] and more that are about to move or just did, sorted by start, and the longest one.
    large: Vec<Watched>,
    large_most: u64,
    /// A bit for every 64 KiB page (folded) that holds bytes of a range: nearly every view is told apart by this alone. Empty: no range.
    pages: Vec<u64>,
    /// A hash of the ranges' bounds: two watches with the same one hold the same views.
    names: u64,
}

fn page_bit(page: u64) -> (usize, u64) {
    let i = (page.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - PAGE_BITS.ilog2())) as usize;
    (i / 64, 1 << (i % 64))
}

impl Watch {
    fn of(ranges: Vec<Watched>, large: Vec<Watched>) -> Watch {
        let mut pages = vec![0; PAGE_BITS / 64];
        for page in ranges.iter().flat_map(|r| r.start >> 16..=r.end.saturating_sub(1).max(r.start) >> 16) {
            let (word, bit) = page_bit(page);
            pages[word] |= bit;
        }
        let names = ranges.iter().chain(&large).fold(ranges.len() as u64, |h, r| {
            [r.start, r.end].iter().fold(h, |h, v| (h.rotate_left(23) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        });
        let large_most = large.iter().map(|r| r.end - r.start).max().unwrap_or(0);
        Watch { ranges, large, large_most, pages, names }
    }

    pub(crate) fn names(&self) -> u64 {
        self.names
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty() && self.large.is_empty()
    }

    /// Whether `[start, start + len)` lies in a watched range.
    #[inline]
    pub(crate) fn holds(&self, start: u64, len: u64) -> bool {
        let (word, bit) = page_bit(start >> 16);
        self.pages.get(word).is_some_and(|w| w & bit != 0) && contains(&self.ranges, LONGEST, start, start.saturating_add(len)) || self.holds_large(start, len)
    }

    /// Whether it lies in a watched large range.
    #[inline]
    pub(crate) fn holds_large(&self, start: u64, len: u64) -> bool {
        !self.large.is_empty() && contains(&self.large, self.large_most, start, start.saturating_add(len))
    }

    /// The longest view that can lie in a watched range.
    pub(crate) fn most(&self) -> u64 {
        self.large_most.max(LONGEST)
    }
}

/// The ranges watched now.
pub(crate) fn watching() -> arc_swap::Guard<std::sync::Arc<Watch>> {
    WATCH.load()
}

/// `WRITE` is held.
fn arm(now: u64, ms: u64) {
    if UNTIL.load(Relaxed) <= now {
        SINCE.store(now, Relaxed);
    }
    UNTIL.fetch_max(now.saturating_add(ms).max(1), Relaxed);
}

/// Whether a counter may move soon or moved just now: the tables recorded now are looked at.
#[inline]
pub(crate) fn armed() -> bool {
    let until = UNTIL.load(Relaxed);
    until != 0 && super::bans::now_ms() < until || MOVING.load(Relaxed)
}

/// Whether a list on its way may still need a repair for a move that was let go ahead: the trace drops nothing now.
pub(crate) fn held() -> bool {
    MOVING.load(Relaxed) || super::bans::now_ms() < HELD_UNTIL.load(Relaxed)
}

/// `all` with `[start, end)` proposed at `now`. A full table gives up its oldest quarter, but no range that is `served` by a shadow or
/// was proposed within `keep_ms`; `None`: no room even so. (Until w304 a full table took nothing more: the title's arena
/// ranges, at new addresses all the time, filled it within a minute, and no counter seen later could move.)
fn insert(all: &[Watched], start: u64, end: u64, now: u64, keep_ms: u64, served: impl Fn(u64, u64) -> bool) -> Option<Vec<Watched>> {
    let mut v = all.to_vec();
    if let Some(w) = v.iter_mut().find(|w| (w.start, w.end) == (start, end)) {
        w.last = now;
        return Some(v);
    }
    let cap = super::knobs::promote_v4::watch_most(WATCH_MOST);
    if v.len() >= cap {
        let mut old: Vec<(u64, u64, u64)> =
            v.iter().filter(|w| w.last.saturating_add(keep_ms) < now && !served(w.start, w.end - w.start)).map(|w| (w.last, w.start, w.end)).collect();
        old.sort_unstable();
        old.truncate(cap / 4);
        v.retain(|w| !old.contains(&(w.last, w.start, w.end)));
        EVICTED.fetch_add(old.len() as u64, Relaxed);
        if v.len() >= cap {
            return None;
        }
    }
    let at = v.partition_point(|w| (w.start, w.end) < (start, end));
    v.insert(at, Watched { start, end, since: now, last: now, lost: 0 });
    super::knobs::promote_v4::note_watch_headroom_used(v.len(), WATCH_MOST);
    Some(v)
}

/// `longest`: no range of `all` is longer.
fn contains(all: &[Watched], longest: u64, start: u64, end: u64) -> bool {
    // only those that start within it before `start` can hold `start`.
    let lo = all.partition_point(|r| r.start + longest < start);
    all[lo..].iter().take_while(|r| r.start <= start).any(|r| end <= r.end)
}

/// Whether every list recorded in the last [`LOOK_MS`] was looked at for `[start, end)`, and whether it would be without the losses
/// (the range's own, and `lost_all`).
fn looked(all: &[Watched], start: u64, end: u64, armed_since: u64, lost_all: u64, now: u64) -> (bool, bool) {
    let Some(w) = all.iter().find(|w| (w.start, w.end) == (start, end)) else { return (false, false) };
    let since = w.since.max(armed_since);
    let ok = |from: u64| from.saturating_add(LOOK_MS) <= now;
    (ok(since.max(w.lost).max(lost_all)), ok(since))
}

/// `all` with a loss at `now` for every range that holds `[start, end)`; `None`: nothing to change.
fn with_loss(all: &[Watched], start: u64, end: u64, now: u64) -> Option<Vec<Watched>> {
    let hit = |w: &Watched| w.start <= start && end <= w.end && w.lost < now;
    all.iter().any(hit).then(|| all.iter().map(|w| if hit(w) { Watched { lost: now, ..*w } } else { *w }).collect())
}

/// A table slot stamped with an address of this view (`None`: of any range) is not in the trace: the lists recorded so far cannot
/// be repaired for it.
pub(crate) fn lost(view: Option<(u64, u64)>) {
    LOST.fetch_add(1, Relaxed);
    let _one = WRITE.lock();
    let now = super::bans::now_ms();
    match view {
        None => LOST_ALL.store(now, Relaxed),
        Some((start, len)) => {
            let (old, end) = (WATCH.load(), start.saturating_add(len));
            let (small, large) = (with_loss(&old.ranges, start, end, now), with_loss(&old.large, start, end, now));
            if small.is_some() || large.is_some() {
                WATCH.store(std::sync::Arc::new(Watch::of(small.unwrap_or_else(|| old.ranges.clone()), large.unwrap_or_else(|| old.large.clone()))));
            }
        }
    }
}

/// The move [`begin`] let go ahead: until it is dropped, and [`AFTER_MS`] longer, tables are looked at and the trace drops nothing.
pub(super) struct Moving(());

impl Drop for Moving {
    fn drop(&mut self) {
        moving();
        HELD_UNTIL.fetch_max(super::bans::now_ms().saturating_add(AFTER_MS), Relaxed);
        MOVING.store(false, Relaxed);
    }
}

/// Starts the move of a small range, unless a list on its way may name it unseen (`None`: ask again next tick). Asked right before the
/// move: other moves may have taken a second since [`may_move`].
pub(super) fn begin(start: u64, len: u64) -> Option<Moving> {
    crate::list::roots::stamp_trace::locked(|| {
        may_move(start, len).then(|| {
            if super::large_move::watches(len) {
                // Asked for now: the next range of the batch that enters the watch must not push this one out before its window is in.
                look_at_large(start, len);
            }
            MOVING.store(true, Relaxed);
            Moving(())
        })
    })
}

/// A move that goes ahead although its lists were not looked at (`large_move.rs`).
pub(super) fn begin_unseen() -> Moving {
    crate::list::roots::stamp_trace::locked(|| {
        // A pause in the look is known before `MOVING` hides it: the next range of the same batch asks (`may_move`).
        moving();
        MOVING.store(true, Relaxed);
    });
    Moving(())
}

/// Whether a move that [`begin`] let go is under way.
pub(super) fn is_moving() -> bool {
    MOVING.load(Relaxed)
}

/// The large range `[start, start + len)` is due to move, or just did: its lists are looked at from now on, for [`AFTER_MS`].
pub(super) fn look_at_large(start: u64, len: u64) {
    let _one = WRITE.lock();
    let now = super::bans::now_ms();
    let old = WATCH.load();
    if let Some(large) = with_large(&old.large, start, start + len, now) {
        WATCH.store(std::sync::Arc::new(Watch::of(old.ranges.clone(), large)));
    }
    arm(now, AFTER_MS);
}

/// Tests: when the large range was asked for last (ms).
#[cfg(test)]
pub(super) fn asked_last(start: u64, len: u64) -> Option<u64> {
    WATCH.load().large.iter().find(|w| (w.start, w.end) == (start, start + len)).map(|w| w.last)
}

/// `all` with `[start, end)` asked for at `now`, without those nobody asked for lately. `None`: no room.
fn with_large(all: &[Watched], start: u64, end: u64, now: u64) -> Option<Vec<Watched>> {
    let mut v: Vec<Watched> = all.iter().copied().filter(|w| (w.start, w.end) == (start, end) || w.last + 2 * AFTER_MS >= now).collect();
    if let Some(w) = v.iter_mut().find(|w| (w.start, w.end) == (start, end)) {
        w.last = now;
        return Some(v);
    }
    let cap = super::knobs::promote_v4::large_most(LARGE_MOST);
    if v.len() >= cap {
        return None;
    }
    let at = v.partition_point(|w| (w.start, w.end) < (start, end));
    v.insert(at, Watched { start, end, since: now, last: now, lost: 0 });
    super::knobs::promote_v4::note_large_watch_headroom_used(v.len(), LARGE_MOST);
    Some(v)
}

/// Whether the small range may move now: a list recorded before the move and issued after it can be repaired only if its tables were
/// looked at. w303: after a ban the counter of `151fe94a` moved back 0 ms into somebody else's watch, the lists on their way
/// added to the old copy, and it went home again, for the run: 2.5 ms a frame there and 1.2 in its two neighbours.
pub(crate) fn may_move(start: u64, len: u64) -> bool {
    let ready = armed() && crate::list::roots::stamp_trace::covers();
    let watch = WATCH.load();
    let all = if super::large_move::watches(len) { &watch.large } else { &watch.ranges };
    let (ok, but_for_losses) = looked(all, start, start + len, SINCE.load(Relaxed), LOST_ALL.load(Relaxed), super::bans::now_ms());
    EARLY.fetch_add(u64::from(!(ready && ok)), Relaxed);
    PUT_OFF.fetch_add(u64::from(ready && !ok && but_for_losses), Relaxed);
    ready && ok
}

/// `[start, start + len)` was proposed as a small shadow; it may be made once `delay_ms` have passed.
pub(crate) fn sighted(start: u64, len: u64, delay_ms: u64) {
    if !enabled() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
    SIGHTED.fetch_add(1, Relaxed);
    watch(start, len, delay_ms);
}

/// The range still waits for its move: it stays in the table (a full one gives up what was not proposed lately), and looked at.
pub(super) fn still_waiting(start: u64, len: u64) {
    if enabled() {
        watch(start, len, 0);
    }
}

fn watch(start: u64, len: u64, delay_ms: u64) {
    let _one = WRITE.lock();
    let now = super::bans::now_ms();
    let old = WATCH.load();
    if let Some(v) = insert(&old.ranges, start, start + len, now, super::delay_ms() + AFTER_MS, super::serves) {
        WATCH.store(std::sync::Arc::new(Watch::of(v, old.large.clone())));
    }
    // The watch is published first: a table recorded while armed is compared with it.
    arm(now, delay_ms + AFTER_MS);
}

/// A move happened (or is about to): the lists recorded so far are still to come.
pub(super) fn moving() {
    if enabled() {
        let _one = WRITE.lock();
        arm(super::bans::now_ms(), AFTER_MS);
    }
}

fn counts(out: &mut Vec<(String, u64)>) {
    crate::list::roots::stamp_trace::counts(out);
    for (n, v) in [("lost", LOST.load(Relaxed)), ("put_off", PUT_OFF.load(Relaxed)), ("sighted", SIGHTED.load(Relaxed)), ("watched", WATCH.load().ranges.len() as u64), ("evicted", EVICTED.load(Relaxed)), ("early", EARLY.load(Relaxed)), ("armed", u64::from(armed()))] {
        out.push((format!("vram_shadow.shared.{n}"), v));
    }
}

#[cfg(test)]
#[path = "tests_batch_repair.rs"]
mod tests_batch_repair;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lists_are_sorted_prefixes_and_hold_the_first_counter() {
        for list in [KERNELS, MEDIUM_KERNELS] {
            let v: Vec<&str> = list.split(',').collect();
            assert!(v.iter().all(|h| h.len() == 8 && h.bytes().all(|b| b.is_ascii_hexdigit())), "{list}");
            assert!(v.windows(2).all(|w| w[0] < w[1]));
        }
        assert!(KERNELS.contains(super::super::raybin::KERNEL));
    }

    #[test]
    fn a_view_is_watched_only_inside_a_range() {
        let mut all = Vec::new();
        for (s, e) in [(0x5000, 0x5058), (0x1000, 0x1400), (0x1010, 0x1014), (0x5058, 0x505c)] {
            all = insert(&all, s, e, 1, 0, |_, _| false).unwrap();
        }
        assert!(all.windows(2).all(|w| (w[0].start, w[0].end) < (w[1].start, w[1].end)));
        let again = insert(&all, 0x5000, 0x5058, 9, 0, |_, _| false).unwrap();
        assert_eq!(again.len(), all.len());
        assert_eq!(again.iter().find(|w| w.start == 0x5000).map(|w| (w.since, w.last)), Some((1, 9)));
        for (s, e, want) in [
            (0x5000, 0x5058, true),
            (0x5004, 0x5008, true),
            (0x5000, 0x505c, false),
            (0x5058, 0x505c, true),
            (0x13fc, 0x1400, true),
            (0x1020, 0x1030, true),
            (0x0ffc, 0x1004, false),
            (0x1400, 0x1404, false),
            (0x4000, 0x4004, false),
        ] {
            assert_eq!(contains(&all, LONGEST, s, e), want, "{s:#x}..{e:#x}");
            assert_eq!(Watch::of(all.clone(), Vec::new()).holds(s, e - s), want, "{s:#x}..{e:#x}");
        }
    }

    #[test]
    fn a_full_table_gives_up_its_oldest_ranges_but_no_shadow() {
        let mut all = Vec::new();
        for i in 0..WATCH_MOST as u64 {
            all = insert(&all, 0x1000 * (i + 1), 0x1000 * (i + 1) + 4, i, 0, |_, _| false).unwrap();
        }
        // The first two are counters in VRAM, proposed long ago.
        let served = |s: u64, _| s <= 0x2000;
        let v = insert(&all, 0x10, 0x20, 10_000, 5_000, served).unwrap();
        assert_eq!(v.len(), WATCH_MOST - WATCH_MOST / 4 + 1);
        assert!(contains(&v, LONGEST, 0x1000, 0x1004) && contains(&v, LONGEST, 0x2000, 0x2004) && !contains(&v, LONGEST, 0x3000, 0x3004) && contains(&v, LONGEST, 0x10, 0x20));
        assert_eq!(insert(&all, 0x10, 0x20, 1_000, 5_000, served), None, "all of them proposed lately");
    }

    #[test]
    fn a_range_moves_only_after_its_lists_were_looked_at() {
        let all = insert(&[], 0x5000, 0x5058, 100, 0, |_, _| false).unwrap();
        let looked = |s, e, armed, now| super::looked(&all, s, e, armed, 0, now).0;
        assert!(!looked(0x5000, 0x5058, 50, 100 + LOOK_MS - 1));
        assert!(looked(0x5000, 0x5058, 50, 100 + LOOK_MS));
        assert!(!looked(0x5000, 0x5058, 60_000, 60_000), "watched long ago, but nobody looked until now (w303)");
        assert!(!looked(0x6000, 0x6004, 0, 60_000));
    }

    #[test]
    fn a_loss_puts_off_the_ranges_that_hold_the_view_and_no_other() {
        let mut all = insert(&[], 0x5000, 0x5058, 100, 0, |_, _| false).unwrap();
        all = insert(&all, 0x6000, 0x6004, 100, 0, |_, _| false).unwrap();
        let v = with_loss(&all, 0x5004, 0x5008, 5_000).unwrap();
        let at = |s, e, now| looked(&v, s, e, 50, 0, now);
        assert_eq!(at(0x5000, 0x5058, 5_000 + LOOK_MS - 1), (false, true));
        assert_eq!(at(0x5000, 0x5058, 5_000 + LOOK_MS), (true, true));
        assert_eq!(at(0x6000, 0x6004, 5_000), (true, true));
        assert_eq!(looked(&v, 0x6000, 0x6004, 50, 5_000, 5_001), (false, true), "everything was lost");
        assert_eq!(with_loss(&v, 0x5004, 0x5008, 5_000), None, "once a millisecond");
        assert_eq!(with_loss(&v, 0x7000, 0x7004, 9_000), None);
    }
}
