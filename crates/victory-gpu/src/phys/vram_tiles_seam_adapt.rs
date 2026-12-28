//! `VICTORY_VRAM_TILES_SEAM_ADAPT=1` (default off; only with `VICTORY_VRAM_TILES_SEAM_WT=1`, turns `_SEAM_FAST` and `_SEAM_HOLD` on):
//! a seam page the CPU keeps faulting on goes home, the others stay in VRAM.
//!
//! **The storm (r200-seam-fast).** 26,142 `seam_dirty` answers (28.3 s) for 347 marks. A page the GPU may write is closed at every
//! submission, and the CPU's next access to it is a trap: a GPU wait, a readback, two `mprotect`s. Staying open is only sound where the
//! GPU cannot write the page (63 hits), and nothing says when it has *not* written one: the ledger of declared writes
//! (`vram_tiles_wait.rs`) misses undeclared writers, and a page left open answers a CPU read of GPU bytes with old ones, with no fault.
//! Guest reads were a second loop: the second read of a page demoted its tile, but the mark cancels the cooldown, so it was
//! promoted again at once (`demoted_by.fault` 7.2k -> 14.1k).
//!
//! **The rule.** Every trapped CPU access to a seam page (write or guest read, stale retries too: each costs its thread a GPU wait) is one
//! charge in the page's bucket, and [`LEAK`] frames take one out. The mean of that run was 75 faults a page, which a count over a short window
//! need not ever see. Past the burst (`VICTORY_VRAM_TILES_SEAM_WT_BUDGET`, 6 when unset) the page **yields**: it loses its mark, is
//! demoted by the ordinary path (the readback merges what the CPU wrote) and is held off the tiles and off the seam mode for
//! [`HOLD`] frames, doubled each time it comes back as bad, up to [`HOLD_MOST`]. Until then guest reads are snapshots, not demotions.
//!
//! **What it costs.** A view must be one run in VRAM, so *every view over a held page* goes to the host whole, not just the page. Read
//! `seam_adapt.held_view_bytes` for that loss, and `top16_charges` of `charges` for how few pages make the storm.
//!
//! A page a recorded one-time write names (`vram_tiles_rare.rs`) is never charged and never yields.
//!
//! Lock order: tile gate -> `REG` -> `BOOK` (innermost).

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

/// Frames that take one charge out of a page's bucket (V1 defaults).
pub(super) const LEAK: u64 = 240;
/// The first hold of a page that yielded, and the longest (V1 defaults).
pub(super) const HOLD: u64 = 240;
pub(super) const HOLD_MOST: u64 = 3840;
/// Charges a page may have at once when `VICTORY_VRAM_TILES_SEAM_WT_BUDGET` is not set (V1 default).
pub(super) const BURST: u32 = 6;
/// `VICTORY_SEAM_ADAPT_V2=1` policy: yield after 1 trapped access (no 6x GPU-wait storm), leak
/// slowly (600 frames), hold longer (600 -> 2400 -> 9600, 4x per relapse), and cap transient
/// non-permanent `mixedq` quarantines (30 -> 240 frames) so unchanged collateral pages return fast.
pub(super) const V2_BURST: u32 = 1;
pub(super) const V2_LEAK: u64 = 600;
pub(super) const V2_HOLD: u64 = 600;
pub(super) const V2_HOLD_MOST: u64 = 9600;
pub(super) const V2_HOLD_SHIFT: u32 = 2;
pub(super) const V2_QUARANTINE_FIRST: u64 = 120;
pub(super) const V2_QUARANTINE_MAX: u64 = 960;
const PAGES_MOST: usize = 16_384;

/// Parameters controlling seam-adapt charging and hold escalation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Policy {
    pub(super) burst: u32,
    pub(super) leak: u64,
    pub(super) hold: u64,
    pub(super) hold_most: u64,
    pub(super) shift: u32,
}

pub(super) const V1_POLICY: Policy = Policy { burst: BURST, leak: LEAK, hold: HOLD, hold_most: HOLD_MOST, shift: 1 };
pub(super) const V2_POLICY: Policy = Policy {
    burst: V2_BURST,
    leak: V2_LEAK,
    hold: V2_HOLD,
    hold_most: V2_HOLD_MOST,
    shift: V2_HOLD_SHIFT,
};

pub(super) fn parse_v2(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// `VICTORY_SEAM_ADAPT_V2` (default on; `=0|off|false` disables; no warm needed).
pub(super) fn v2_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_v2(std::env::var("VICTORY_SEAM_ADAPT_V2").ok().as_deref()))
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        super::enabled() && (v2_enabled() || std::env::var_os("VICTORY_VRAM_TILES_SEAM_ADAPT").is_some_and(|v| v == "1"))
    })
}

pub(super) fn v2_active() -> bool {
    enabled() && v2_enabled()
}

fn active_policy() -> Policy {
    let mut p = if v2_enabled() { V2_POLICY } else { V1_POLICY };
    let override_burst = super::fault_budget();
    if override_burst != 0 {
        p.burst = override_burst;
    }
    p
}

#[derive(Default)]
struct Page {
    /// Charges in the bucket, and the frame up to which the leak was taken out.
    charge: u32,
    at: u64,
    /// Yields in a row, and the frame the last hold ends.
    yields: u32,
    until: u64,
    /// All charges ever, for the counters.
    total: u64,
}

impl Page {
    fn hold(&self, p: Policy) -> u64 {
        let shift = self.yields.saturating_mul(p.shift).min(16);
        p.hold.saturating_mul(1 << shift).min(p.hold_most)
    }
}

#[derive(Default)]
pub(super) struct Book {
    pages: BTreeMap<PageKey, Page>,
}

impl Book {
    pub(super) const fn new() -> Self {
        Self { pages: BTreeMap::new() }
    }

    /// One trapped access to `key` at `now` under V1 defaults.
    #[cfg(test)]
    pub(super) fn charge(&mut self, key: PageKey, now: u64, burst: u32) -> Option<u64> {
        self.charge_with(key, now, Policy { burst, ..V1_POLICY })
    }

    /// One trapped access to `key` at `now`. `Some(frame)`: too many, the page is off the seam mode until then.
    pub(super) fn charge_with(&mut self, key: PageKey, now: u64, policy: Policy) -> Option<u64> {
        if self.pages.len() >= PAGES_MOST && !self.pages.contains_key(&key) {
            let keep_for = policy.hold_most.max(HOLD_MOST);
            self.pages.retain(|_, p| now < p.until.max(p.at).saturating_add(keep_for));
        }
        let p = self.pages.entry(key).or_insert_with(|| Page { at: now, ..Page::default() });
        let leak = policy.leak.max(1);
        let leaked = now.saturating_sub(p.at) / leak;
        if leaked >= u64::from(p.charge) {
            (p.charge, p.at) = (0, now.max(p.at));
        } else {
            p.charge -= leaked as u32;
            p.at += leaked * leak;
        }
        p.charge += 1;
        p.total += 1;
        if p.charge <= policy.burst {
            return None;
        }
        Some(Self::finish_yield(p, now, policy))
    }

    /// Immediately yields `key` at `now` (e.g. a trapped `gpu_writable` stale retry under V2).
    pub(super) fn yield_now(&mut self, key: PageKey, now: u64, policy: Policy) -> u64 {
        if self.pages.len() >= PAGES_MOST && !self.pages.contains_key(&key) {
            let keep_for = policy.hold_most.max(HOLD_MOST);
            self.pages.retain(|_, p| now < p.until.max(p.at).saturating_add(keep_for));
        }
        let p = self.pages.entry(key).or_insert_with(|| Page { at: now, ..Page::default() });
        p.total += 1;
        Self::finish_yield(p, now, policy)
    }

    fn finish_yield(p: &mut Page, now: u64, policy: Policy) -> u64 {
        // Good for four times as long as it would be held next: what it did before is forgotten.
        if now.saturating_sub(p.until) >= p.hold(policy).saturating_mul(4) {
            p.yields = 0;
        }
        let until = now.saturating_add(p.hold(policy));
        p.until = until;
        p.yields = p.yields.saturating_add(1);
        p.charge = 0;
        p.at = now.max(p.at);
        until
    }

    /// The frame `key`'s hold ends (`None`: not held at `now`).
    pub(super) fn held_until(&self, key: PageKey, now: u64) -> Option<u64> {
        self.pages.get(&key).map(|p| p.until).filter(|&u| now < u)
    }

    /// Pages ever charged (as far as the book still holds them) and the charges of the 16 worst.
    fn worst(&self) -> (u64, u64) {
        let mut n: Vec<u64> = self.pages.values().map(|p| p.total).collect();
        n.sort_unstable_by(|a, b| b.cmp(a));
        (n.len() as u64, n.iter().take(16).sum())
    }
}

/// A trapped CPU access to the seam tile `key` under V1 defaults.
#[cfg(test)]
pub(super) fn trapped_in<T>(book: &mut Book, reg: &mut TileRegistry<T>, key: PageKey, now: u64, burst: u32) -> bool {
    trapped_with(book, reg, key, now, Policy { burst, ..V1_POLICY })
}

/// A trapped CPU access to the seam tile `key`. `true` = the page yields: its mark is gone and the caller demotes it.
/// A page without a mark (another thread's fault took it while this one waited for the gate) goes home too.
pub(super) fn trapped_with<T>(book: &mut Book, reg: &mut TileRegistry<T>, key: PageKey, now: u64, policy: Policy) -> bool {
    if !reg.is_seam(key) {
        return true;
    }
    let Some(until) = book.charge_with(key, now, policy) else { return false };
    log_yield(reg, key, now, until);
    true
}

/// Immediately yields the seam tile `key` without waiting for `burst` more trapped GPU waits.
pub(super) fn yield_now_in<T>(book: &mut Book, reg: &mut TileRegistry<T>, key: PageKey, now: u64, policy: Policy) -> bool {
    if !reg.is_seam(key) {
        return true;
    }
    let until = book.yield_now(key, now, policy);
    log_yield(reg, key, now, until);
    true
}

fn log_yield<T>(reg: &mut TileRegistry<T>, key: PageKey, now: u64, until: u64) {
    reg.unmark_seam(key);
    if YIELDS.fetch_add(1, Relaxed) < 32 {
        let va = reg.get(key).and_then(|e| e.aliases.iter().next().copied()).unwrap_or(0);
        tracing::info!(address = format_args!("{va:#x}"), backing = key.0, page = key.1, frame = now, until, "a seam page the CPU keeps faulting on goes home");
    }
}

/// `key` was demoted, by whatever: a page that yielded cools until its hold ends, as the CPU's doing.
pub(super) fn demoted_in<T>(book: &Book, reg: &mut TileRegistry<T>, key: PageKey, now: u64) {
    if let Some(until) = book.held_until(key, now) {
        reg.hold_pages(&[key], until);
        reg.mark_cpu_struck(key);
    }
}

static BOOK: Mutex<Book> = Mutex::new(Book::new());
static CHARGES: AtomicU64 = AtomicU64::new(0);
static READ_CHARGES: AtomicU64 = AtomicU64::new(0);
static YIELDS: AtomicU64 = AtomicU64::new(0);
static HELD_VIEWS: AtomicU64 = AtomicU64::new(0);
static HELD_VIEW_BYTES: AtomicU64 = AtomicU64::new(0);
static V2_STALE_YIELDS: AtomicU64 = AtomicU64::new(0);
static V2_EXPOSED_CHARGES: AtomicU64 = AtomicU64::new(0);
static V2_PRECHECK_SKIPPED: AtomicU64 = AtomicU64::new(0);
static V2_COOL_CAPS: AtomicU64 = AtomicU64::new(0);

pub(super) fn trapped<T>(reg: &mut TileRegistry<T>, key: PageKey, read: bool) -> bool {
    CHARGES.fetch_add(1, Relaxed);
    READ_CHARGES.fetch_add(u64::from(read), Relaxed);
    trapped_with(&mut BOOK.lock(), reg, key, crate::frame::current(), active_policy())
}

/// Charges a write fault on an already-exposed (`!prot_none`) `gpu_writable` seam page under V2.
pub(super) fn trapped_exposed<T>(reg: &mut TileRegistry<T>, key: PageKey) -> bool {
    V2_EXPOSED_CHARGES.fetch_add(1, Relaxed);
    trapped(reg, key, false)
}

/// Immediately yields a `gpu_writable` seam page after a stale trapped-write retry under V2.
pub(super) fn yield_stale<T>(reg: &mut TileRegistry<T>, key: PageKey) -> bool {
    V2_STALE_YIELDS.fetch_add(1, Relaxed);
    yield_now_in(&mut BOOK.lock(), reg, key, crate::frame::current(), active_policy())
}

pub(super) fn demoted<T>(reg: &mut TileRegistry<T>, key: PageKey) {
    demoted_in(&BOOK.lock(), reg, key, crate::frame::current());
}

/// Whether `key` is currently held off seam mode by `adapt`.
pub(super) fn is_held(key: PageKey, now: u64) -> bool {
    BOOK.lock().held_until(key, now).is_some()
}

/// Whether one of `keys`, which the view of `len` bytes needs marked, is held.
pub(super) fn holds(keys: impl IntoIterator<Item = PageKey>, len: u64, now: u64) -> bool {
    let book = BOOK.lock();
    let held = keys.into_iter().any(|k| book.held_until(k, now).is_some());
    if held {
        HELD_VIEWS.fetch_add(1, Relaxed);
        HELD_VIEW_BYTES.fetch_add(len, Relaxed);
    }
    held
}

pub(super) fn note_precheck_skip() {
    V2_PRECHECK_SKIPPED.fetch_add(1, Relaxed);
}

pub(super) fn note_cool_cap() {
    V2_COOL_CAPS.fetch_add(1, Relaxed);
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    let (pages, top16) = BOOK.lock().worst();
    for (n, v) in [
        ("on", u64::from(enabled())), ("v2_on", u64::from(v2_active())),
        ("charges", CHARGES.load(Relaxed)), ("read_charges", READ_CHARGES.load(Relaxed)),
        ("yields", YIELDS.load(Relaxed)), ("pages", pages), ("top16_charges", top16),
        ("held_views", HELD_VIEWS.load(Relaxed)), ("held_view_bytes", HELD_VIEW_BYTES.load(Relaxed)),
        ("v2_stale_yields", V2_STALE_YIELDS.load(Relaxed)),
        ("v2_exposed_charges", V2_EXPOSED_CHARGES.load(Relaxed)),
        ("v2_precheck_skipped", V2_PRECHECK_SKIPPED.load(Relaxed)),
        ("v2_cool_caps", V2_COOL_CAPS.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.seam_adapt.{n}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_seam_adapt_tests.rs"]
mod tests;
