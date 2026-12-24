//! Quarantine for hot-first promotion (`VICTORY_VRAM_PROMOTE_QUARANTINE_FRAMES`, default 1200, `0` = off; only
//! with `VICTORY_VRAM_PROMOTE_HOT=1`).
//!
//! **Why (w135 side 2 against sides 0 and 7, `docs/status/w135-promote-hot-loss-2026-12-19.md`).** Hot-first
//! promotion made 2.3x the tiles (61.7k vs 24.7k / 28.2k) and 75 % of the host bytes it took off the PCIe came back
//! as `cooling` (`not_promoted` read 813 -> 91 MB a frame, `cooling` 142 -> 683): a tile the CPU writes or a
//! texture maker reads is demoted with a cooldown of 30, 60, 120 frames (strikes), so a page the title writes
//! every frame went through promote -> CPU write fault (the title's own thread waits ~3 ms in the fault service:
//! `devmem.svc.answer_us_sum` 29 s vs 15-17 s, `guest_write_open` 5.3k vs 1.4-2.1k) -> demote -> promote again,
//! three times, and every sibling page of the same ring or pool was promoted and faulted the same way one by one.
//! Each demoted page then made its whole view mixed (`keep_whole`: `demoted_by.mixed_hold` 18k vs 6-7k).
//!
//! **What this does.** A tile demoted because the CPU touched it (`FaultCooldown`) or a texture maker / host import
//! needed its memory (`MixedCooldown`, `TextureCooldown`) puts its 1 MiB windows (`..._KIB`, default 1024) in
//! quarantine: every page of the window that is not a live tile gets a registry cooldown until `frames` later
//! (`TileRegistry::hold_pages`: no strike, never shorter than an existing cooldown, a strike a page already has is
//! kept), and so does the demoted page itself. Every promotion path honours a cooldown (`fast_precheck`,
//! `promote_batch`, `keep_whole`'s `cause::of_view`), so the siblings are not promoted to fault one by one and the
//! page itself waits `frames`, not 30. The strikes still end in a ban (a fourth fault), now spread over
//! `3 x frames` instead of 210 frames, unless the page is banned at once (below). The holds are applied on the promoter thread, off the title's fault path:
//! the fault only queues the window.
//!
//! **A first quarantine is short (2026-12-23, `VICTORY_COOLING_BACKOFF`).** 1200 frames are 80 s at 15 fps, most of a run, for a window in
//! which the CPU may have touched one page once. Unless `..._QUARANTINE_FRAMES` is set (then every quarantine lasts exactly that), a window's
//! first one lasts [`FIRST_FRAMES`] and doubles up to 1200 only while the window relapses (`vram_tiles_backoff.rs`: `next`).
//!
//! **Fast ban.** A tile the CPU faults on within `VICTORY_VRAM_PROMOTE_FAST_BAN_FRAMES` (8) frames of its making is
//! a page the title writes as it goes: `FaultCooldown` bans it at that first fault (zero strikes allowed) instead of
//! after the fourth. The title's thread stalls for the fault service once per such page, not four times. With
//! `VICTORY_COOLING_BACKOFF` (default) the first such fault is a probation and the second the ban: an initialisation that was
//! still running when the page became a tile looks the same once, a ring does it again (`fast_banned` counts both faults).
//!
//! **Without hot-first (2026-12-20).** The fast ban alone no longer needs `VICTORY_VRAM_PROMOTE_HOT=1`: `VICTORY_VRAM_FAULT_FAST_BAN`
//! (default on, `=0` = only with HOT, the old rule) bans a page the CPU faults within the fast-ban age whatever chose its tile.
//! The quarantine stays HOT-only.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;

use super::super::REG;
use super::super::backoff::{self, Episode, GRID_FRAMES};
use super::super::demote::DemotePolicy;

/// Windows queued at most between two drains; past it a fault is only counted.
const QUEUE_MAX: usize = 4096;
/// A window's first quarantine when `VICTORY_VRAM_PROMOTE_QUARANTINE_FRAMES` does not say.
const FIRST_FRAMES: u64 = 120;
/// Windows remembered; a full book starts over (every window is then new: a short quarantine, never a longer one).
const WINDOWS_MAX: usize = 16_384;

static NOTED: AtomicU64 = AtomicU64::new(0);
static OVERFLOW: AtomicU64 = AtomicU64::new(0);
static WINDOWS: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
static FAST_BANNED: AtomicU64 = AtomicU64::new(0);

#[cold]
fn init_frames(cell: &AtomicU64) -> u64 {
    let v = std::env::var("VICTORY_VRAM_PROMOTE_QUARANTINE_FRAMES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(1200)
        .min(u64::MAX - 1);
    cell.store(v, Relaxed);
    v
}

/// How long a quarantine lasts (frames); `0` = no quarantine.
#[inline]
pub(super) fn frames() -> u64 {
    static N: AtomicU64 = AtomicU64::new(u64::MAX);
    match N.load(Relaxed) {
        u64::MAX => init_frames(&N),
        v => v,
    }
}

#[cold]
fn init_window_bytes(cell: &AtomicU64) -> u64 {
    let kib = std::env::var("VICTORY_VRAM_PROMOTE_QUARANTINE_KIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(1024);
    let v = (kib.saturating_mul(1024) / GRANULE).max(1) * GRANULE;
    cell.store(v, Relaxed);
    v
}

/// Window size in bytes (a whole number of granules, at least one).
#[inline]
pub(super) fn window_bytes() -> u64 {
    static N: AtomicU64 = AtomicU64::new(0);
    match N.load(Relaxed) {
        0 => init_window_bytes(&N),
        v => v,
    }
}

/// How long a window's first quarantine lasts: all of [`frames`] when the variable names it or the backoff is off.
fn first_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let fixed = !backoff::enabled() || std::env::var_os("VICTORY_VRAM_PROMOTE_QUARANTINE_FRAMES").is_some();
        if fixed { frames() } else { FIRST_FRAMES.min(frames()) }
    })
}

#[inline]
pub(super) fn enabled() -> bool {
    frames() != 0 && super::enabled()
}

#[cold]
fn init_fast_ban_frames(cell: &AtomicU64) -> u64 {
    let v = std::env::var("VICTORY_VRAM_PROMOTE_FAST_BAN_FRAMES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(8)
        .min(u64::MAX - 1);
    cell.store(v, Relaxed);
    v
}

/// A tile the CPU faulted on at most this many frames after it was made is a page the title writes as it goes (a ring, a
/// constant buffer): it is banned from tiles at its first fault, not at its fourth (`VICTORY_VRAM_PROMOTE_FAST_BAN_FRAMES`,
/// default 8, `0` = off). A page the title writes once in a while outlives this and keeps the strikes.
#[inline]
fn fast_ban_frames() -> u64 {
    static N: AtomicU64 = AtomicU64::new(u64::MAX);
    match N.load(Relaxed) {
        u64::MAX => init_fast_ban_frames(&N),
        v => v,
    }
}

#[cold]
fn init_ban_without_hot(cell: &AtomicU8) -> bool {
    let v = std::env::var("VICTORY_VRAM_FAULT_FAST_BAN").map_or(true, |v| v.trim() != "0");
    cell.store(if v { 2 } else { 1 }, Relaxed);
    v
}

/// Whether the fast ban acts without hot-first promotion (`VICTORY_VRAM_FAULT_FAST_BAN`, default on, `=0` = only with
/// `VICTORY_VRAM_PROMOTE_HOT=1`, the behaviour before 2026-12-20).
///
/// w208 ran without hot-first promotion: `vram_tiles.hot.quarantine.fast_banned` 0, 2,171 demote answers of ~4.3 ms each
/// (`docs/status/fault-path-2026-12-20.md`), `promoted` 29.9k against `demoted` 12.5k. The fast ban is a rule about the
/// *fault* (the CPU wrote a page of ours within a few frames of its making), not about how the tile was chosen, so it
/// needs neither the heat census nor the quarantine.
#[inline]
fn ban_without_hot() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_ban_without_hot(&ON),
    }
}

/// Whether a CPU fault on a tile of this age (frames) bans its page for good.
pub(crate) fn fast_ban(age: u64) -> bool {
    let ban = (super::enabled() || ban_without_hot()) && age < fast_ban_frames();
    if ban {
        FAST_BANNED.fetch_add(1, Relaxed);
    }
    ban
}

/// Whether a demotion by `policy` is one the CPU or a texture maker caused (not collateral, not a GPU-written read-back).
pub(super) fn causes_quarantine(policy: DemotePolicy) -> bool {
    matches!(policy, DemotePolicy::FaultCooldown | DemotePolicy::MixedCooldown | DemotePolicy::TextureCooldown(_))
}

/// The distinct `window`-aligned starts of the windows holding `aliases` (sorted).
pub(super) fn windows_of(aliases: &[u64], window: u64) -> Vec<u64> {
    let mut w: Vec<u64> = aliases.iter().map(|&va| va / window * window).collect();
    w.sort_unstable();
    w.dedup();
    w
}

/// The frame a quarantine begun at `now` ends: `frames` later, on the [`GRID_FRAMES`] grid.
pub(super) fn until(now: u64, frames: u64) -> u64 {
    now.saturating_add(frames).checked_next_multiple_of(GRID_FRAMES).unwrap_or(u64::MAX)
}

/// The tile pages behind the granules of `windows` (`key_of` = the XMem books' answer for a granule address).
pub(super) fn keys_of(windows: &[u64], window: u64, key_of: impl Fn(u64) -> Option<PageKey>) -> Vec<PageKey> {
    let mut keys = Vec::new();
    for &w in windows {
        let mut va = w;
        while va < w.saturating_add(window) {
            keys.extend(key_of(va));
            va += GRANULE;
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// The windows of one drain by the frame their quarantine ends (`first == max`: a fixed length, nothing to remember).
pub(super) fn plan(book: &mut BTreeMap<u64, Episode>, windows: &[u64], now: u64, first: u64, max: u64) -> BTreeMap<u64, Vec<u64>> {
    let mut ends: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    if first >= max {
        ends.insert(until(now, max), windows.to_vec());
        return ends;
    }
    if book.len() + windows.len() > WINDOWS_MAX {
        book.clear();
    }
    for &w in windows {
        let e = backoff::next_on(false, book.get(&w).copied(), now, first, max); // windows keep the 64-frame grid
        book.insert(w, e);
        ends.entry(e.until).or_default().push(w);
    }
    ends
}

static BOOK: Mutex<BTreeMap<u64, Episode>> = Mutex::new(BTreeMap::new());
static QUEUE: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// A tile was demoted by `policy`; `aliases` are its granule addresses. Called with the registry locked: only queues.
pub(super) fn note(policy: DemotePolicy, aliases: &[u64]) {
    if !causes_quarantine(policy) || !enabled() {
        return;
    }
    NOTED.fetch_add(1, Relaxed);
    let mut q = QUEUE.lock();
    for w in windows_of(aliases, window_bytes()) {
        if q.len() >= QUEUE_MAX {
            OVERFLOW.fetch_add(1, Relaxed);
        } else if !q.contains(&w) {
            q.push(w);
        }
    }
}

/// Puts the queued windows in quarantine (the promoter calls it before each drain).
pub(crate) fn apply() {
    if !enabled() {
        return;
    }
    let windows = std::mem::take(&mut *QUEUE.lock());
    if windows.is_empty() {
        return;
    }
    let window = window_bytes();
    let ends = plan(&mut BOOK.lock(), &windows, crate::frame::current(), first_frames(), frames());
    let held: usize = ends
        .into_iter()
        .map(|(end, windows)| {
            let keys = keys_of(&windows, window, |va| {
                let run = super::super::super::run_at(va).filter(|r| r.fd >= 0 && r.va + r.len >= va + GRANULE)?;
                Some((run.backing, (run.offset + (va - run.va)) / GRANULE))
            });
            REG.lock().hold_pages(&keys, end)
        })
        .sum();
    WINDOWS.fetch_add(windows.len() as u64, Relaxed);
    HELD.fetch_add(held as u64, Relaxed);
}

pub(super) fn push(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("noted", NOTED.load(Relaxed)),
        ("overflow", OVERFLOW.load(Relaxed)),
        ("windows", WINDOWS.load(Relaxed)),
        ("held_pages", HELD.load(Relaxed)),
        ("fast_banned", FAST_BANNED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.hot.quarantine.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_hot_quarantine_tests.rs"]
mod tests;
