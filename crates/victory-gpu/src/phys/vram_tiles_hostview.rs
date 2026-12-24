//! A mixed view read through host memory while its tiles stay in VRAM (`VICTORY_MIXED_HOST_VIEW`, default on; `=0` = old).
//!
//! **Why.** A descriptor has one base address. A view over tiles and one page that cannot be a tile (the CPU keeps writing it, it cools) used to
//! send every tile under it home (`keep_whole`'s fallback: w242 1,540 times, 11.39 s, 1.61 GB of collateral), and the pages were read over PCIe
//! until they were promoted again, only to be demoted by the next such view. But a tile is a *copy*: when nothing wrote it on the GPU, its host
//! page has the same bytes, and the whole view can be read there. Only that view pays PCIe; the tiles stay for every other one.
//!
//! **The rule.** A host view over `[start, start + len)` is answered only while every tile under it (ready or pending) carries a *grant*, and a
//! grant is given only to a tile whose host page is authoritative (`check`):
//! * ready, alive, not punched, no seam page;
//! * not GPU-writable: neither the tile nor one of its aliases is GPU-writable title memory, and its pages are not `PROT_NONE` -- the same test
//!   by which a demotion decides it need not read the tile back (`must_readback`);
//! * never marked as written (`written::recorded`): no command was recorded that writes it through any alias, now or before a remap
//!   (`TileState::wrote`).
//!
//! `VICTORY_MIXED_HOST_VIEW=2` leaves the second point out and trusts the marks alone (61 % of w242's fallback tiles are GPU-writable
//! memory; w243 refused 853 views for it and 129 for a mark): an experiment, not the default. Under it a GPU write is seen only when it is
//! declared. Declared: UAV descriptors at creation and at every restamp, root UAVs (up to 16 MiB from the address), copy destinations,
//! read-backs, deferred writes and query results, and each dispatch's walked root tables. **Not declared:** a store through an address the
//! shader builds or loads from memory that the walk does not read, any such store of a graphics shader (draws are not walked), a root UAV
//! past its 16 MiB. Nothing reports a write into a sparse tile, so no rule here can find these: the default stays strict.
//!
//! **From clean to written.** With the switch on, every GPU write path marks its range (`written::tracking`) *before* it resolves an address
//! (UAV stamps, root UAVs, copy destinations, read-backs, dispatch write lists). The order that makes it safe:
//! * the writer marks, fences, looks at the grant bits of its range ([`written`]). A grant found: the tile goes home first, without a
//!   read-back (its host page is the good copy), and the writer then resolves the host page, which is where the readers look too;
//! * the granter sets the bits, fences, looks at the marks ([`grant`]). A mark found: the grant is taken back and everything stamped from the
//!   range is stamped again.
//!
//! One of the two sees the other. Both the grant and the demotion move the tile generation, which every cached answer (`kw` memo, room cache,
//! span cache, stamp memo) is keyed by, and a page that becomes a tile (again) is not granted, publishes, and has its descriptors stamped again
//! (`on_imports_retired`). A title CPU write faults and sends its one page home, as ever. UAVs and copy destinations never get a host view over
//! a tile: their own mark refuses it.
//!
//! **Imports.** The host copy must also be *one* device range: the import windows over the tiles' pages are made where they are missing
//! (`cover`), never bound into the sparse window (the tile is there). Pages scattered over the backing have no such range: refused.
//!
//! Counters `vram_tiles.host_view.*`: `granted`, `granted_tiles`, `served`, `written_demotes`, `alias_demotes`, `revoked`, `refused.<why>`.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Relaxed, SeqCst}, fence};

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{HostViews, PageKey, TileRegistry};

use super::demote::{DemotePolicy, demote_keys_batch};
use super::{PUBLISHED, REG, TileState, fast, reglock, remap_fast::Inflight, stamp, written as marks};

#[path = "vram_tiles_hostview_cover.rs"]
mod cover;

/// The grants (`RegLock::global` attaches them to `REG`).
pub(super) static VIEWS: HostViews = HostViews::new();
/// Set before the first bit is, for good.
static ACTIVE: AtomicBool = AtomicBool::new(false);
static GRANTED: AtomicU64 = AtomicU64::new(0);
static GRANTED_TILES: AtomicU64 = AtomicU64::new(0);
static SERVED: AtomicU64 = AtomicU64::new(0);
static WRITTEN_DEMOTES: AtomicU64 = AtomicU64::new(0);
static ALIAS_DEMOTES: AtomicU64 = AtomicU64::new(0);
static REVOKED: AtomicU64 = AtomicU64::new(0);

/// The longest view looked at (2,048 pages under `REG`): longer ones keep the old way.
const MOST: u64 = 128 << 20;

/// Why a view got no grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    TooBig,
    /// Past the 2^40 bytes the grants reach.
    Far,
    /// A tile being made, or going home.
    Moving,
    Punched,
    Seam,
    GpuWritable,
    Written,
    /// A page no host import could be made for.
    NoImport,
    /// Imported, but not as one device range.
    Scattered,
}

const NAMES: [&str; 9] = ["too_big", "far", "moving", "punched", "seam", "gpu_writable", "written", "no_import", "scattered"];
static REFUSED: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off = 1,
    On = 2,
    /// `=2`: GPU-writable tiles no command was ever recorded writing count as clean.
    Marks = 3,
}

/// Tests: the mode, whatever the environment says.
#[cfg(test)]
pub(super) static FORCE: AtomicU8 = AtomicU8::new(0);

fn mode_of(value: Option<&std::ffi::OsStr>) -> Mode {
    match value.and_then(|v| v.to_str()) {
        Some("0") => Mode::Off,
        Some("2") => Mode::Marks,
        _ => Mode::On,
    }
}

#[inline]
pub(super) fn mode() -> Mode {
    static MODE: AtomicU8 = AtomicU8::new(0);
    let decode = |m: u8| match m {
        1 => Some(Mode::Off),
        2 => Some(Mode::On),
        3 => Some(Mode::Marks),
        _ => None,
    };
    #[cfg(test)]
    if let Some(m) = decode(FORCE.load(Relaxed)) {
        return m;
    }
    decode(MODE.load(Relaxed)).unwrap_or_else(|| {
        let m = mode_of(std::env::var_os("VICTORY_MIXED_HOST_VIEW").as_deref());
        MODE.store(m as u8, Relaxed);
        m
    })
}

/// Whether GPU writes must be marked for the grants.
#[inline]
pub(super) fn wants_marks() -> bool {
    mode() != Mode::Off
}

/// Whether a grant may have been made; the callers' cheap exit.
#[inline]
pub(crate) fn active() -> bool {
    ACTIVE.load(Relaxed)
}

/// Whether the host copy of `[start, start + len)` may be read now: no tile lies in it, or every one is granted. Says nothing of writes (a
/// writer marks its range first, which leaves no grant in it) nor of whether the range is imported (`resource::host_view_room`).
#[inline]
pub(crate) fn host_view_ok(start: u64, len: u64) -> bool {
    let Some(end) = start.checked_add(len) else { return false };
    let map = PUBLISHED.load();
    if !map.owns_any(start, len) {
        return true;
    }
    active() && VIEWS.first_refused(&map, start, end) == end
}

/// Whether `[start, start + len)` is read from the host now: granted, and its imports are one device range (made again when one went).
pub(crate) fn covered(start: u64, len: u64) -> bool {
    host_view_ok(start, len) && cover::cover(start, len).is_ok() && host_view_ok(start, len)
}

/// The first byte of `[lo, hi)` whose host copy may not be read; `hi` when all may.
#[inline]
pub(crate) fn first_refused(map: &victory_devmem::vram_tiles::TileMap, lo: u64, hi: u64) -> u64 {
    VIEWS.first_refused(map, lo, hi)
}

/// Whether a room walk from a host address goes on over granted tiles (`resource::room`).
#[inline]
pub(crate) fn walks_host(dev_addr: u64) -> bool {
    active() && !super::is_window_bda(dev_addr)
}

/// [`host_view_ok`] for `keep_whole`: a view with tiles in it that is served from the host. Asks for its gap's promotion, as a stamp does.
pub(super) fn serves(start: u64, len: u64) -> bool {
    if !active() || !host_view_ok(start, len) {
        return false;
    }
    SERVED.fetch_add(1, Relaxed);
    stamp::maybe_request_promote(start, len);
    true
}

/// The tiles of `[lo, hi)`, when the host page of every one is authoritative.
fn check(reg: &TileRegistry<Arc<TileState>>, lo: u64, hi: u64) -> Result<BTreeSet<PageKey>, Why> {
    let trust_marks = mode() == Mode::Marks;
    let keys = reg.tiles_in(lo, hi);
    for &key in &keys {
        let Some(e) = reg.get(key) else { return Err(Why::Moving) };
        let t = &e.tile;
        if e.pending || !t.ready.is_ready() || t.dead.load(SeqCst) {
            return Err(Why::Moving);
        }
        if t.punched.load(SeqCst) {
            return Err(Why::Punched);
        }
        if reg.is_seam(key) {
            return Err(Why::Seam);
        }
        let writable = || e.prot_none || t.gpu_writable.load(SeqCst) || e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va));
        if !trust_marks && writable() {
            return Err(Why::GpuWritable);
        }
        if t.wrote.load(SeqCst) || e.aliases.iter().any(|&va| marks::recorded(va)) {
            return Err(Why::Written);
        }
    }
    Ok(keys)
}

/// Grants the tiles under a mixed view, so that it is read from the host and they stay; whether it is served now.
pub(super) fn grant(start: u64, len: u64) -> bool {
    if mode() == Mode::Off || len == 0 {
        return false;
    }
    match try_grant(start, len) {
        Ok(()) => true,
        Err(why) => {
            REFUSED[why as usize].fetch_add(1, Relaxed);
            false
        }
    }
}

pub(super) fn try_grant(start: u64, len: u64) -> Result<(), Why> {
    if len > MOST {
        return Err(Why::TooBig);
    }
    let end = start.checked_add(len).ok_or(Why::Far)?;
    // The imports are made with `REG` free, and only for a view that would be granted.
    check(&REG.lock_for(Inflight::None), start, end)?;
    cover::cover(start, len)?;
    let mut reg = REG.lock_for(Inflight::None);
    let keys = check(&reg, start, end)?;
    if keys.iter().all(|&k| reg.host_viewed(k)) {
        return Ok(());
    }
    // Odd from before the first bit until the marks were read: nothing found meanwhile is kept.
    stamp::begin_publish();
    ACTIVE.store(true, SeqCst);
    let granted = reg.grant_host_view(&keys);
    fence(SeqCst);
    let written = keys.iter().filter_map(|&k| reg.get(k)).any(|e| e.aliases.iter().any(|&va| marks::recorded(va)));
    if written {
        reg.revoke_host_view(&keys);
    } else if granted.is_some() {
        GRANTED.fetch_add(1, Relaxed);
        GRANTED_TILES.fetch_add(keys.len() as u64, Relaxed);
    }
    stamp::end_publish();
    drop(reg);
    if written {
        // A view stamped between the bits and this must not outlive them.
        REVOKED.fetch_add(1, Relaxed);
        crate::list::heap_roots::on_imports_retired(&[(start, end)]);
        return Err(Why::Written);
    }
    granted.map(|_| ()).ok_or(Why::Far)
}

/// The GPU is about to write `ranges` (marked already, no address resolved yet): granted tiles in them go home, so that the writer and the
/// readers of the host copy name the same bytes. Returns the tiles demoted.
pub(super) fn written(ranges: &[(u64, u64)]) -> u64 {
    fence(SeqCst);
    if !active() {
        return 0;
    }
    let hit = |&&(start, len): &&(u64, u64)| VIEWS.any(start, start.saturating_add(len));
    if !ranges.iter().any(|r| hit(&r)) {
        return 0;
    }
    let keys: BTreeSet<PageKey> = {
        // Also where a bit is left of a tile that just went: the scope waits for the map without it.
        let reg = REG.lock_for(Inflight::None);
        ranges.iter().filter(hit).flat_map(|&(start, len)| reg.host_viewed_in(start, start.saturating_add(len))).collect()
    };
    let n = go_home(&keys.into_iter().collect::<Vec<_>>());
    WRITTEN_DEMOTES.fetch_add(n, Relaxed);
    n
}

/// Before `va` is made an alias of `key`, under `REG`: whether it must not be. A granted tile takes the alias only if no command was
/// recorded writing through it; otherwise the tile goes home ([`alias_demotes`]).
pub(super) fn alias_refused(reg: &TileRegistry<Arc<TileState>>, key: PageKey, va: u64) -> bool {
    if !active() || !reg.share_host_view(key, va) {
        return false;
    }
    fence(SeqCst);
    !VIEWS.has(va) || marks::recorded(va)
}

/// The tiles [`alias_refused`] named, with `REG` and their gates free.
pub(super) fn alias_demotes(keys: &[PageKey]) {
    let n = go_home(keys);
    ALIAS_DEMOTES.fetch_add(n, Relaxed);
}

fn go_home(keys: &[PageKey]) -> u64 {
    if keys.is_empty() {
        return 0;
    }
    let _tag = reglock::tag(reglock::Site::Demote);
    if fast::fast_enabled() {
        fast::bump_skip_epoch();
    }
    demote_keys_batch(keys, DemotePolicy::HostViewed) as u64
}

/// The view `va` of `key` is about to be dropped, under `REG`: a tile written through it stays written.
pub(super) fn dropping(reg: &TileRegistry<Arc<TileState>>, va: u64, key: PageKey) {
    if marks::recorded(va) && let Some(e) = reg.get(key) {
        e.tile.wrote.store(true, SeqCst);
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, cell) in [
        ("granted", &GRANTED),
        ("granted_tiles", &GRANTED_TILES),
        ("served", &SERVED),
        ("written_demotes", &WRITTEN_DEMOTES),
        ("alias_demotes", &ALIAS_DEMOTES),
        ("revoked", &REVOKED),
    ] {
        out.push((format!("vram_tiles.host_view.{name}"), cell.load(Relaxed)));
    }
    for (name, cell) in NAMES.iter().zip(&REFUSED) {
        out.push((format!("vram_tiles.host_view.refused.{name}"), cell.load(Relaxed)));
    }
}

/// The first page of `va`'s granule.
fn page_of(va: u64) -> u64 {
    va & !(GRANULE - 1)
}

#[cfg(all(test, target_os = "linux"))]
#[path = "vram_tiles_hostview_tests.rs"]
mod tests;
