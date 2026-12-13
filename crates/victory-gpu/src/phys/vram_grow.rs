//! `VICTORY_POOL_GROW`: a pool view placed in VRAM is entered in the import table over its whole
//! length, not only over the title run its first address lies in.
//!
//! b38d (pool on) vs b39d (`VICTORY_VRAM_POOL=0`): `stamp_room.clamped_short` 17,378 vs 1,955, 13.7k
//! of them `next: Gap`, and `vram_seam.whole` 28 against `seamed` 18. So the views were *not* split
//! over chunks or backings: they are device-contiguous inside one VRAM chunk, but `phys::place`
//! answers one `PhysRun` (one VMA of the title's `XMemMapPhysicalPages` runs) per call, and
//! `resource::import_span` entered only that first window -- the span import that would have joined
//! the rest is refused for pool pages (`span_pool`: they are `PROT_NONE` while their bytes are in
//! VRAM). Title addresses after the first run had no import: `device_room` ended there and
//! `stamp_room` cut the view (RayMiss list 1.8 MB of 11.9 MB, ray directions 1.9 of 7.4 MB, ray
//! radiance 6.5 of 7.4 MB): every load past the cut read zero, every store was dropped.
//! Here the runs that follow are placed too (`phys::place`: a made chunk is a lock-free lookup, an
//! unmade one is made, as the view needs it anyway) and entered while their device address
//! continues the previous window's (`vram_sparse::continues`), so the whole view is one device
//! range, no byte held twice, no sparse binds. A piece that does not continue (another chunk,
//! another backing) ends the growth: that is a real seam (`vram_seam`). Counters `vram_grow.*`.
//! **Default off** (b41d: 32,946 views, 0 pieces held, 32,910 stopped at a seam: the cut views are real
//! scatter, `vram_seam` runs=2 over non-continuing backing, so there is nothing contiguous to grow;
//! and the walk cost ~1 s/frame of stamping). `VICTORY_POOL_GROW=1` = on.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::Place;
use super::vram_sparse::continues;

static VIEWS: AtomicU64 = AtomicU64::new(0);
static PIECES: AtomicU64 = AtomicU64::new(0);
static WHOLE: AtomicU64 = AtomicU64::new(0);
static STOPPED: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("views", &VIEWS), ("pieces", &PIECES), ("whole", &WHOLE), ("stopped_at_seam", &STOPPED)] {
        out.push((format!("vram_grow.{n}"), v.load(Relaxed)));
    }
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_GROW").is_some_and(|v| v == "1"))
}

/// Whether `address` is a pool address served from VRAM (a host import needs no growing).
pub(crate) fn wanted(address: u64) -> bool {
    enabled() && crate::devmem::pool::contains(address) && super::vram::config().is_ok()
}

/// Pure: the pieces after `first` that continue it, up to title address `end` (at most 4096).
/// `place` answers the piece at an address; the continuing ones are passed to `hold`. Answers
/// `(pieces held, reached end)`.
pub(crate) fn grow(
    first: &Place,
    end: u64,
    mut place: impl FnMut(u64) -> Option<Place>,
    mut hold: impl FnMut(&Place),
) -> (u32, bool) {
    let (mut prev, mut n) = (*first, 0u32);
    while prev.va_hi < end && n < 4096 {
        let Some(next) = place(prev.va_hi) else { break };
        if !continues(&prev, &next) {
            break;
        }
        hold(&next);
        prev = next;
        n += 1;
    }
    (n, prev.va_hi >= end)
}

/// Places the runs of the view `address..end` and enters them. The first window's buffer when the
/// view then lies in one device range, else `None` (the old path goes on).
pub(crate) fn grow_view(address: u64, end: u64) -> Option<u64> {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let first = super::place(address)?;
    VIEWS.fetch_add(1, Relaxed);
    crate::resource::hold_chunk(&first);
    let (n, reached) = grow(&first, end, super::place, crate::resource::hold_chunk);
    PIECES.fetch_add(u64::from(n), Relaxed);
    if reached {
        WHOLE.fetch_add(1, Relaxed);
        Some(first.buffer)
    } else {
        STOPPED.fetch_add(1, Relaxed);
        None
    }
}

/// Views that stopped at a seam, at one remap generation: not walked again on every stamp.
static MEMO: parking_lot::Mutex<Option<(u64, std::collections::HashSet<(u64, u64)>)>> = parking_lot::Mutex::new(None);

fn stopped_before(generation: u64, key: (u64, u64), add: bool) -> bool {
    let mut m = MEMO.lock();
    let (g, set) = m.get_or_insert_with(|| (generation, Default::default()));
    if *g != generation || set.len() > 1 << 15 {
        *g = generation;
        set.clear();
    }
    if add { set.insert(key) } else { set.contains(&key) }
}

/// [`crate::resource::import_span`]'s hook for a view of at least 64 KiB: when it lies in the
/// pool and its device room (`resource::device_room`) is shorter than the view, place and enter the
/// runs that follow. `Some(buffer)`: the view is now one device range.
pub(crate) fn ensure(address: u64, byte_size: u64) -> Option<u64> {
    if byte_size < (64 << 10) || !wanted(address) {
        return None;
    }
    let end = address.saturating_add(byte_size);
    if crate::resource::device_room(address).is_some_and(|r| r >= byte_size) {
        return None; // already one range: the caller's own path answers
    }
    let generation = super::vram_place::REMAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
    if stopped_before(generation, (address, byte_size), false) {
        return None;
    }
    let got = grow_view(address, end);
    if got.is_none() {
        stopped_before(generation, (address, byte_size), true);
    }
    got
}

#[cfg(test)]
mod tests;
