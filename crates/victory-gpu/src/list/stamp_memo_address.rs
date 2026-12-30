//! Keep tile addresses in the local memo only under the published map that proved them.
//! VICTORY_STAMP_MEMO_TILE: default on (`=0` = old: re-resolve every tile-window hit). A shared copy has gens=MAX
//! and no tile proof.
use super::{C, MEMO, Memo, count, shared};
use crate::phys::vram_tiles;

#[path = "stamp_memo_reval_flight.rs"]
mod reval_flight;

#[derive(Clone, Copy)]
pub(super) struct Tile {
    generation: u64,
    mirrors: u64,
}

impl Tile {
    #[inline]
    pub(super) fn parts(self) -> (u64, u64) {
        (self.generation, self.mirrors)
    }

    #[inline]
    pub(super) fn from_parts(generation: u64, mirrors: u64) -> Self {
        Self { generation, mirrors }
    }

    #[cfg(test)]
    pub(super) fn for_test() -> Self {
        Self { generation: 42, mirrors: 3 }
    }

    #[inline]
    pub(super) fn begin() -> Option<Self> {
        static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let on = match ON.load(std::sync::atomic::Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => init_tile_on(&ON),
        };
        if !on || !vram_tiles::enabled() {
            return None;
        }
        let generation = vram_tiles::generation();
        (generation & 1 == 0).then(|| Self { generation, mirrors: crate::resource::tables_generation().0 })
    }

    fn matches(self, generation: u64, mirrors: u64) -> bool {
        generation & 1 == 0 && self.generation == generation && self.mirrors == mirrors
    }

    #[inline]
    pub(super) fn current(self) -> bool {
        self.matches(vram_tiles::generation(), crate::resource::tables_generation().0)
    }
}

// A previously uncut view can shrink when moved, then grow again on a later move.
pub(super) fn moved(m: &Memo, dev: u64, size: u32, gens: u64) -> Memo {
    let full = if m.full == 0 { m.size } else { m.full };
    Memo { dev, size, full, gens, tile: None, ..*m }
}

/// Resolve against the generation sampled before the lookup. A tile must cover
/// the entire requested extent, with the same address and no intervening publish.
pub(super) fn settle(s: usize, w: usize, m: &Memo, g: u64, dev: u64, size: u32, tile: Option<Tile>) {
    let was_fixed = m.gens != u64::MAX;
    let same = dev == m.dev && size == m.size;
    let missing = dev == 0 || dev == m.target;
    if !was_fixed && tile.is_none() && m.tile.is_none() {
        return;
    }
    let window = !missing && (!same || tile.is_some()) && vram_tiles::is_window_bda(dev);
    if !was_fixed && tile.is_some() {
        count(if missing { C::UnfixedMissing } else if window { C::UnfixedTile } else { C::UnfixedOther });
    }
    let full = if m.full == 0 { m.size } else { m.full };
    let proof = tile.filter(|t| {
        window && size == full
            && vram_tiles::device_address_for(m.target, u64::from(full)) == Some(dev)
            && t.current()
    });
    // A tile may have gone home. Only restore host reuse after checking the
    // original extent, including any tail that a shorter import had cut.
    let recover = !was_fixed && tile.is_some() && !window && !missing && size == full
        && crate::resource::covered_device_address(m.target, u64::from(full.max(1))) == Some(dev)
        && tile.is_some_and(Tile::current);
    if proof.is_some() {
        count(C::TileProved);
    } else if recover {
        count(C::HostRecovered);
    } else if !was_fixed && m.tile.is_none() {
        return;
    }
    let fixed = recover || (was_fixed && !window && (same || (!missing
        && crate::resource::covered_device_address(m.target, u64::from(size.max(1))) == Some(dev))));
    let mut now = moved(m, dev, size, if fixed { g } else { u64::MAX });
    now.tile = proof;
    if super::blood::enabled() {
        super::blood::update_at(w, &now);
    } else {
        MEMO.with(|t| {
            if let Some(t) = t.borrow_mut().as_mut()
                && t[s][w].words == m.words
            {
                t[s][w] = now;
            }
        });
    }
    if was_fixed && !same && shared::enabled() {
        shared::put(&now);
    }
}

#[cold]
fn init_tile_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_MEMO_TILE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

#[cold]
fn init_revalidate_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_MEMO_TILE_REVALIDATE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// `VICTORY_STAMP_MEMO_TILE_REVALIDATE` (default on, `=0` = old): an expired tile proof whose view still lies whole in
/// the same tile run is renewed from the tile map alone. A tile-map publish (~12 a frame) expires every proof, and
/// each expired hit asked the whole resolve chain again (`readdress_unfixed`, `unfixed_tile` 1.94 M in w219).
/// Same trust as the proof: a full-extent view (`size == full`), the same device address from the tile map, the
/// mirror/import tables unchanged since the proof, an even tile generation before and after the lookup.
pub(super) fn revalidate(s: usize, w: usize, m: &Memo) -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let Some(old) = m.tile else { return false };
    let on = match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_revalidate_on(&ON),
    };
    if !on {
        return false;
    }
    let full = if m.full == 0 { m.size } else { m.full };
    if m.size != full || m.dev == 0 || m.target < 0x10000 {
        return false;
    }
    let Some(now) = Tile::begin() else { return false };
    if now.mirrors != old.mirrors || vram_tiles::device_address_for(m.target, u64::from(full)) != Some(m.dev) || !now.current() {
        return false;
    }
    if super::blood::enabled() {
        super::blood::update_tile(w, m.words, now);
    } else {
        MEMO.with(|t| {
            if let Some(t) = t.borrow_mut().as_mut()
                && t[s][w].words == m.words
            {
                t[s][w].tile = Some(now);
            }
        });
    }
    count(C::TileRevalidated);
    true
}

#[cold]
fn init_host_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_MEMO_HOST_REVALIDATE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_STAMP_MEMO_HOST_REVALIDATE` on this thread.
    pub(super) static TEST_HOST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[inline]
fn host_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HOST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_host_on(&ON),
    }
}

/// Two views within 4 MiB are taken for views of one import.
const WINDOW_SHIFT: u32 = 22;

/// Whether this thread's readdressed views come in runs over one import.
///
/// The covered check costs about a third of the resolve but leaves nothing for the next view, while the resolve fills
/// this thread's import ranges, which answer the views after it without a guard. So single views are better checked
/// and runs of three or more better resolved.
#[derive(Clone, Copy)]
struct Runs {
    window: u64,
    near: u8,
}

impl Runs {
    const START: Self = Self { window: u64::MAX, near: 0 };

    /// The next view: `answered` = this thread's ranges held it. Runs of three keep the score where it is.
    #[inline]
    fn next(self, target: u64, answered: bool) -> Self {
        let window = target >> WINDOW_SHIFT;
        let near = if answered || window == self.window { (self.near + 1).min(8) } else { self.near.saturating_sub(2) };
        Self { window, near }
    }

    #[inline]
    fn resolve(self) -> bool {
        self.near >= 4
    }
}

thread_local! {
    static RUNS: std::cell::Cell<Runs> = const { std::cell::Cell::new(Runs::START) };
    /// Lazily boxed negative cache of `(target, want)` proven unowned under an even `tiles_gen`.
    static UNOWNED: std::cell::RefCell<Option<Box<[Unowned]>>> = const { std::cell::RefCell::new(None) };
}

const UNOWNED_BITS: u32 = 10;
const UNOWNED_LEN: usize = 1 << UNOWNED_BITS;

#[repr(C)]
#[derive(Clone, Copy)]
struct Unowned {
    target: u64,
    want: u64,
    tiles_gen: u64,
}

const _: () = assert!(std::mem::size_of::<Unowned>() == std::mem::size_of::<victory_blood::stamp_v3::V3UnownedEntry>());

/// Calls `f` with a read-only pointer to this thread's 1,024-entry `UNOWNED` cache
/// and the sampled even `tiles_gen` (null when disabled, unpublished, or unallocated).
#[inline]
pub(super) fn with_unowned_snapshot<R>(
    f: impl FnOnce(*const victory_blood::stamp_v3::V3UnownedEntry, u64) -> R,
) -> R {
    if !vram_tiles::enabled() {
        return f(std::ptr::null(), u64::MAX);
    }
    with_unowned_snapshot_at(vram_tiles::generation(), f)
}

/// [`with_unowned_snapshot`] using an already-sampled `tiles_gen` (`u64::MAX` when unavailable).
#[inline]
pub(super) fn with_unowned_snapshot_at<R>(
    g: u64,
    f: impl FnOnce(*const victory_blood::stamp_v3::V3UnownedEntry, u64) -> R,
) -> R {
    if g & 1 != 0 {
        return f(std::ptr::null(), u64::MAX);
    }
    UNOWNED.with(|c| {
        let guard = c.borrow();
        let ptr = guard
            .as_deref()
            .filter(|tab| tab.len() == UNOWNED_LEN)
            .map_or(std::ptr::null(), |tab| tab.as_ptr().cast());
        f(ptr, g)
    })
}

#[inline]
pub(super) fn host_reval_enabled() -> bool {
    host_on()
}

impl Unowned {
    const EMPTY: Self = Self { target: 0, want: 0, tiles_gen: u64::MAX };
}

#[inline]
fn unowned_idx(target: u64, want: u64) -> usize {
    let h = target.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ want.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> (64 - UNOWNED_BITS)) as usize
}

/// Forgets this thread's negative `vram_tiles::owns` cache (tests).
#[cfg(test)]
pub(super) fn clear_unowned_cache() {
    UNOWNED.with(|c| *c.borrow_mut() = None);
}

#[inline]
fn store_unowned(idx: usize, target: u64, want: u64, g_before: u64) {
    UNOWNED.with(|c| {
        let mut guard = c.borrow_mut();
        let tab = guard.get_or_insert_with(|| vec![Unowned::EMPTY; UNOWNED_LEN].into_boxed_slice());
        tab[idx] = Unowned { target, want, tiles_gen: g_before };
    });
}

/// Returns `true` iff `[target, target + want)` is not owned by any live VRAM tile.
/// Caches negative answers per `(target, want, tiles_gen)` while `tiles_gen` is even,
/// avoiding `arc_swap` + `EytzRanges::overlaps_one` on repeated `revalidate_host` calls.
#[inline]
pub(super) fn owns_none_cached(target: u64, want: u64) -> bool {
    if want == 0 || !vram_tiles::enabled() {
        return true;
    }
    owns_none_cached_with_gen(target, want, vram_tiles::generation())
}

/// [`owns_none_cached`] reusing an already-sampled `g_before` (`vram_tiles::generation()`).
#[inline]
pub(super) fn owns_none_cached_with_gen(target: u64, want: u64, g_before: u64) -> bool {
    if want == 0 || g_before == u64::MAX {
        return true;
    }
    if g_before & 1 != 0 {
        return !vram_tiles::owns(target, want);
    }
    let idx = unowned_idx(target, want);
    let hit = UNOWNED.with(|c| {
        let guard = c.borrow();
        let Some(tab) = guard.as_deref() else { return false };
        let e = tab[idx];
        e.tiles_gen == g_before && e.target == target && e.want == want
    });
    if hit {
        return true;
    }
    let v5 = super::super::table_stamp_v2::v5::enabled();
    if v5 && super::super::table_stamp_v2::v5::granules_unowned_hit(target, want, g_before) {
        // Populate exact L1 entry so Blood `stamp_v4` stays inline on subsequent scans.
        store_unowned(idx, target, want, g_before);
        return true;
    }
    if v5 && super::super::table_stamp_v2::v5::probe_single_granule(target, want, g_before) == Some(true) {
        if vram_tiles::generation() == g_before {
            store_unowned(idx, target, want, g_before);
        }
        return true;
    }
    if vram_tiles::owns(target, want) {
        return false;
    }
    if vram_tiles::generation() == g_before {
        store_unowned(idx, target, want, g_before);
    }
    true
}

/// `VICTORY_STAMP_MEMO_HOST_REVALIDATE` (default on, `=0` = old): a fixed host address asked at an older generation is
/// kept when the import tables still give the same address for the whole view.
///
/// Every retire of any import or tile (`note_import_retired`, which is told no range) expires every fixed record of
/// every thread, and nearly none of them moved (w237: 7.43 M readdresses, 0.13 M of them unfixed). Each went the whole
/// resolve: several read guards of the two tables, the room, the entry written whole. 58 of the 61 stalls the stamp
/// watchdog named in w237's table stamps were in that phase.
///
/// `gens` was read before this. The answer is the resolve's own (it leaves a covered view where it is), and what the
/// resolve does besides is kept: the promotion request of a buffer view, and `keep_whole` (a shadow or tile seam inside
/// the view goes home first, which moves the address or a generation). A view that was cut, straddles two imports, has
/// a tile in it or lies in the tile window is the resolve's.
pub(super) fn revalidate_host(s: usize, w: usize, m: &Memo, gens: u64) -> bool {
    let full = if m.full == 0 { m.size } else { m.full };
    if m.gens == u64::MAX || m.tile.is_some() || m.size != full || m.dev == 0 || m.dev == m.target || !host_on() {
        return false;
    }
    if vram_tiles::is_window_bda(m.dev) {
        reval_flight::note_window_bda_skip();
        return false;
    }
    let len = u64::from(full);
    // (A texture view's size is 0: its own address must be covered.)
    let want = len.max(1);
    let v5 = super::super::table_stamp_v2::v5::enabled();
    let tiles_gen = if v5 && vram_tiles::enabled() { vram_tiles::generation() } else { u64::MAX };
    if m.keys[0] == 0 && (!v5 || super::super::table_stamp_v2::v5::should_request_promote(m.target, len, crate::frame::current(), tiles_gen)) {
        vram_tiles::maybe_request_promote(m.target, len);
    }
    // Nothing this view lies in changed (`retired`): no table is asked. An alias of a promoted page is named by no range.
    if super::retired::enabled()
        && super::retired::unchanged_since(m.target, want, m.gens)
        && (if v5 { owns_none_cached_with_gen(m.target, want, tiles_gen) } else { owns_none_cached(m.target, want) })
    {
        renew(s, w, m, gens);
        count(C::RetireScoped);
        return true;
    }
    // This thread's last import ranges first: no guard, and what `stamp_device_address` answers from as well.
    let span = crate::resource::host_span(m.target, want);
    let runs = RUNS.get().next(m.target, span.is_some());
    RUNS.set(runs);
    let dev = match span {
        None if runs.resolve() => return false,
        Some(span) => Some(span.device + (m.target - span.start)),
        None => {
            use super::super::stamp_stall::{Phase, table_phase};
            let _phase = table_phase(Phase::Revalidate, m.target);
            let unowned = if v5 { owns_none_cached_with_gen(m.target, want, tiles_gen) } else { owns_none_cached(m.target, want) };
            if unowned {
                let dev = crate::resource::covered_device_address(m.target, want);
                if dev != Some(m.dev) {
                    reval_flight::note_moved_skip();
                    return false;
                }
                vram_tiles::keep_whole(m.target, len);
                dev.filter(|_| owns_none_cached(m.target, want))
            } else if reval_flight::run_or_wait(m.target, len, || vram_tiles::keep_whole(m.target, len)) {
                crate::resource::covered_device_address(m.target, want).filter(|_| owns_none_cached(m.target, want))
            } else {
                return false;
            }
        }
    };
    if dev != Some(m.dev) {
        return false;
    }
    renew(s, w, m, gens);
    count(C::HostRevalidated);
    true
}

/// Inline scoped-retire validation for `VICTORY_TABLE_STAMP_V2=1` batch scans.
/// Caller MUST have loaded `cur_gens` with `Acquire` before invoking this.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn renew_scoped_batch_at(
    target: u64,
    size: u32,
    full: u32,
    dev: u64,
    gens: u64,
    has_keys: bool,
    frame: u64,
    tiles_gen: u64,
) -> bool {
    let full_len = if full == 0 { size } else { full };
    if gens == u64::MAX || size != full_len || dev == 0 || dev == target || !host_on() {
        return false;
    }
    let len = u64::from(full_len);
    let want = len.max(1);
    let v5 = super::super::table_stamp_v2::v5::enabled();
    let tg = if v5 && tiles_gen != u64::MAX {
        tiles_gen
    } else if vram_tiles::enabled() {
        vram_tiles::generation()
    } else {
        u64::MAX
    };
    if !super::retired::enabled()
        || !super::retired::unchanged_since(target, want, gens)
        || vram_tiles::is_window_bda(dev)
        || !(if v5 { owns_none_cached_with_gen(target, want, tg) } else { owns_none_cached(target, want) })
    {
        return false;
    }
    if !has_keys && (!v5 || super::super::table_stamp_v2::v5::should_request_promote(target, len, frame, tg)) {
        vram_tiles::maybe_request_promote(target, len);
    }
    true
}

/// The record's address is good at generation `gens`.
fn renew(s: usize, w: usize, m: &Memo, gens: u64) {
    crate::placement::note_stamp(false, u64::from(m.size));
    if super::blood::enabled() {
        super::blood::update_gens(w, m.words, gens);
    } else {
        MEMO.with(|t| {
            if let Some(t) = t.borrow_mut().as_mut()
                && t[s][w].words == m.words
            {
                t[s][w].gens = gens;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::EMPTY;

    #[test]
    fn runs_of_views_are_resolved_and_single_views_are_checked() {
        let resolved = |run: u64| {
            let (mut r, mut n) = (Runs::START, 0);
            for i in 0..600u64 {
                // A resolve fills the ranges, so the rest of its run is answered.
                let answered = i % run != 0 && n > 0 && r.resolve();
                r = r.next((i / run) << WINDOW_SHIFT, answered);
                n += u32::from(!answered && r.resolve());
            }
            n
        };
        assert_eq!((resolved(1), resolved(2)), (0, 0));
        assert!(resolved(8) >= 74, "{} of 75 runs", resolved(8));
    }

    #[test]
    fn tile_proof_expires_on_publish_or_mirror_change() {
        let t = Tile::for_test();
        assert!(t.matches(42, 3));
        assert!(!t.matches(43, 3));
        assert!(!t.matches(44, 3));
        assert!(!t.matches(42, 4));
        assert!(!Tile { generation: 43, mirrors: 3 }.matches(43, 3));
    }

    #[test]
    fn only_a_matching_full_import_restores_host_reuse() {
        use crate::resource::{hold_import, retire_imports};
        let _serial = crate::test_serial::lock();
        super::super::clear();
        let base = 0x6d00_0000_0000;
        let dev = 0xd000_0000_0000;
        hold_import(base, 4096, 8, dev);
        let m = Memo { target: base, words: [3, 5], size: 64, ..EMPTY };
        super::super::l1_put(0, m);
        let tile = Tile { generation: vram_tiles::generation(), mirrors: crate::resource::tables_generation().0 };
        let cached = || {
            if super::super::blood::enabled() {
                super::super::blood::lookup(m.words).unwrap().1
            } else {
                MEMO.with(|t| t.borrow().as_ref().unwrap()[0][0])
            }
        };
        for (addr, len) in [(dev, 32), (dev + 1, 64), (0, 64), (base, 64)] {
            settle(0, 0, &m, 12, addr, len, Some(tile));
            assert_eq!(cached().gens, u64::MAX);
        }
        settle(0, 0, &m, 12, dev, 64, Some(Tile { generation: tile.generation + 2, ..tile }));
        assert_eq!(cached().gens, u64::MAX);
        settle(0, 0, &m, 12, dev, 64, Some(tile));
        assert_eq!((cached().dev, cached().gens), (dev, 12));
        assert!(cached().tile.is_none());
        retire_imports(base, base + 4096);
        super::super::clear();
    }

    #[test]
    fn move_clears_tile_proof_and_preserves_cache_line_budget() {
        let t = Tile::for_test();
        let m = Memo { tile: Some(t), ..EMPTY };
        assert!(moved(&m, 123, 32, 7).tile.is_none());
        assert_eq!(std::mem::size_of::<Memo>(), 128);
    }

    #[test]
    fn unowned_cache_hits_same_gen_and_invalidates_on_publish() {
        let _serial = crate::test_serial::lock();
        clear_unowned_cache();
        let addr = 0x7c00_0000_0000u64;
        let want = 4096u64;
        if !vram_tiles::enabled() {
            assert!(owns_none_cached(addr, want));
            return;
        }
        let g0 = vram_tiles::generation();
        assert_eq!(g0 & 1, 0);
        assert!(owns_none_cached(addr, want));
        // Cached entry matches exact (addr, want, g0).
        let idx = unowned_idx(addr, want);
        UNOWNED.with(|c| {
            let guard = c.borrow();
            let e = guard.as_deref().expect("cached")[idx];
            assert_eq!((e.target, e.want, e.tiles_gen), (addr, want, g0));
        });
        // An in-flight publish (odd generation) must not match or overwrite the entry.
        vram_tiles::test_begin_publish();
        assert!(owns_none_cached(addr + 0x1000, want));
        UNOWNED.with(|c| {
            let guard = c.borrow();
            let tab = guard.as_deref().expect("table");
            assert_ne!(tab[unowned_idx(addr + 0x1000, want)].tiles_gen, g0 + 1);
        });
        // Completing the publish advances tiles_gen, expiring the old entry.
        vram_tiles::test_end_publish();
        let g1 = vram_tiles::generation();
        assert!(g1 > g0 && g1 & 1 == 0);
        assert!(owns_none_cached(addr, want));
        UNOWNED.with(|c| {
            let guard = c.borrow();
            let e = guard.as_deref().expect("cached")[idx];
            assert_eq!((e.target, e.want, e.tiles_gen), (addr, want, g1));
        });
        clear_unowned_cache();
    }
}
