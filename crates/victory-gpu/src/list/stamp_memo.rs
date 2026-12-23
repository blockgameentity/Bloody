//! What a descriptor record stamps, remembered per thread (`VICTORY_STAMP_MEMO`, on by default;
//! `=0` turns it off).
//!
//! `dl1`: 428k `stamp_slot` calls a frame, 512 ms of them on one title thread (`guest-32`,
//! `Set*RootDescriptorTable`), for far fewer distinct views. The title fills a root table whole
//! right before it binds it, in a transient page (vodka `tablefill.rs`), by copying records out of
//! its heap, which the heap scan has stamped already; and a table scan reads on past the table into
//! the page's older tables (up to 256 slots). So nearly every slot a scan looks at holds a record
//! seen before, often with its stamp words already in place.
//!
//! A constant view or a view of placed memory is named whole by its record words (`descriptor`:
//! kinds `CONSTANT`/`PLACED`, immutable for given words), so what its stamp writes -- the buffer's
//! device address, the size, the stride or the texture slot -- is a function of the words, except
//! for what this keeps checking on every hit:
//! - the device address is reused only while the mirror and import tables are unwritten since it
//!   was resolved ([`crate::resource::tables_generation`], the rule `import_cache` already relies
//!   on) and only when its import covered the whole view; otherwise it is asked again
//!   ([`crate::resource::stamp_device_address`], which also makes a missing import as before);
//! - a texture slot holds while its texture keys were not retired
//!   ([`super::table_shared::key_epoch`]), the key is not dirty, and only for the frame it was
//!   found in: the first stamp of a frame goes the whole way (residency touch, CPU-rewritten and
//!   stale checks, as before; a texture the CPU may rewrite in place is checked there);
//! - a stamp that saw a texture retire while it ran is not remembered.
//!
//! A hit checks the slot still holds the record, writes the stamp words only if the slot does not
//! hold them already (the same CAS writes), and notes the slot in `stamp_index` / `heap_owners`
//! exactly as a full stamp does. Storage textures, structure views, textures the title `Map`s
//! and owed or retried stamps are never remembered. Counters: `stamp_memo.*` in `counters-*.json`.
//!
//! Views of resource objects (kind 0, `View::Shader`/`Unordered`: a table entry that the title's
//! release of the resource frees) were left out too, and were 942k of `b10`'s 1.25M full stamps.
//! A resource's memory and description never change while it lives, so their stamp is a function
//! of the entry, which holds while the entry was not freed since
//! ([`crate::descriptor::entry_frees`], read before the view is looked up; checked on every hit
//! without a lock): a buffer view as a constant view, a sampled texture as a placed one (its
//! resource is the key: retire count, dirty mark, the frame rule that keeps the residency touch,
//! the stale check and the mapped-glyph refresh once a frame). `VICTORY_STAMP_MEMO_KIND0=0`
//! leaves them out again (counted as `kind0`).

use std::cell::RefCell;
#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::AtomicU64;
#[cfg(test)]
use std::sync::atomic::Ordering::Relaxed;

use super::stamp::Stamp;

#[path = "stamp_memo_counts.rs"]
mod counts;
use counts::{C, count, count_add};
#[cfg(test)]
pub(super) use counts::{N, totals};

#[path = "stamp_memo_blood.rs"]
pub(in crate::list) mod blood;

// Sets of two: `policy::l1_mask() + 1` of them (default 8192: 16k records a thread, ~1.5 MiB).

/// Two cache lines, the first holding what a hit checks (tag, frees, flags, keys, epochs, frame, gens),
/// the second what it stamps: a set of two is 256 aligned bytes, so a lookup touches the lines it needs
/// and `stamp_memo_prefetch` knows where they are (w103: a live hit cost ~1 us against 75-110 ns in the bench,
/// the records of a world frame are cold in cache and each hit was ~3-4 dependent misses over a 112-byte
/// entry that straddled lines).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Memo {
    /// The record's `i` and generation (`[1..3]` of its words); generation `0` = empty.
    words: [u32; 2],
    /// A record of a table entry (kind 0): the entry's free count when it was looked up.
    frees: u32,
    has_target: bool,
    /// A placed texture the CPU may rewrite in place (`placed_volatile`, checked once a frame).
    volatile: bool,
    /// Placed texture: its address and the owner of its image (`[0, 0]` for a buffer).
    keys: [usize; 2],
    epochs: [u32; 2],
    frame: u64,
    /// Sum of the mirror and import table generations `dev` was resolved at (both only grow, so
    /// the sum moves when either does); `u64::MAX`: `dev` is asked again on every hit.
    gens: u64,
    /// Title address of the buffer (`0`: none).
    target: u64,
    // Second line.
    dev: u64,
    /// `heap_owners` note of a placed view (its address), `0` for a constant view.
    owner_note: u64,
    size: u32,
    /// The descriptor's length before `stamp_room` cut `size` to its range (`0`: the same as `size`).
    full: u32,
    word6: u32,
    /// Local only. Shared entries and slot witnesses cannot reuse a VRAM tile proof.
    tile: Option<address::Tile>,
    /// The texture slot part of `word6` (`0` for a buffer or the stand-in).
    tex: u32,
}

const EMPTY: Memo = Memo {
    words: [0; 2],
    target: 0,
    dev: 0,
    gens: u64::MAX,
    tile: None,
    size: 0,
    full: 0,
    word6: 0,
    tex: 0,
    has_target: false,
    keys: [0; 2],
    volatile: false,
    epochs: [0; 2],
    frame: 0,
    owner_note: 0,
    frees: 0,
};

thread_local! {
    static MEMO: RefCell<Option<Box<[[Memo; 2]]>>> = const { RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
    /// Tests: `Some(on)` overrides the shared level / the frame refresh on this thread.
    pub(super) static TEST_SHARED: Cell<Option<bool>> = const { Cell::new(None) };
    pub(super) static TEST_REFRESH: Cell<Option<bool>> = const { Cell::new(None) };
    pub(super) static TEST_HEAP: Cell<Option<bool>> = const { Cell::new(None) };
    pub(super) static TEST_TOUCH: Cell<Option<bool>> = const { Cell::new(None) };
    pub(super) static TOUCHED: Cell<u32> = const { Cell::new(0) };
}

#[path = "stamp_memo_shared.rs"]
mod shared;

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_MEMO").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Forgets this thread's memo (tests).
#[cfg(test)]
pub(super) fn clear() {
    MEMO.with(|m| *m.borrow_mut() = None);
    blood::clear();
    prefetch::clear_handoff();
    shared::clear();
    for w in &UNINDEXED {
        w.store(0, Relaxed);
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_STAMP_MEMO_KIND0` on this thread.
    pub(super) static TEST_KIND0: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether records of table entries (kind 0) are remembered (`VICTORY_STAMP_MEMO_KIND0`, on).
#[inline]
fn kind0_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_KIND0.with(Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_kind0_enabled(&ON),
    }
}

#[cold]
fn init_kind0_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_MEMO_KIND0").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether record `words` names its view whole (constant or placed), or names a table entry
/// whose frees are watched (kind 0).
fn memoable(words: [u32; 3]) -> bool {
    match words[2] >> 30 {
        1 | 2 => true,
        0 => kind0_enabled(),
        _ => false,
    }
}

fn set(words: [u32; 3]) -> usize {
    let h = (u64::from(words[1]) | u64::from(words[2]) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 40) as usize & policy::l1_mask()
}

/// Bumped whenever an import is retired/displaced/moved (`heap_roots::on_import_retired`),
/// so unrelated import additions do not trigger `Readdress` misses for already-covered views.
static RETIRED_GEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn note_import_retired() {
    RETIRED_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

pub(in crate::list) fn gens_now() -> u64 {
    let (mirrors, _) = crate::resource::tables_generation();
    mirrors.wrapping_add(RETIRED_GEN.load(std::sync::atomic::Ordering::Acquire))
}

/// Puts `memo` first in set `s` of this thread's level (newest first; the same record replaces itself).
fn l1_put(s: usize, memo: Memo) {
    if blood::enabled() {
        blood::put(&memo);
        return;
    }
    prefetch::invalidate_handoff_key(prefetch::pack_key(memo.words));
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        let t = m.get_or_insert_with(|| vec![[EMPTY; 2]; policy::l1_mask() + 1].into_boxed_slice());
        let pair = &mut t[s];
        if pair[0].words != memo.words {
            if pair[0].words != [0; 3] {
                prefetch::invalidate_handoff_key(prefetch::pack_key(pair[0].words));
            }
            if pair[1].words != [0; 3] {
                prefetch::invalidate_handoff_key(prefetch::pack_key(pair[1].words));
            }
            pair[1] = pair[0];
        }
        pair[0] = memo;
    });
}

#[path = "stamp_memo_address.rs"]
mod address;
#[cfg(test)]
use address::moved;

/// The stamp of `words` into `slot` from this thread's memo, or `None` (the
/// caller stamps the whole way and may keep the result with a [`Fill`]).
pub(super) fn hit(slot: u64, words: [u32; 3], heap: Option<usize>) -> Option<Stamp> {
    if !enabled() {
        return None;
    }
    let kind = words[2] >> 30;
    let kind0 = kind == 0;
    if !(matches!(kind, 1 | 2) || (kind0 && kind0_enabled())) {
        count(C::Kind0);
        return None;
    }
    let key = [words[1], words[2]];
    let use_blood = blood::enabled();
    let mut cached_set = usize::MAX;
    let found = match prefetch::take_handoff(key, use_blood) {
        Some((s, w, m)) => {
            if !use_blood {
                cached_set = s;
            }
            Some((w, m))
        }
        None if use_blood => blood::lookup(key),
        None => {
            let s = set(words);
            cached_set = s;
            MEMO.with(|t| t.borrow().as_ref().and_then(|t| t[s].iter().position(|m| m.words == key).map(|w| (w, t[s][w]))))
        }
    };
    let mut get_set = || {
        if cached_set == usize::MAX {
            cached_set = set(words);
        }
        cached_set
    };
    // Another thread's stamp of this record (`stamp_memo_shared`): taken into this thread's level.
    let found = found.or_else(|| {
        let m = if shared::enabled() { shared::get(key)? } else { return None };
        let s = if use_blood { 0 } else { get_set() };
        l1_put(s, m);
        count(C::Shared);
        Some((0, m))
    });
    let Some((w, mut m)) = found else {
        count(C::MissAbsent);
        return None;
    };
    // A table entry freed since (its resource released): the record names no view now, or
    // another one; the whole stamp says which.
    if kind0 && crate::descriptor::entry_frees(words[1]) != m.frees {
        count(C::MissEntry);
        return None;
    }
    let k0 = m.keys[0];
    if k0 != 0 {
        let k1 = m.keys[1];
        if crate::target::is_dirty(k0) || (k1 != 0 && crate::target::is_dirty(k1)) {
            count(C::MissKey);
            return None;
        }
        if super::table_shared::key_epoch(k0) != m.epochs[0]
            || (k1 != 0 && super::table_shared::key_epoch(k1) != m.epochs[1])
        {
            count(C::MissKey);
            return None;
        }
        let now = crate::frame::current();
        if m.frame != now {
            // The first stamp of a frame touches the texture (residency); only one the CPU may
            // rewrite, or with a remake pending, has to go the whole way.
            if !refresh_frame(&m) {
                count(C::MissFrame);
                return None;
            }
            m.frame = now;
            if use_blood {
                blood::update_frame(w, m.words, now);
            } else {
                let s = get_set();
                MEMO.with(|t| {
                    if let Some(t) = t.borrow_mut().as_mut()
                        && t[s][w].words == m.words
                    {
                        t[s][w].frame = now;
                    }
                });
            }
            if shared::enabled() {
                shared::put(&m);
            }
            count(C::Refreshed);
        }
        super::table_shared::note_texture(k0, m.volatile);
        if k1 != 0 {
            super::table_shared::note_texture(k1, m.volatile);
        }
    }
    let since = super::stamp_index::epoch();
    let mut size = m.size;
    let dev = if m.target < 0x10000 {
        0
    } else if m.tile.is_some_and(address::Tile::current) {
        count(C::TileReuse);
        m.dev
    } else if m.gens != u64::MAX && m.gens == gens_now() {
        m.dev
    } else if {
        let s = if use_blood { 0 } else { get_set() };
        address::revalidate(s, w, &m)
    } {
        m.dev
    } else {
        count(C::Readdress);
        if m.gens == u64::MAX {
            // Never kept as fixed (no covering import of the same address, a tile-window address):
            // asked again on every hit.
            count(C::ReaddressUnfixed);
        }
        let g = gens_now();
        let tile = address::Tile::begin();
        let full = if m.full != 0 { m.full } else { m.size };
        let resolve = || crate::resource::stamp_device_address(m.target, u64::from(full));
        let raw = if m.keys[0] != 0 { crate::phys::vram_tiles::without_promotion(resolve) } else { resolve() };
        let dev = if raw == m.target && super::stamp::live_vulkan() { 0 } else { raw };
        // The tables moved: the range's room may have too (`stamp_room`).
        size = super::stamp_room::stamped_len(Some(m.target), dev, full);
        let s = if use_blood { 0 } else { get_set() };
        address::settle(s, w, &m, g, dev, size, tile);
        dev
    };
    // A reused address names the copy the stamp chose then: still a reference to it.
    if dev != 0 && m.target >= 0x10000 && crate::phys::vram_tiles::coherent::observing() {
        crate::phys::vram_tiles::coherent::observe_stamp(m.target, u64::from(size), dev);
    }
    // The title may have rewritten the slot meanwhile (as the full stamp checks).
    if crate::descriptor::record_at(slot) != Some(words) {
        return Some(Stamp::Nothing);
    }
    // The indexes that send a slot back to be stamped again (an evicted texture, a retired
    // import) serve the heap scan: a root table's slot is stamped again at its next bind, and a
    // retire over `UNINDEXED` makes cached tables stale (`stamp_index::take_and_reopen`). Leaving
    // `!in_heap` slots out of `stamp_index` avoids shard-lock and BTree/FxHashMap churn for
    // transient root-table stamps.
    let in_heap = super::heap_transient::indexed(slot);
    if m.owner_note != 0 && in_heap {
        super::heap_owners::note(slot, m.owner_note);
    }
    if super::stamp_cas::holds(slot, dev, size, m.word6) {
        if in_heap {
            let target = if m.target >= 0x10000 { m.target } else { 0 };
            super::stamp_index::note_dev(slot, target, dev, size, since);
        } else if m.target >= 0x10000 {
            super::stamp_index::note_unindexed_dev(slot, m.target, dev, size, since);
        }
        count(C::Unwritten);
    } else {
        let addr_word = if m.has_target && m.tex == 0 && !matches!(kind, 1 | 2) {
            crate::resource::title_stamp::word(m.target, dev, u64::from(size))
        } else {
            dev
        };
        if !super::stamp::write_changed(slot, addr_word, size, m.word6) {
            super::stamp::REFUSED_UNSEALED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(Stamp::Nothing);
        }
        super::stamp::note_stamped(slot, dev, size, m.has_target.then_some(m.target), since);
    }
    count(C::Hit);
    if kind0 {
        count(C::Kind0Hit);
    }
    if super::stamp::missing_buffer(m.target, dev, size, m.tex) {
        return Some(Stamp::Retry);
    }
    // A heap slot of a buffer view also goes to the bindless mirror, as the whole stamp ends (`stamp_slot_inner`).
    if let Some(i) = heap {
        count(C::HeapHit);
        if m.tex == 0 && m.keys[0] == 0 && m.has_target && m.target != dev && !super::heap_roots::heap_stamp::mirror_buffer(i, dev, size) {
            return Some(Stamp::Retry);
        }
    }
    Some(if dev != 0 || m.tex != 0 || !m.has_target { Stamp::Done } else { Stamp::Nothing })
}

#[path = "stamp_memo_policy.rs"]
mod policy;
#[path = "stamp_memo_prefetch.rs"]
pub(in crate::list) mod prefetch;
pub(in crate::list) use policy::{NoPeek, Peek, Stale, heap_enabled, peek, refresh_keys};
use policy::refresh_frame;

pub(in crate::list) use unindexed::{note_unindexed_range, take_unindexed};
#[path = "stamp_unindexed.rs"]
mod unindexed;
#[cfg(test)]
use unindexed::{GRANULE, GRANULES, UNINDEXED, note_unindexed};

/// What a full stamp found, gathered as it goes, kept by [`Fill::keep`].
pub(super) struct Fill {
    on: bool,
    words: [u32; 3],
    keys_gen: u64,
    gens: u64,
    target: u64,
    has_target: bool,
    size: u32,
    full: u32,
    dev: u64,
    keys: [usize; 2],
    volatile: bool,
    /// A kind-0 record: its entry's free count, read before the view was looked up.
    frees: u32,
    refused: bool,
    /// The caller knows the answer to the `fixed` question (`stamp_cbv`: a run holds the view).
    fixed_hint: Option<bool>,
}

impl Fill {
    /// Before the stamp resolves anything: the generations its answers will be checked against.
    #[inline]
    pub(super) fn begin(words: [u32; 3]) -> Fill {
        let kind = words[2] >> 30;
        let on = enabled() && match kind {
            1 | 2 => true,
            0 => kind0_enabled(),
            _ => false,
        };
        count([C::WholeEntry, C::WholeConstant, C::WholePlaced, C::WholeOther][kind as usize]);
        Fill {
            on,
            words,
            keys_gen: if on { super::table_shared::keys_generation() } else { 0 },
            gens: if on { gens_now() } else { u64::MAX },
            target: 0,
            has_target: false,
            size: 0,
            full: 0,
            dev: 0,
            keys: [0; 2],
            volatile: false,
            frees: if on && kind == 0 { crate::descriptor::entry_frees(words[1]) } else { 0 },
            refused: false,
            fixed_hint: None,
        }
    }

    /// The buffer the stamp names (`None`: no address) and the device address it resolved.
    pub(super) fn buffer(&mut self, target: Option<u64>, size: u32, dev: u64) {
        self.has_target = target.is_some();
        self.target = target.unwrap_or(0);
        self.size = size;
        self.dev = dev;
    }

    /// The covered address is the stamped one (a run of `stamp_cbv` holds the view): `keep` need not ask.
    pub(super) fn fixed(&mut self, yes: bool) {
        self.fixed_hint = Some(yes);
    }

    /// `stamp_room` cut the descriptor's `full` length to the stamped one: a hit that resolves the
    /// address again cuts `full` again, against the tables of then.
    pub(super) fn unclamped(&mut self, full: u32) {
        self.full = full;
    }

    /// A placed texture's slot: kept with its keys (address and image owner).
    pub(super) fn texture(&mut self, addr: u64, desc: &crate::resource::ResourceDesc) {
        if !self.on {
            return;
        }
        // One the CPU may rewrite is checked once a frame by the full stamp, which the frame
        // rule below keeps (`placed_volatile::rewritten` answers once a frame anyway).
        self.volatile = crate::pipeline::placed_volatile::checked(addr, desc);
        self.keys = [addr as usize, crate::hazard::placed_owner(addr, desc)];
    }

    /// The sampled texture of a resource object (kind 0) and the slot it was bound in: kept with
    /// the resource as its key, under the frame rule (once a frame the whole stamp touches it,
    /// takes a stale mark and refreshes a mapped glyph cache). Refused for no slot (the bind may
    /// succeed at the next stamp) and for a texture the title `Map`s (the CPU writes it any time;
    /// the whole stamp compares it every 4 ms).
    pub(super) fn resource_texture(&mut self, res: usize, slot: u32) {
        if !self.on {
            return;
        }
        if slot == 0 || crate::target::is_mapped(res) {
            self.refuse();
            return;
        }
        self.volatile = true;
        self.keys = [res, 0];
    }

    /// Something not a function of the words decided this stamp.
    pub(super) fn refuse(&mut self) {
        if self.on {
            self.refused = true;
        }
        self.on = false;
    }

    /// The stamp wrote `word6` (`tex`: its texture slot part) and noted `owner_note` in
    /// `heap_owners`: remembered for the next stamp of the same record on this thread.
    pub(super) fn keep(self, word6: u32, tex: u32, owner_note: Option<u64>) {
        if self.refused {
            count(C::Refused);
        }
        if !self.on || super::table_shared::keys_generation() != self.keys_gen {
            return;
        }
        let fixed = self.fixed_hint.unwrap_or_else(|| {
            self.target >= 0x10000
                && self.dev != 0
                && self.dev != self.target
                // (A texture view's size is 0: its own address must be covered.)
                && crate::resource::covered_device_address(self.target, u64::from(self.size.max(1))) == Some(self.dev)
        });
        let epochs = self.keys.map(|k| if k != 0 { super::table_shared::key_epoch(k) } else { 0 });
        let memo = Memo {
            words: [self.words[1], self.words[2]],
            target: self.target,
            dev: self.dev,
            gens: if fixed { self.gens } else { u64::MAX },
            tile: None,
            size: self.size,
            full: self.full,
            word6,
            tex,
            has_target: self.has_target,
            keys: self.keys,
            volatile: self.volatile,
            epochs,
            frame: crate::frame::current(),
            owner_note: owner_note.unwrap_or(0),
            frees: self.frees,
        };
        l1_put(set(self.words), memo);
        if shared::enabled() {
            shared::put(&memo);
        }
        count(C::Fill);
    }
}

#[cfg(test)]
#[path = "stamp_memo_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "stamp_memo_kind0_tests.rs"]
mod kind0_tests;

#[cfg(test)]
#[path = "stamp_kind0_bench.rs"]
mod kind0_bench;

#[cfg(test)]
#[path = "stamp_memo_bench.rs"]
mod bench;

#[cfg(test)]
#[path = "stamp_contention_bench.rs"]
mod contention_bench;
#[cfg(test)]
#[path = "stamp_prefetch_bench.rs"]
mod prefetch_bench;
#[cfg(test)]
#[path = "stamp_witness_bench.rs"]
mod witness_bench;
#[cfg(test)] #[path = "heap_transient_bench.rs"] mod transient_bench;
#[cfg(test)]
#[path = "stamp_witness_shared_bench.rs"]
mod witness_shared_bench;
#[cfg(test)]
#[path = "stamp_witness_live_bench.rs"]
mod witness_live_bench;
#[cfg(test)]
#[path = "stamp_memo_readdress_tests.rs"]
mod readdress_tests;

#[cfg(test)]
#[path = "table_slot_bench.rs"]
mod slot_bench;
#[cfg(test)]
#[path = "table_fixed_bench.rs"]
mod fixed_bench;

#[cfg(test)]
#[path = "stamp_whole_bench.rs"]
mod whole_bench;

#[cfg(test)]
#[path = "stamp_memo_shared_tests.rs"]
mod shared_tests;

#[cfg(test)]
#[path = "stamp_defer_tests.rs"]
mod defer_tests;

#[cfg(test)]
#[path = "stamp_defer_bench.rs"]
mod defer_bench;

#[cfg(test)]
#[path = "stamp_memo_stale_tests.rs"]
mod stale_tests;

#[cfg(test)]
#[path = "stamp_memo_blood_bench.rs"]
mod blood_bench;
