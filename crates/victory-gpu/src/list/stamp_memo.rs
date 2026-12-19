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

use std::cell::{Cell, RefCell};
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};

use super::stamp::Stamp;

/// Sets of two (16k records a thread, ~1.5 MiB).
const SETS: usize = 8192;

#[derive(Clone, Copy)]
struct Memo {
    /// The record's `i` and generation (`[1..3]` of its words); generation `0` = empty.
    words: [u32; 2],
    /// Title address of the buffer (`0`: none).
    target: u64,
    dev: u64,
    /// Sum of the mirror and import table generations `dev` was resolved at (both only grow, so
    /// the sum moves when either does); `u64::MAX`: `dev` is asked again on every hit.
    gens: u64,
    size: u32,
    /// The descriptor's length before `stamp_room` cut `size` to its range (`0`: the same as `size`).
    full: u32,
    word6: u32,
    /// The texture slot part of `word6` (`0` for a buffer or the stand-in).
    tex: u32,
    has_target: bool,
    /// Placed texture: its address and the owner of its image (`[0, 0]` for a buffer).
    keys: [usize; 2],
    /// A placed texture the CPU may rewrite in place (`placed_volatile`, checked once a frame).
    volatile: bool,
    epochs: [u32; 2],
    frame: u64,
    /// `heap_owners` note of a placed view (its address), `0` for a constant view.
    owner_note: u64,
    /// A record of a table entry (kind 0): the entry's free count when it was looked up.
    frees: u32,
}

const EMPTY: Memo = Memo {
    words: [0; 2],
    target: 0,
    dev: 0,
    gens: u64::MAX,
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
}

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_STAMP_MEMO").is_some_and(|v| v == "0"))
}

/// Forgets this thread's memo (tests).
#[cfg(test)]
pub(super) fn clear() {
    MEMO.with(|m| *m.borrow_mut() = None);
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
fn kind0_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_KIND0.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_STAMP_MEMO_KIND0").is_some_and(|v| v == "0"))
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

/// The entry free count a kind-0 record's stamp is checked against (`0` for other kinds).
fn frees_of(words: [u32; 3]) -> u32 {
    if words[2] >> 30 == 0 { crate::descriptor::entry_frees(words[1]) } else { 0 }
}

fn set(words: [u32; 3]) -> usize {
    let h = (u64::from(words[1]) | u64::from(words[2]) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 40) as usize & (SETS - 1)
}

/// Bumped whenever an import is retired/displaced/moved (`heap_roots::on_import_retired`),
/// so unrelated import additions do not trigger `Readdress` misses for already-covered views.
static RETIRED_GEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn note_import_retired() {
    RETIRED_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn gens_now() -> u64 {
    let (mirrors, _) = crate::resource::tables_generation();
    mirrors.wrapping_add(RETIRED_GEN.load(std::sync::atomic::Ordering::Acquire))
}

#[derive(Clone, Copy)]
enum C {
    Hit,
    Unwritten,
    Fill,
    MissAbsent,
    MissFrame,
    MissKey,
    Readdress,
    Kind0,
    MissEntry,
    Refused,
    Kind0Hit,
}
const N: usize = 11;
const NAMES: [&str; N] = ["hit", "unwritten", "fill", "miss_absent", "miss_frame", "miss_key", "readdress", "kind0", "miss_entry", "refused", "kind0_hit"];
static TOTALS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

thread_local! {
    static HERE: [Cell<u32>; N] = const { [const { Cell::new(0) }; N] };
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in NAMES.iter().zip(&TOTALS) {
        out.push((format!("stamp_memo.{name}"), v.load(Relaxed)));
    }
}

/// Counted per thread and added in batches (a shared counter per stamp is a
/// cache line every stamping thread writes).
fn count(c: C) {
    let i = c as usize;
    HERE.with(|h| {
        let n = h[i].get() + 1;
        if n < 256 {
            h[i].set(n);
        } else {
            h[i].set(0);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::counters::register_provider(fields));
            TOTALS[i].fetch_add(u64::from(n), Relaxed);
        }
    });
}

/// The counters so far, this thread's unflushed counts included (tests, bench).
#[cfg(test)]
pub(super) fn totals() -> [u64; N] {
    let mut out = [0; N];
    HERE.with(|h| {
        for i in 0..N {
            out[i] = TOTALS[i].load(Relaxed) + u64::from(h[i].get());
        }
    });
    out
}

/// The stamp of `words` into `slot` from this thread's memo, or `None` (the
/// caller stamps the whole way and may keep the result with a [`Fill`]).
pub(super) fn hit(slot: u64, words: [u32; 3]) -> Option<Stamp> {
    if !enabled() {
        return None;
    }
    if !memoable(words) {
        count(C::Kind0);
        return None;
    }
    let key = [words[1], words[2]];
    let s = set(words);
    let found = MEMO.with(|t| t.borrow().as_ref().and_then(|t| t[s].iter().position(|m| m.words == key).map(|w| (w, t[s][w]))));
    let Some((w, m)) = found else {
        count(C::MissAbsent);
        return None;
    };
    // A table entry freed since (its resource released): the record names no view now, or
    // another one; the whole stamp says which.
    let kind0 = words[2] >> 30 == 0;
    if kind0 && crate::descriptor::entry_frees(words[1]) != m.frees {
        count(C::MissEntry);
        return None;
    }
    if m.keys[0] != 0 {
        if m.frame != crate::frame::current() {
            count(C::MissFrame);
            return None;
        }
        for k in m.keys {
            if k != 0 && crate::target::is_dirty(k) {
                count(C::MissKey);
                return None;
            }
        }
        if m.keys.iter().zip(m.epochs).any(|(&k, e)| k != 0 && super::table_shared::key_epoch(k) != e) {
            count(C::MissKey);
            return None;
        }
        for k in m.keys {
            super::table_shared::note_texture(k, m.volatile);
        }
    }
    let since = super::stamp_index::epoch();
    let mut size = m.size;
    let dev = if m.target < 0x10000 {
        0
    } else if m.gens != u64::MAX && m.gens == gens_now() {
        m.dev
    } else {
        count(C::Readdress);
        let g = gens_now();
        let full = if m.full != 0 { m.full } else { m.size };
        let resolve = || crate::resource::stamp_device_address(m.target, u64::from(full));
        let raw = if m.keys[0] != 0 { crate::phys::vram_tiles::without_promotion(resolve) } else { resolve() };
        let dev = if raw == m.target && super::stamp::live_vulkan() { 0 } else { raw };
        // The tables moved: the range's room may have too (`stamp_room`).
        size = super::stamp_room::stamped_len(Some(m.target), dev, full);
        if m.gens != u64::MAX && dev == m.dev && size == m.size {
            MEMO.with(|t| {
                if let Some(t) = t.borrow_mut().as_mut()
                    && t[s][w].words == m.words
                {
                    t[s][w].gens = g;
                }
            });
        }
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
    let in_heap = super::heap_roots::in_heap(slot);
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
        if !super::stamp::write_changed(slot, dev, size, m.word6) {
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
    Some(if dev != 0 || m.tex != 0 || !m.has_target { Stamp::Done } else { Stamp::Nothing })
}

/// 4 KiB pages of title address space modulo prime 65521 (`1024 * 64` bits) that a root-table
/// slot left out of `stamp_index` names: a retire over one makes every cached table stale.
static UNINDEXED: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];
const GRANULE: u32 = 12;
const GRANULES: u64 = 65521;

pub(super) fn note_unindexed(target: u64) {
    let g = (target >> GRANULE) % GRANULES;
    let (word, bit) = (&UNINDEXED[(g >> 6) as usize], 1u64 << (g & 63));
    if word.load(Acquire) & bit == 0 {
        word.fetch_or(bit, SeqCst);
    }
}

/// Marks `target`, plus every 64 KiB tile spanned by `[target, target + byte_size)` when `dev`
/// lies in the `vram_tiles` sparse window so an interior tile demotion invalidates cached tables.
pub(super) fn note_unindexed_range(target: u64, byte_size: u32, dev: u64) {
    note_unindexed(target);
    if byte_size > 1 && crate::phys::vram_tiles::is_window_bda(dev) {
        let lo = target >> 16;
        let hi = (target.saturating_add(u64::from(byte_size) - 1) >> 16).min(lo.saturating_add(4095));
        for tile in (lo + 1)..=hi {
            note_unindexed(tile << 16);
        }
    }
}

fn any_unindexed_range(f: u64, l: u64) -> bool {
    let (w0, w1) = ((f >> 6) as usize, (l >> 6) as usize);
    let (lo, hi) = (!0u64 << (f & 63), !0u64 >> (63 - (l & 63)));
    if w0 == w1 {
        return UNINDEXED[w0].load(Acquire) & (lo & hi) != 0;
    }
    (UNINDEXED[w0].load(Acquire) & lo != 0)
        || UNINDEXED[w0 + 1..w1].iter().any(|w| w.load(Acquire) != 0)
        || (UNINDEXED[w1].load(Acquire) & hi != 0)
}

/// Whether a table slot left out of `stamp_index` may name an address in `start..end`; if so
/// every mark is cleared (the caller then makes every cached table stale, so each is stamped
/// again at its next bind and marks again). Cleared before the caller's bump: a stamp after the
/// clear keeps its mark, one before it belongs to a table the bump makes stale.
pub(super) fn take_unindexed(start: u64, end: u64) -> bool {
    if end <= start {
        return false;
    }
    let (first, last) = (start >> GRANULE, (end - 1) >> GRANULE);
    let any = if last - first >= GRANULES - 1 {
        UNINDEXED.iter().any(|w| w.load(Acquire) != 0)
    } else {
        let (f, l) = (first % GRANULES, last % GRANULES);
        if f <= l { any_unindexed_range(f, l) } else { any_unindexed_range(f, GRANULES - 1) || any_unindexed_range(0, l) }
    };
    if any {
        for w in &UNINDEXED {
            w.store(0, Release);
        }
    }
    any
}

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
}

impl Fill {
    /// Before the stamp resolves anything: the generations its answers will be checked against.
    pub(super) fn begin(words: [u32; 3]) -> Fill {
        let on = enabled() && memoable(words);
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
            frees: if on { frees_of(words) } else { 0 },
            refused: false,
        }
    }

    /// The buffer the stamp names (`None`: no address) and the device address it resolved.
    pub(super) fn buffer(&mut self, target: Option<u64>, size: u32, dev: u64) {
        self.has_target = target.is_some();
        self.target = target.unwrap_or(0);
        self.size = size;
        self.dev = dev;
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
        let fixed = self.target >= 0x10000
            && self.dev != 0
            && self.dev != self.target
            // (A texture view's size is 0: its own address must be covered.)
            && crate::resource::device_address_covered(self.target, u64::from(self.size.max(1))).is_some_and(|(d, _)| d == self.dev);
        let epochs = self.keys.map(|k| if k != 0 { super::table_shared::key_epoch(k) } else { 0 });
        let memo = Memo {
            words: [self.words[1], self.words[2]],
            target: self.target,
            dev: self.dev,
            gens: if fixed { self.gens } else { u64::MAX },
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
        MEMO.with(|m| {
            let mut m = m.borrow_mut();
            let t = m.get_or_insert_with(|| vec![[EMPTY; 2]; SETS].into_boxed_slice());
            let pair = &mut t[set(self.words)];
            // Newest first; the same record replaces itself.
            if pair[0].words != memo.words {
                pair[1] = pair[0];
            }
            pair[0] = memo;
        });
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
mod readdress_tests {
    use super::*;
    use crate::descriptor::View;
    use crate::list::stamp::stamp_slot;
    use crate::resource::{hold_import, retire_imports};

    #[test]
    fn unrelated_import_additions_do_not_cause_readdress_misses() {
        let _serial = crate::test_serial::lock();
        TEST_ON.with(|t| t.set(Some(true)));
        clear();
        let base = 0x6900_0000_0000u64;
        let other = 0x6a00_0000_0000u64;
        hold_import(base, 1 << 20, 3, 0xd900_0000_0000);
        let mut buf = [[0u64; 4]; 3];
        let sa = ((buf.as_ptr() as u64 + 31) & !31);
        let sb = sa + 32;
        crate::descriptor::test_record(sa, View::Constant(base + 0x100, 0x40));
        crate::descriptor::test_record(sb, View::Constant(base + 0x100, 0x40));
        assert_eq!(stamp_slot(sa), Stamp::Done);

        // Adding an unrelated import must NOT trigger a Readdress miss on subsequent memo hits.
        let before = totals();
        hold_import(other, 1 << 20, 4, 0xda00_0000_0000);
        assert_eq!(stamp_slot(sb), Stamp::Done);
        let after_add = totals();
        assert_eq!(after_add[C::Hit as usize] - before[C::Hit as usize], 1);
        assert_eq!(after_add[C::Readdress as usize] - before[C::Readdress as usize], 0);

        // Retiring base's import DOES trigger Readdress via note_import_retired().
        retire_imports(base, base + (1 << 20));
        hold_import(base, 1 << 20, 5, 0xdb00_0000_0000);
        assert_eq!(stamp_slot(sb), Stamp::Done);
        let after_retire = totals();
        assert_eq!(after_retire[C::Readdress as usize] - after_add[C::Readdress as usize], 1);
        let addr = unsafe { ((sb + 16) as *const u64).read() };
        assert_eq!(addr, 0xdb00_0000_0100);

        retire_imports(base, base + (1 << 20));
        retire_imports(other, other + (1 << 20));
        clear();
        TEST_ON.with(|t| t.set(None));
    }
}
