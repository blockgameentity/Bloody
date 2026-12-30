//! The entries of tables the title's fill hook tells of (`VICTORY_TABLE_RECENT`, default on, `=0` = the big slot array;
//! runtime, no warm).
//!
//! Nearly every root table is one of these: filled in a ring buffer, bound once or twice, never seen again. w335 looked
//! 16M of them up in the big array and all but ~0.2M were misses. Each such miss read the first line of four 192-byte ways of
//! a 96 MiB array, cold; a refilled address (11M) also copied the dead entry with its textures and dropped it under a
//! compare-exchange, and the put after the stamp read the four ways again.
//!
//! An entry here is only good for the fill it was stamped from, and a fill record is only good for a few frames
//! (`table_fill::FRESH`), so a small array holds all that can still be answered. The set's one line holds each way's whole
//! key (table and fill generation): a look-up of a new fill reads that line and nothing else. The entries lie apart, two
//! lines each; the way the coming put will take is asked for while the stamp runs.
//!
//! What an entry answers is checked as before by the caller (`table_shared::check_fast`: write generation, meaning log,
//! texture epochs, the once-a-frame rule). An entry lost here (evicted sooner than there) is a stamp made again, never
//! another table's or another fill's answer. Entries with more textures than [`INLINE_TEX`] go to the map shards as ever.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::*, fence};

use super::super::table_shared::{Entry, Tex};
use super::{INLINE_TEX, WAYS};
use crate::sharded::Sharded;

/// 32,768 entries: four frames of ~8k stamped tables.
const DEFAULT_LOG2: u32 = 15;
/// The bits of a key that name the table (`table_fill` keeps tables below 2^40, 32-byte aligned).
const TABLE_BITS: u32 = 35;
const TABLE_MASK: u64 = (1 << TABLE_BITS) - 1;

static EVICTED: Sharded = Sharded::new();

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_TABLE_RECENT` on this thread.
    pub(in crate::list) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Tests: this thread uses only the first sets (0 = all).
    pub(in crate::list) static TEST_SETS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
pub(in crate::list) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static STATE: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(state: &AtomicU8) -> bool {
        let on = std::env::var_os("VICTORY_TABLE_RECENT").is_none_or(|v| v != "0");
        state.store(1 + u8::from(on), Relaxed);
        on
    }
    match STATE.load(Relaxed) {
        0 => init(&STATE),
        s => s == 2,
    }
}

/// The key of `table` filled as generation `fill` (`table_fill::fill_gen_at`): both whole, never 0.
#[inline]
fn key_of(table: u64, fill: u64) -> Option<u64> {
    (table >= 0x10000 && table & 31 == 0 && table >> 5 <= TABLE_MASK && fill != 0 && fill >> (64 - TABLE_BITS) == 0)
        .then_some(table >> 5 | fill << TABLE_BITS)
}

#[repr(C, align(64))]
struct Set {
    /// `0` = empty. Stored only by the holder of the way's sequence.
    keys: [AtomicU64; WAYS],
    /// The low half of each entry's frame.
    frames: [AtomicU32; WAYS],
}

#[repr(C, align(128))]
struct Body {
    seq: AtomicU32,
    /// The write generation of the stamp (`table_cache::write_gen_for`).
    digest: AtomicU32,
    key: AtomicU64,
    meaning_gen: AtomicU64,
    frame: AtomicU32,
    /// (`Entry::max` is not kept: only an entry checked by its bytes compares it.)
    len: AtomicU16,
    n_tex: AtomicU8,
    /// A bit a texture.
    volatile: AtomicU8,
    epochs: [AtomicU32; INLINE_TEX],
    tex: [AtomicU64; INLINE_TEX],
}

const _: () = assert!(
    std::mem::offset_of!(Set, keys) == 0
        && std::mem::offset_of!(Set, frames) == 32
        && size_of::<Set>() == 64
        && size_of::<Body>() == 128
        && INLINE_TEX == 8
        && WAYS == 4
);

/// What [`Recent::get`] found.
pub(super) enum Got {
    Entry(Entry, u64, usize, u32),
    /// The table is here, stamped from an earlier fill.
    Refilled,
    Absent,
}

pub(super) struct Recent {
    sets: &'static [Set],
    bodies: &'static [Body],
}

/// `n` all-zero values from the allocator's zeroed pages.
///
/// # Safety
/// All-zero bytes must be a valid `T`, and `T` must not be zero-sized.
unsafe fn zeroed<T>(n: usize) -> Box<[T]> {
    let layout = std::alloc::Layout::array::<T>(n).expect("array layout");
    // SAFETY: `n >= 1` values of non-zero size; the block has the layout `Box<[T]>` frees it with; the caller vouches for zeroes.
    unsafe {
        let p = std::alloc::alloc_zeroed(layout).cast::<T>();
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n))
    }
}

impl Recent {
    pub(super) fn new(log2: u32) -> Self {
        let n = 1usize << log2;
        // Under a block each, so on 2 MiB pages both share one mapping, the sets behind the bodies.
        // SAFETY: structs of atomic integers, valid as zero bytes.
        if let Some(all) = unsafe { victory_core::huge::zeroed_static::<Body>(n + n / WAYS / 2) } {
            let (bodies, rest) = all.split_at(n);
            // SAFETY: `n / WAYS / 2` bodies of 128 bytes are `n / WAYS` sets of 64 (asserted above), as aligned as a
            // body, zeroed, never freed, and nobody else holds them.
            let sets = unsafe { std::slice::from_raw_parts(rest.as_ptr().cast::<Set>(), n / WAYS) };
            return Self { sets, bodies };
        }
        // SAFETY: as above.
        unsafe { Self { sets: Box::leak(zeroed(n / WAYS)), bodies: Box::leak(zeroed(n)) } }
    }

    /// The bodies and the sets as addresses, `[start, end)`, when they share one mapping.
    fn span(&self) -> (usize, usize) {
        (self.bodies.as_ptr() as usize, self.sets.as_ptr_range().end as usize)
    }

    #[inline]
    fn set_of(&self, table: u64) -> usize {
        #[cfg(test)]
        if let n @ 1.. = TEST_SETS.with(std::cell::Cell::get) {
            return (table >> 5) as usize % n;
        }
        let x = table >> 5;
        ((x ^ (x >> 16)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (self.sets.len() - 1)
    }

    /// The entry of `table` stamped from fill `fill`, its fill generation, and where it lies.
    #[inline]
    pub(super) fn get(&self, table: u64, fill: u64, frame: u64) -> Got {
        let Some(key) = key_of(table, fill) else { return Got::Absent };
        let at = self.set_of(table);
        let set = &self.sets[at];
        if crate::list::roots::blood::enabled() {
            use victory_blood::root_args::{RecentProbe, recent_probe_raw};
            let probe = if victory_blood::table_store_v2::enabled() {
                // SAFETY: `Set` starts with `[AtomicU64; 4]` keys (32 B) followed by `[AtomicU32; 4]`
                // frames (16 B), asserted above. Relaxed concurrent reads are re-validated by `Body::read`.
                unsafe {
                    victory_blood::table_store_v2::recent4_probe_avx2_raw(
                        std::ptr::from_ref(set).cast::<u8>(),
                        key,
                        frame as u32,
                    )
                }
            } else {
                // SAFETY: `set.keys` and `set.frames` are fixed-size 4-element arrays (`AtomicU64`/`AtomicU32`
                // share layout with `u64`/`u32`). Relaxed concurrent reads are re-validated by `Body::read`.
                unsafe {
                    recent_probe_raw(
                        set.keys.as_ptr().cast::<u64>(),
                        set.frames.as_ptr().cast::<u32>(),
                        key,
                        frame as u32,
                    )
                }
            };
            match probe {
                RecentProbe::Hit(w) => {
                    if let Some((e, digest, s1)) = self.bodies[at * WAYS + w].read(key) {
                        return Got::Entry(e, fill << 32 | u64::from(digest), at * WAYS + w, s1);
                    }
                    // Concurrent torn read: fall through to scalar scan.
                }
                RecentProbe::Refilled(w) => {
                    let body = &self.bodies[at * WAYS + w];
                    crate::list::prefetch_line(body);
                    crate::list::prefetch_line(&body.tex);
                    return Got::Refilled;
                }
                RecentProbe::Absent(w) => {
                    let body = &self.bodies[at * WAYS + w];
                    crate::list::prefetch_line(body);
                    crate::list::prefetch_line(&body.tex);
                    return Got::Absent;
                }
            }
        }
        let mut refilled = false;
        for w in 0..WAYS {
            let k = set.keys[w].load(Relaxed);
            if k == key {
                if let Some((e, digest, s1)) = self.bodies[at * WAYS + w].read(key) {
                    return Got::Entry(e, fill << 32 | u64::from(digest), at * WAYS + w, s1);
                }
            } else if (k ^ key) & TABLE_MASK == 0 {
                refilled = true;
            }
        }
        // The stamp comes next, then the put into this way.
        let body = &self.bodies[at * WAYS + victim(set, key, frame)];
        crate::list::prefetch_line(body);
        crate::list::prefetch_line(&body.tex);
        if refilled { Got::Refilled } else { Got::Absent }
    }

    /// Keeps `e` for `table`. `false` = not one for this array (`fill_gen` is `fill << 32 | digest`).
    pub(super) fn put(&self, table: u64, e: &Entry, fill_gen: u64) -> bool {
        self.put_slice(table, e.len, e.meaning_gen, e.frame, &e.tex, fill_gen)
    }

    /// Zero-copy [`Self::put`] from a raw `Tex` slice (`tex.len() <= INLINE_TEX`).
    pub(super) fn put_slice(
        &self,
        table: u64,
        len: u16,
        meaning_gen: u64,
        frame: u64,
        tex: &[Tex],
        fill_gen: u64,
    ) -> bool {
        let Some(key) = key_of(table, fill_gen >> 32).filter(|_| tex.len() <= INLINE_TEX) else { return false };
        let at = self.set_of(table);
        let set = &self.sets[at];
        let w = victim(set, key, frame);
        let b = &self.bodies[at * WAYS + w];
        let s = b.seq.load(Relaxed);
        // (A way another thread is writing: this entry is not kept.)
        if b.lock_at(s) {
            let was = b.key.load(Relaxed);
            if was != 0 && (was ^ key) & TABLE_MASK != 0 {
                EVICTED.add(1);
            }
            b.write_slice(key, len, meaning_gen, frame, tex, fill_gen as u32);
            set.frames[w].store(frame as u32, Relaxed);
            set.keys[w].store(key, Relaxed);
            b.unlock(s);
        }
        true
    }

    /// Stores the checked `frame` and `meaning_gen` of the entry read at `(i, s1)`, if it is still that one.
    pub(super) fn refresh(&self, i: usize, s1: u32, e: &Entry) {
        let b = &self.bodies[i];
        if b.lock_at(s1) {
            b.meaning_gen.store(e.meaning_gen, Relaxed);
            b.frame.store(e.frame as u32, Relaxed);
            self.sets[i / WAYS].frames[i % WAYS].store(e.frame as u32, Relaxed);
            b.unlock(s1);
        }
    }

    /// Drops the entry read at `(i, s1)`, if it is still that one.
    pub(super) fn remove(&self, i: usize, s1: u32) {
        let b = &self.bodies[i];
        if b.lock_at(s1) {
            b.key.store(0, Relaxed);
            self.sets[i / WAYS].keys[i % WAYS].store(0, Relaxed);
            b.unlock(s1);
        }
    }

    /// Empties the array (tests).
    #[cfg(test)]
    pub(super) fn clear(&self) {
        for (i, b) in self.bodies.iter().enumerate() {
            self.remove(i, b.seq.load(Relaxed));
        }
    }
}

/// The way that holds `key`'s table, else an empty one, else the one of the oldest frame.
#[inline]
fn victim(set: &Set, key: u64, frame: u64) -> usize {
    if crate::list::roots::blood::enabled() {
        if victory_blood::table_store_v2::enabled() {
            // SAFETY: `Set` starts with 48 B of `[AtomicU64; 4]` keys + `[AtomicU32; 4]` frames.
            return unsafe {
                victory_blood::table_store_v2::recent4_victim_gpr_raw(
                    std::ptr::from_ref(set).cast::<u8>(),
                    key,
                    frame as u32,
                )
            };
        }
        // SAFETY: `set.keys` and `set.frames` are fixed-size 4-element arrays.
        return unsafe {
            victory_blood::root_args::recent_victim_raw(
                set.keys.as_ptr().cast::<u64>(),
                set.frames.as_ptr().cast::<u32>(),
                key,
                frame as u32,
            )
        };
    }
    let mut best = (0, 0u64);
    for w in 0..WAYS {
        let k = set.keys[w].load(Relaxed);
        let score = if (k ^ key) & TABLE_MASK == 0 {
            return w;
        } else if k == 0 {
            u64::MAX
        } else {
            // (`+ 16`: a stamp that waited looks at ways newer than itself.)
            1 + u64::from((frame as u32).wrapping_add(16).wrapping_sub(set.frames[w].load(Relaxed)))
        };
        if score > best.1 {
            best = (w, score);
        }
    }
    best.0
}

#[cfg(test)]
pub(in crate::list) fn probe_and_victim_ref(
    keys: &[u64; WAYS],
    frames: &[u32; WAYS],
    key: u64,
    frame: u32,
) -> (victory_blood::root_args::RecentProbe, usize) {
    use victory_blood::root_args::RecentProbe;
    let victim = {
        let mut best = (0usize, 0u64);
        let mut found = None;
        for w in 0..WAYS {
            let k = keys[w];
            let score = if (k ^ key) & TABLE_MASK == 0 {
                found = Some(w);
                break;
            } else if k == 0 {
                u64::MAX
            } else {
                1 + u64::from(frame.wrapping_add(16).wrapping_sub(frames[w]))
            };
            if score > best.1 {
                best = (w, score);
            }
        }
        found.unwrap_or(best.0)
    };
    let mut refilled = false;
    for w in 0..WAYS {
        let k = keys[w];
        if k == key {
            return (RecentProbe::Hit(w), victim);
        } else if (k ^ key) & TABLE_MASK == 0 {
            refilled = true;
        }
    }
    let probe = if refilled { RecentProbe::Refilled(victim) } else { RecentProbe::Absent(victim) };
    (probe, victim)
}

impl Body {
    /// The entry, its digest and sequence, when it is `key`'s and was read whole.
    #[inline]
    fn read(&self, key: u64) -> Option<(Entry, u32, u32)> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 || self.key.load(Relaxed) != key {
            return None;
        }
        let digest = self.digest.load(Relaxed);
        let volatile = self.volatile.load(Relaxed);
        let mut e = Entry {
            hash: 0,
            len: self.len.load(Relaxed),
            max: self.len.load(Relaxed),
            meaning_gen: self.meaning_gen.load(Relaxed),
            frame: u64::from(self.frame.load(Relaxed)),
            tex: Default::default(),
        };
        for k in 0..usize::from(self.n_tex.load(Relaxed)).min(INLINE_TEX) {
            e.tex.push(Tex::new(
                self.tex[k].load(Relaxed) as usize,
                self.epochs[k].load(Relaxed),
                volatile >> k & 1 != 0,
            ));
        }
        fence(Acquire);
        (self.seq.load(Relaxed) == s1).then_some((e, digest, s1))
    }

    fn write_slice(&self, key: u64, len: u16, meaning_gen: u64, frame: u64, tex: &[Tex], digest: u32) {
        self.key.store(key, Relaxed);
        self.digest.store(digest, Relaxed);
        self.meaning_gen.store(meaning_gen, Relaxed);
        self.frame.store(frame as u32, Relaxed);
        self.len.store(len, Relaxed);
        self.n_tex.store(tex.len() as u8, Relaxed);
        let mut volatile = 0;
        for (k, t) in tex.iter().enumerate() {
            self.tex[k].store(t.key as u64, Relaxed);
            self.epochs[k].store(t.epoch, Relaxed);
            volatile |= u8::from(t.volatile) << k;
        }
        self.volatile.store(volatile, Relaxed);
    }

    /// Takes the entry if its sequence is still the even `s`.
    #[inline]
    fn lock_at(&self, s: u32) -> bool {
        let taken = s & 1 == 0 && self.seq.compare_exchange(s, s.wrapping_add(1), Acquire, Relaxed).is_ok();
        if taken {
            // (As the big array's `try_lock_at`: the stores that follow stay behind the odd sequence.)
            fence(Release);
        }
        taken
    }

    #[inline]
    fn unlock(&self, s: u32) {
        self.seq.store(s.wrapping_add(2), Release);
    }
}

/// The array of the run (~4.5 MiB).
#[inline]
pub(super) fn array() -> &'static Recent {
    static ARRAY: OnceLock<Recent> = OnceLock::new();
    ARRAY.get_or_init(|| {
        let log2 = std::env::var("VICTORY_TABLE_RECENT_LOG2").ok().and_then(|v| v.trim().parse().ok());
        let r = Recent::new(log2.map_or(DEFAULT_LOG2, |n: u32| n.clamp(8, 20)));
        crate::huge_tables::start(r.span());
        r
    })
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("table_store.recent".to_owned(), u64::from(enabled())));
    out.push(("table_store.recent_evicted".to_owned(), EVICTED.get()));
}

#[cfg(test)]
pub(in crate::list) fn test_evicted() -> u64 {
    EVICTED.get()
}

#[cfg(test)]
#[path = "table_store_recent_tests.rs"]
mod tests;
