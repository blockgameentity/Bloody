//! Which cache class a title address is in, and what is counted by it.
//!
//! The console's `XMemVirtualAlloc` protection says how the title's CPU reaches
//! a reservation: bit 0x400 write-combined, 0x200 uncached, neither cached.
//! This keeps the live reservations (so an address can be asked for its class)
//! and tallies, by class: reservations, texture bytes, CPU reads and writes by
//! our own code, aliased pages.
//!
//! **These are the console's classes, not the host's mappings**: on Linux every title page is an
//! ordinary cached `mmap` (`xmem/mapping.rs` passes no WC/UC attribute), so a "wc" read here costs a
//! cached read: 1.1 ns per 12-byte descriptor in a sequential scan of a 38 MB heap and 7.4 ns for a
//! random one (measured, i7-14700K), i.e. the 251M "wc" descriptor reads of lw4b were ~2 s in 280 s.
//!
//! An address in no `XMemVirtualAlloc` reservation (`XMemAlloc` blocks, the
//! host's heaps, the title's `VirtualAlloc` arenas) is class [`Class::Other`].

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::{Mutex, RwLock};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    WriteCombined = 0,
    Uncached = 1,
    Cached = 2,
    Other = 3,
}

pub const CLASSES: usize = 4;
pub const CLASS_NAMES: [&str; CLASSES] = ["wc", "uc", "cached", "other"];

impl Class {
    pub fn index(self) -> usize {
        self as usize
    }
}

/// The class a console protection value asks for.
pub fn class_of_protection(protect: u32) -> Class {
    if protect & 0x400 != 0 {
        Class::WriteCombined
    } else if protect & 0x200 != 0 {
        Class::Uncached
    } else {
        Class::Cached
    }
}

/// One counter: events and bytes.
pub struct Tally {
    pub n: AtomicU64,
    pub bytes: AtomicU64,
}

impl Tally {
    const fn new() -> Tally {
        Tally { n: AtomicU64::new(0), bytes: AtomicU64::new(0) }
    }
    fn add(&self, bytes: u64) {
        self.n.fetch_add(1, Relaxed);
        self.bytes.fetch_add(bytes, Relaxed);
    }
    pub fn get(&self) -> (u64, u64) {
        (self.n.load(Relaxed), self.bytes.load(Relaxed))
    }
}

type PerClass = [Tally; CLASSES];

const fn per_class() -> PerClass {
    [const { Tally::new() }; CLASSES]
}

/// Live reservations: start -> (length, class).
static REGISTRY: RwLock<BTreeMap<u64, (u64, Class)>> = RwLock::new(BTreeMap::new());
/// Bumped on every change, so a thread's cached answer can tell it is stale.
static GENERATION: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// The last answer this thread got: `(generation, start, end, class)`.
    static LAST: Cell<(u64, u64, u64, Class)> = const { Cell::new((0, 0, 0, Class::Other)) };
    /// This thread's copy of [`REGISTRY`] as `(start, end, class)`, sorted, and
    /// the generation it was taken at.
    static COPY: RefCell<(u64, Vec<(u64, u64, Class)>)> = const { RefCell::new((0, Vec::new())) };
}

/// Reservations ever made, by class (count and bytes).
static RESERVED: PerClass = per_class();
/// `(protection, attributes)` -> (calls, bytes), the shapes the title asks for.
static SHAPES: Mutex<Option<HashMap<(u32, u64), (u64, u64)>>> = Mutex::new(None);
/// Physical pages the title allocated, by the flags it passed: (calls, bytes).
static PHYSICAL: Mutex<Option<HashMap<u64, (u64, u64)>>> = Mutex::new(None);

/// A reservation of `size` bytes at `at`, asked for with `protect` and
/// XMem `attributes`.
pub fn reserved(at: u64, size: u64, protect: u32, attributes: u64) {
    super::dump::ensure();
    crate::devmem::pool::reserved(at, size, protect, attributes);
    let class = class_of_protection(protect);
    RESERVED[class.index()].add(size);
    {
        let mut shapes = SHAPES.lock();
        let shapes = shapes.get_or_insert_with(HashMap::new);
        if shapes.len() < 128 || shapes.contains_key(&(protect, attributes)) {
            let e = shapes.entry((protect, attributes)).or_default();
            *e = (e.0 + 1, e.1 + size);
        }
    }
    if size == 0 {
        return;
    }
    let mut reg = REGISTRY.write();
    insert(&mut reg, at, size, class);
    GENERATION.fetch_add(1, Relaxed);
}

/// Adds a range, dropping entries it overlaps (they were freed unseen).
fn insert(reg: &mut BTreeMap<u64, (u64, Class)>, at: u64, size: u64, class: Class) {
    let end = at.saturating_add(size);
    let stale: Vec<u64> = reg
        .range(..end)
        .rev()
        .take_while(|(s, (len, _))| **s + *len > at)
        .map(|(s, _)| *s)
        .collect();
    for s in stale {
        reg.remove(&s);
    }
    reg.insert(at, (size, class));
}

/// The reservation at `at` was released.
pub fn released(at: u64) {
    crate::devmem::pool::released(at);
    if REGISTRY.write().remove(&at).is_some() {
        GENERATION.fetch_add(1, Relaxed);
    }
}

/// The class of the reservation holding `address`.
pub fn classify(address: u64) -> Class {
    let generation = GENERATION.load(Relaxed);
    let (g, start, end, class) = LAST.with(Cell::get);
    if g == generation && address >= start && address < end {
        return class;
    }
    // A miss reads this thread's own copy of the registry (a few dozen
    // entries), refreshed only when it changed: the shared lock taken on every
    // miss was a contended atomic on the job threads' descriptor reads.
    let (from, to, class) = COPY.with(|copy| {
        let mut copy = copy.borrow_mut();
        if copy.0 != generation {
            let reg = REGISTRY.read();
            copy.1.clear();
            copy.1.extend(reg.iter().map(|(&s, &(len, class))| (s, s + len, class)));
            copy.0 = generation;
        }
        let entries = &copy.1;
        let after = entries.partition_point(|&(s, _, _)| s <= address);
        match after.checked_sub(1).map(|i| entries[i]) {
            Some((s, end, class)) if address < end => (s, end, class),
            before => {
                // The gap between two reservations is one answer too.
                let from = before.map_or(0, |(_, end, _)| end);
                let to = entries.get(after).map_or(u64::MAX, |&(s, _, _)| s);
                (from, to, Class::Other)
            }
        }
    });
    LAST.with(|l| l.set((generation, from, to, class)));
    class
}

/// Bytes of `[start, end)` in each class; what no reservation holds is `Other`.
pub fn overlap(start: u64, end: u64) -> [u64; CLASSES] {
    let mut out = [0u64; CLASSES];
    if end <= start {
        return out;
    }
    let reg = REGISTRY.read();
    let mut at = start;
    // The entry that may begin before `start`, then those inside.
    let first = reg.range(..=start).next_back().map(|(s, _)| *s).unwrap_or(start);
    for (&s, &(len, class)) in reg.range(first..end) {
        let (lo, hi) = (s.max(start), (s + len).min(end));
        if hi <= lo {
            continue;
        }
        out[Class::Other.index()] += lo.saturating_sub(at);
        out[class.index()] += hi - lo;
        at = hi;
    }
    out[Class::Other.index()] += end.saturating_sub(at);
    out
}

/// Live reservations by class: `(count, bytes)`.
pub fn live_virtual() -> [(u64, u64); CLASSES] {
    let mut out = [(0, 0); CLASSES];
    for &(len, class) in REGISTRY.read().values() {
        let e = &mut out[class.index()];
        *e = (e.0 + 1, e.1 + len);
    }
    out
}

/// The title allocated `pages` physical pages of 64 KiB with `flags`.
pub fn physical_allocated(flags: u64, pages: u64) {
    let mut all = PHYSICAL.lock();
    let e = all.get_or_insert_with(HashMap::new).entry(flags).or_default();
    *e = (e.0 + 1, e.1 + pages * 65536);
}

/// Pages mapped at an address that already showed them elsewhere, by the class of
/// the new address then of the first other address.
static ALIASED: [[Tally; CLASSES]; CLASSES] = [const { per_class() }; CLASSES];
/// Physical page mappings made, by the class of the address (pages as bytes).
static MAPPED: PerClass = per_class();

/// `bytes` of physical pages were mapped at `at`.
pub fn mapped(at: u64, bytes: u64) {
    MAPPED[classify(at).index()].add(bytes);
}

/// `bytes` of pages mapped at `at` were already shown at `other`.
pub fn aliased(at: u64, other: u64, bytes: u64) {
    ALIASED[classify(at).index()][classify(other).index()].add(bytes);
}

/// What our own code read or wrote in title memory, by who.
#[derive(Clone, Copy, Debug)]
pub enum Reader {
    /// `descriptor::view`, `record_at`: a descriptor slot's tag and index.
    Descriptor,
    /// `heap_roots` looking at descriptor words to see what changed.
    HeapScan,
    /// `linear_mip0`: the whole tiled texture, to detile it.
    Detile,
    /// An image upload from the title's bytes (no detile: linear memory).
    Upload,
    /// A CPU buffer-to-texture copy command: its source rows.
    CopyRows,
    /// The per-frame compare of a mapped texture, and its shadow copy.
    MappedCompare,
}

pub const READERS: [&str; 6] = ["descriptor", "heap_scan", "detile", "upload", "copy_rows", "mapped_compare"];
/// One row per thread (`super::slot`), cache-line aligned: these are hit
/// hundreds of millions of times a run from the job threads, and one shared
/// row made every count a cross-core cache-line transfer.
#[repr(align(128))]
struct ReadRow([PerClass; 6]);
static READS: [ReadRow; super::THREADS] = [const { ReadRow([const { per_class() }; 6]) }; super::THREADS];

#[derive(Clone, Copy, Debug)]
pub enum Writer {
    /// A DirectStorage request filling its destination.
    DStorage,
    /// A stamp of a device address and texture slot into a descriptor.
    Stamp,
    /// A CPU buffer-to-texture copy command, into the texture.
    CopyRows,
    /// A snapshot retiled into a texture's memory.
    Retile,
}

pub const WRITERS: [&str; 4] = ["dstorage", "stamp", "copy_rows", "retile"];
#[repr(align(128))]
struct WriteRow([PerClass; 4]);
static WRITES: [WriteRow; super::THREADS] = [const { WriteRow([const { per_class() }; 4]) }; super::THREADS];

/// `(events, bytes)` of one reader or writer and class, summed over threads.
fn summed(get: impl Fn(usize) -> (u64, u64)) -> (u64, u64) {
    (0..super::THREADS).map(get).fold((0, 0), |(n, b), (n2, b2)| (n + n2, b + b2))
}

/// Our code read `bytes` of title memory at `at`.
pub fn read(who: Reader, at: u64, bytes: u64) {
    READS[super::slot()].0[who as usize][classify(at).index()].add(bytes);
}

/// One read in this many is classified and counted by [`read_sampled`].
pub const SAMPLE_EVERY: u32 = 64;

thread_local! {
    static SKIP: Cell<u32> = const { Cell::new(0) };
}

/// [`read`] for the hottest reader (descriptor tags, hundreds of millions a
/// run): one call in [`SAMPLE_EVERY`] is classified and counted for all of
/// them. Counting each one cost ~15% of the job threads' time in a debug build
/// (`perf`, 2.4k vs 6.4k frames in the same 14 s).
pub fn read_sampled(who: Reader, at: u64, bytes: u64) {
    let left = SKIP.with(Cell::get);
    if left > 0 {
        SKIP.with(|s| s.set(left - 1));
        return;
    }
    SKIP.with(|s| s.set(SAMPLE_EVERY - 1));
    let t = &READS[super::slot()].0[who as usize][classify(at).index()];
    t.n.fetch_add(u64::from(SAMPLE_EVERY), Relaxed);
    t.bytes.fetch_add(u64::from(SAMPLE_EVERY) * bytes, Relaxed);
}

/// [`read`], for `n` reads of `each` bytes in one place (counted as one event
/// per read).
pub fn read_many(who: Reader, at: u64, n: u64, each: u64) {
    let t = &READS[super::slot()].0[who as usize][classify(at).index()];
    t.n.fetch_add(n, Relaxed);
    t.bytes.fetch_add(n * each, Relaxed);
}

mod stamp_batch;
pub use stamp_batch::{wrote_stamp, wrote_stamp_many};
#[cfg(test)]
pub(crate) use stamp_batch::TEST_ON as STAMP_BATCH_TEST;

/// Our code wrote `bytes` of title memory at `at`.
pub fn wrote(who: Writer, at: u64, bytes: u64) {
    WRITES[super::slot()].0[who as usize][classify(at).index()].add(bytes);
}

/// Textures made (an image and its upload), by the class of their memory:
/// events and the bytes of the span they were read from.
static TEXTURES: PerClass = per_class();

/// A texture image was made from `span` bytes of title memory at `at`.
pub fn texture_made(at: u64, span: u64) {
    TEXTURES[classify(at).index()].add(span);
}

/// Fields for the dump: `(name, value)`.
pub fn fields(out: &mut Vec<(String, u64)>) {
    let mut put = |name: String, v: u64| out.push((name, v));
    for (i, c) in CLASS_NAMES.iter().enumerate() {
        let (n, b) = RESERVED[i].get();
        put(format!("mem.reserved.{c}.calls"), n);
        put(format!("mem.reserved.{c}.bytes"), b);
        let (n, b) = MAPPED[i].get();
        put(format!("mem.mapped.{c}.calls"), n);
        put(format!("mem.mapped.{c}.bytes"), b);
        let (n, b) = TEXTURES[i].get();
        put(format!("tex.made.{c}.count"), n);
        put(format!("tex.made.{c}.bytes"), b);
    }
    for (i, (n, b)) in live_virtual().into_iter().enumerate() {
        put(format!("mem.virtual_live.{}.count", CLASS_NAMES[i]), n);
        put(format!("mem.virtual_live.{}.bytes", CLASS_NAMES[i]), b);
    }
    for (new, row) in ALIASED.iter().enumerate() {
        for (old, t) in row.iter().enumerate() {
            let (n, b) = t.get();
            if n > 0 {
                put(format!("alias.{}_over_{}.maps", CLASS_NAMES[new], CLASS_NAMES[old]), n);
                put(format!("alias.{}_over_{}.bytes", CLASS_NAMES[new], CLASS_NAMES[old]), b);
            }
        }
    }
    for (w, name) in READERS.iter().enumerate() {
        for (i, c) in CLASS_NAMES.iter().enumerate() {
            let (n, b) = summed(|t| READS[t].0[w][i].get());
            if n > 0 {
                put(format!("read.{name}.{c}.count"), n);
                put(format!("read.{name}.{c}.bytes"), b);
            }
        }
    }
    for (w, name) in WRITERS.iter().enumerate() {
        for (i, c) in CLASS_NAMES.iter().enumerate() {
            let (n, b) = summed(|t| WRITES[t].0[w][i].get());
            if n > 0 {
                put(format!("write.{name}.{c}.count"), n);
                put(format!("write.{name}.{c}.bytes"), b);
            }
        }
    }
    if let Some(shapes) = SHAPES.lock().as_ref() {
        for (&(protect, attrs), &(n, b)) in shapes {
            put(format!("shape.{protect:x}.{attrs:x}.calls"), n);
            put(format!("shape.{protect:x}.{attrs:x}.bytes"), b);
        }
    }
    if let Some(all) = PHYSICAL.lock().as_ref() {
        for (&flags, &(n, b)) in all {
            put(format!("phys.alloc.{flags:x}.calls"), n);
            put(format!("phys.alloc.{flags:x}.bytes"), b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The registry is process-global: these tests use addresses of their own.

    #[test]
    fn the_protection_bits_pick_the_class() {
        let _serial = crate::test_serial::lock();
        assert_eq!(class_of_protection(0x2404), Class::WriteCombined);
        assert_eq!(class_of_protection(0x204), Class::Uncached);
        assert_eq!(class_of_protection(0x804), Class::Cached);
        assert_eq!(class_of_protection(0x604), Class::WriteCombined);
    }

    #[test]
    fn an_address_is_classified_by_its_reservation_and_freeing_forgets_it() {
        let _serial = crate::test_serial::lock();
        let base = 0x7100_0000_0000u64;
        reserved(base, 0x10_0000, 0x404, 0x3);
        reserved(base + 0x10_0000, 0x10_0000, 0x4, 0);
        assert_eq!(classify(base + 0x8_0000), Class::WriteCombined);
        assert_eq!(classify(base + 0x10_0000), Class::Cached);
        assert_eq!(classify(base + 0x20_0000), Class::Other);
        assert_eq!(classify(base - 1), Class::Other);
        // A thread's cached answer does not outlive the reservation.
        released(base);
        assert_eq!(classify(base + 0x8_0000), Class::Other);
        assert_eq!(classify(base + 0x10_0000), Class::Cached);
        released(base + 0x10_0000);
    }

    #[test]
    fn overlap_splits_a_range_by_class_and_counts_gaps_as_other() {
        let _serial = crate::test_serial::lock();
        let base = 0x7200_0000_0000u64;
        reserved(base + 0x1000, 0x2000, 0x400, 0);
        reserved(base + 0x3000, 0x1000, 0x4, 0);
        let o = overlap(base, base + 0x6000);
        assert_eq!(o[Class::WriteCombined.index()], 0x2000);
        assert_eq!(o[Class::Cached.index()], 0x1000);
        assert_eq!(o[Class::Other.index()], 0x3000);
        assert_eq!(o.iter().sum::<u64>(), 0x6000);
        // A range starting inside a reservation.
        let o = overlap(base + 0x2000, base + 0x3800);
        assert_eq!(o[Class::WriteCombined.index()], 0x1000);
        assert_eq!(o[Class::Cached.index()], 0x800);
        released(base + 0x1000);
        released(base + 0x3000);
    }

    #[test]
    fn a_new_reservation_replaces_one_freed_unseen() {
        let _serial = crate::test_serial::lock();
        let base = 0x7300_0000_0000u64;
        reserved(base, 0x4000, 0x400, 0);
        reserved(base + 0x1000, 0x1000, 0x4, 0);
        assert_eq!(classify(base + 0x1800), Class::Cached);
        assert_eq!(classify(base + 0x3800), Class::Other, "the stale entry went");
        released(base + 0x1000);
    }

    #[test]
    fn reads_and_writes_land_in_the_class_of_their_address() {
        let _serial = crate::test_serial::lock();
        let base = 0x7400_0000_0000u64;
        reserved(base, 0x1000, 0x400, 0);
        read(Reader::Descriptor, base + 8, 12);
        read_many(Reader::HeapScan, base, 10, 12);
        wrote(Writer::Stamp, base, 24);
        let mut out = Vec::new();
        fields(&mut out);
        let get = |k: &str| out.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
        assert!(get("read.descriptor.wc.bytes").unwrap() >= 12);
        assert!(get("read.heap_scan.wc.count").unwrap() >= 10);
        assert!(get("write.stamp.wc.bytes").unwrap() >= 24);
        released(base);
    }
}
