//! How the imported-range table reaches the GPU without ever being read half
//! written.
//!
//! The guard's shader reads the table on every guarded access, from every
//! invocation of every submission in flight, while the host rewrites it
//! whenever an import is made or retired (`flush_if_dirty`, at each
//! submission). The table used to be one buffer rewritten in place with plain
//! stores: a reader that landed in the ~1 us rewrite saw a *torn* table, an
//! entry's base from the new list and its span from the old one (entries shift
//! when a range is inserted), which admits the gap between two imports. The
//! title makes billions of out-of-range accesses a load (`pointer_refused`),
//! all of which the guard turns into zeros -- except the ones that hit a torn
//! table, which are dereferenced: an MMU fault in whichever shader was reading
//! (`Xid 13`, then 109 and 31; `CS_MaterialTilesInitial` was merely the one
//! reading the most).
//!
//! The fix is the usual one: a table is **immutable once it is visible**.
//!
//! * The heap holds a 256-byte *header* and [`GENERATIONS`] table slots.
//! * Parameter slot 62 carries the header's address, which never changes.
//! * The header's first `u64` is the address of the current table slot; its
//!   `u32` at [`COUNTER_AT`] is the refused-access tally (the shader's to
//!   increment, never zeroed).
//! * A publish writes the whole next slot, then flips the header's pointer
//!   with one aligned 8-byte store behind a release fence. A shader holds
//!   either the old table or the new one, never a mix.
//!
//! A slot is rewritten only [`GENERATIONS`] publishes later (publishes are at
//! most one per submission), far past any dispatch that read its pointer.
//!
//! Between the header and the slots lies the flat page table ([`victory_shader::guard_flat`]), the one a shader reads unless
//! `VICTORY_GUARD_FLAT=0`. Each of its words is a whole answer, so it is changed in place, before the pointer flips.

use victory_shader::guard_flat;

use crate::sanitize::TABLE_BYTES;

/// Table slots kept in rotation by default (sized for `ring depth 16`).
pub const GENERATIONS: usize = 128;

/// `VICTORY_RING_DEEP` (default on; `=0|off|false` restores 16): raises the allowed ring-depth cap from 16 to `32`
/// or an explicit `16..=64` value, scaling guard-table generations and retire margin to match.
pub fn ring_deep_cap(val: Option<&str>) -> usize {
    match val.map(str::trim) {
        Some("0" | "off" | "false") => 16,
        None | Some("" | "1" | "on" | "true") => 32,
        Some(other) => other.parse::<usize>().unwrap_or(32).clamp(16, 64),
    }
}

/// Guard-table generations needed for ring-depth cap `cap` (`8 * cap`, at least [`GENERATIONS`]).
pub fn generations_for_cap(cap: usize) -> usize {
    GENERATIONS.max(8usize.saturating_mul(cap))
}

/// Guard-table generations requested by `VICTORY_RING_DEEP` in this process.
pub fn requested_generations() -> usize {
    generations_for_cap(ring_deep_cap(std::env::var("VICTORY_RING_DEEP").ok().as_deref()))
}

/// Bytes of the whole heap the publisher needs for `generations` table slots.
pub const fn heap_bytes_for(generations: usize) -> usize {
    SLOTS_AT + generations * SLOT_BYTES
}

/// Bytes of the header.
pub const HEADER_BYTES: usize = 256;

/// Where the header's refused-access counter is, one `u32`.
pub const COUNTER_AT: usize = 8;

/// Where the header's "a refusal happened" flag is, one `u32` (`ptr_regs::FLAG_AT`).
pub const FLAG_AT: usize = 12;

/// Bytes of one slot: [`TABLE_BYTES`] rounded to a cache-friendly multiple.
pub const SLOT_BYTES: usize = TABLE_BYTES.next_multiple_of(256);

/// Where the first slot is: after the flat table, which has to be near the header.
pub const SLOTS_AT: usize = guard_flat::AT + guard_flat::PAGES * 4;

/// Bytes of the whole heap the publisher needs by default.
pub const HEAP_BYTES: usize = heap_bytes_for(GENERATIONS);

const _: () = assert!(HEADER_BYTES <= guard_flat::ZEROS_AT && SLOTS_AT.is_multiple_of(256));

/// Writes the flat table of `ranges` (sorted, disjoint `(base, span)`) into the zeroed heap image `heap`: for a fixture
/// that lays the heap out by hand.
pub fn put_flat(heap: &mut [u8], ranges: &[(u64, u64)]) {
    guard_flat::update(&[], ranges, |page, word| {
        heap[guard_flat::AT + page * 4..][..4].copy_from_slice(&word.to_le_bytes());
    });
    heap[guard_flat::WINDOW_AT..][..8].copy_from_slice(&guard_flat::window_word(ranges).to_le_bytes());
}

/// Says once when the flat table cannot answer for all of a
/// range: its first bytes, or those past 64 GiB that are not the sparse window, are refused.
fn say_if_refused(ranges: &[(u64, u64)]) {
    static SAID: std::sync::Once = std::sync::Once::new();
    let window = guard_flat::window(ranges);
    if let Some((base, span)) = ranges.iter().find(|r| Some(**r) != window && !guard_flat::whole(r.0, r.1)) {
        SAID.call_once(|| {
            tracing::error!(
                base = format_args!("{base:#x}"),
                span = format_args!("{span:#x}"),
                "the guard's flat table refuses a part of this import (not on a 64 KiB page, or past 64 GiB), what it holds reads 0: VICTORY_GUARD_FLAT=0"
            );
        });
    }
}

/// The header and the rotating slots, over a host-visible mapping.
pub struct Publisher {
    mapped: usize,
    address: u64,
    published: u64,
    generations: usize,
    /// The ranges the flat table holds.
    flat: Vec<(u64, u64)>,
}

impl Publisher {
    /// Wraps a mapping of at least [`HEAP_BYTES`] at `mapped`, whose device
    /// address is `address`. Nothing is published yet: the header is zero.
    ///
    /// # Safety
    /// `mapped` must be a live, writable, 8-byte-aligned mapping of
    /// [`HEAP_BYTES`] bytes that outlives the publisher.
    pub unsafe fn new(mapped: usize, address: u64) -> Self {
        // SAFETY: caller guarantees `HEAP_BYTES` = `heap_bytes_for(GENERATIONS)`.
        unsafe { Self::with_generations(mapped, address, GENERATIONS) }
    }

    /// Wraps a mapping of at least [`heap_bytes_for`]`(generations)` bytes.
    ///
    /// # Safety
    /// `mapped` must be a live, writable, 8-byte-aligned mapping of
    /// `heap_bytes_for(generations)` bytes that outlives the publisher.
    pub unsafe fn with_generations(mapped: usize, address: u64, generations: usize) -> Self {
        let generations = generations.max(2);
        // SAFETY: the caller's mapping covers the header, the zeros and the flat table.
        unsafe {
            std::ptr::write_bytes(mapped as *mut u8, 0, SLOTS_AT);
        }
        Self { mapped, address, published: 0, generations, flat: Vec::new() }
    }

    /// The mapped header (for `devmem_bitmap`).
    pub fn header_ptr(&self) -> usize {
        self.mapped
    }

    /// Writes the sparse window's device address at `SPARSE_HEADER_BASE_AT` (one aligned
    /// store; the header is never rewritten otherwise).
    pub fn set_window_base(&mut self, base: u64) {
        let at = victory_shader::emit::SPARSE_HEADER_BASE_AT as usize;
        assert!(at + 8 <= HEADER_BYTES);
        // SAFETY: inside the header of a live mapping, 8-byte aligned.
        unsafe { std::ptr::write_volatile((self.mapped + at) as *mut u64, base) };
    }

    /// The header's device address: what parameter slot 62 carries.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// Tables published so far.
    pub fn published(&self) -> u64 {
        self.published
    }

    /// Byte offset of the slot generation `n` lives in within a ring of `generations` slots.
    pub fn slot_offset_in(n: u64, generations: usize) -> usize {
        SLOTS_AT + (n as usize % generations) * SLOT_BYTES
    }

    /// Byte offset of the slot generation `n` lives in.
    pub fn slot_offset(n: u64) -> usize {
        Self::slot_offset_in(n, GENERATIONS)
    }

    /// Changes the flat table into the one of `ranges` (sorted, disjoint `(base, span)`): each page whose range changed
    /// gets its final word in one store.
    pub fn publish_flat(&mut self, ranges: Vec<(u64, u64)>) {
        say_if_refused(&ranges);
        // SAFETY: inside the header, 8-byte aligned; base and size in one store.
        unsafe { ((self.mapped + guard_flat::WINDOW_AT) as *mut u64).write_volatile(guard_flat::window_word(&ranges).to_le()) };
        let table = (self.mapped + guard_flat::AT) as *mut u32;
        // SAFETY: `update` names pages below `PAGES`, inside the mapping (`HEAP_BYTES`), 4-byte aligned.
        guard_flat::update(&self.flat, &ranges, |page, word| unsafe { table.add(page).write_volatile(word.to_le()) });
        self.flat = ranges;
    }

    /// Writes `words` into the next slot, then makes it current. Returns the
    /// device address of the slot now current.
    pub fn publish(&mut self, words: &[u32]) -> u64 {
        let n = self.published + 1;
        let offset = Self::slot_offset_in(n, self.generations);
        let count = words.len().min(SLOT_BYTES / 4);
        // SAFETY: the slot lies inside the mapping (`HEAP_BYTES`), is not the
        // one the header names (`GENERATIONS` > 1), and the copy is bounded by
        // both lengths; the tail is zeroed so a stale entry is never a range.
        unsafe {
            let at = (self.mapped + offset) as *mut u8;
            const { assert!(cfg!(target_endian = "little")) };
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), at, count * 4);
            std::ptr::write_bytes(at.add(count * 4), 0, SLOT_BYTES - count * 4);
        }
        // The table is complete before the pointer to it can be seen.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let slot = self.address + offset as u64;
        // SAFETY: the header's first word, 8-byte aligned: one store, so a
        // reader sees the old pointer or the new one.
        unsafe { std::ptr::write_volatile(self.mapped as *mut u64, slot.to_le()) };
        self.published = n;
        slot
    }

    /// The refused-access tally as the shader last left it.
    pub fn refused(&self) -> u32 {
        // SAFETY: inside the header; one aligned word the shader increments.
        unsafe { std::ptr::read_volatile((self.mapped + COUNTER_AT) as *const u32) }
    }

    /// Whether any invocation refused an access: the header's flag word, a
    /// plain store of 1 by the snapshot-form guard (`ptr_regs`), cheap enough
    /// to leave on where the atomic tally (`VICTORY_PTR_COUNT`) is not.
    pub fn refused_flag(&self) -> u32 {
        // SAFETY: inside the header; one aligned word the shader stores 1 to.
        unsafe { std::ptr::read_volatile((self.mapped + FLAG_AT) as *const u32) }
    }

    /// The table address the header names now (0 before the first publish).
    pub fn current(&self) -> u64 {
        // SAFETY: the header's first word.
        u64::from_le(unsafe { std::ptr::read_volatile(self.mapped as *const u64) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heap() -> (Vec<u64>, usize) {
        let mut v = vec![0u64; HEAP_BYTES / 8 + 1];
        let at = v.as_mut_ptr() as usize;
        (v, at)
    }

    fn table_of(tag: u32) -> Vec<u32> {
        vec![tag; TABLE_BYTES / 4]
    }

    fn read(at: usize, offset: usize) -> u32 {
        // SAFETY: tests read inside their own heap.
        unsafe { *((at + offset) as *const u32) }
    }

    fn read64(at: usize) -> u64 {
        // SAFETY: as above.
        unsafe { *(at as *const u64) }
    }

    #[test]
    fn a_published_table_is_never_written_again_while_it_can_be_read() {
        let (_keep, at) = heap();
        // SAFETY: `heap` covers HEAP_BYTES, 8-byte aligned.
        let mut p = unsafe { Publisher::new(at, 0x1_0000_0000) };
        assert_eq!(p.current(), 0, "nothing is current before the first publish");
        let first = p.publish(&table_of(0x1111_1111));
        assert_eq!(p.current(), first);
        let first_offset = (first - p.address()) as usize;
        // Every later publish up to a full rotation leaves it intact: a reader
        // holding `first` sees the table it loaded, never a mix.
        for n in 2..=GENERATIONS as u32 {
            let next = p.publish(&table_of(0x2222_0000 + n));
            assert_ne!(next, first, "publish {n} writes another slot");
            assert_eq!(p.current(), next, "the header flips to the new table");
            for w in (0..TABLE_BYTES).step_by(4) {
                assert_eq!(read(at, first_offset + w), 0x1111_1111, "publish {n} left it alone");
            }
        }
        // One more and the rotation reaches the first slot again.
        let wrapped = p.publish(&table_of(7));
        assert_eq!(wrapped, first);
    }

    #[test]
    fn the_header_address_does_not_move_and_the_counter_survives_a_publish() {
        let (_keep, at) = heap();
        // SAFETY: as above.
        let mut p = unsafe { Publisher::new(at, 0x2000_0000) };
        // SAFETY: inside the header, as the shader's atomic add would.
        unsafe { *((at + COUNTER_AT) as *mut u32) = 41 };
        p.publish(&table_of(1));
        p.publish(&table_of(2));
        assert_eq!(p.address(), 0x2000_0000);
        assert_eq!(p.refused(), 41, "a publish does not zero the tally");
    }

    #[test]
    fn the_refusal_flag_survives_a_publish_and_reads_back() {
        let (_keep, at) = heap();
        // SAFETY: as above.
        let mut p = unsafe { Publisher::new(at, 0x2000_0000) };
        assert_eq!(p.refused_flag(), 0);
        // SAFETY: inside the header, as the shader's plain store would.
        unsafe { *((at + FLAG_AT) as *mut u32) = 1 };
        p.publish(&table_of(1));
        assert_eq!(p.refused_flag(), 1);
        const { assert!(FLAG_AT + 4 <= HEADER_BYTES) };
    }

    #[test]
    fn the_flat_table_follows_the_ranges_in_place() {
        let (_keep, at) = heap();
        // SAFETY: as above.
        let mut p = unsafe { Publisher::new(at, 0x2000_0000) };
        let reach = |addr: u64| {
            // SAFETY: the flat table lies inside the heap.
            let table = unsafe { std::slice::from_raw_parts((at + guard_flat::AT) as *const u32, guard_flat::PAGES) };
            guard_flat::reach(table, read64(at + guard_flat::WINDOW_AT), addr)
        };
        let (a, b) = ((0x1000_0000, 0x4_0000), (0x2000_0000, 0x2_0000));
        p.publish_flat(vec![a, b]);
        assert_eq!((reach(a.0 + 8), reach(b.0), reach(a.0 + a.1)), (0x3_fff8, 0x2_0000, 0));
        // One goes, the other grows; the tables' own slots do not touch it.
        let window = (0x5f_0000_0000, 516 << 30);
        p.publish_flat(vec![(b.0, 0x8_0000), window]);
        assert!(reach(window.0 + (460 << 30)) > 1 << 30);
        p.publish_flat(vec![(b.0, 0x8_0000)]);
        assert_eq!(reach(window.0 + (460 << 30)), 0);
        for n in 0..GENERATIONS as u32 + 1 {
            p.publish(&table_of(n));
        }
        assert_eq!((reach(a.0 + 8), reach(b.0 + 0x7_fffc), reach(b.0 + 0x8_0000)), (0, 4, 0));
        let mut image = vec![0u8; HEAP_BYTES];
        put_flat(&mut image, &[(b.0, 0x8_0000)]);
        // SAFETY: as above.
        let table = unsafe { std::slice::from_raw_parts((at + guard_flat::AT) as *const u8, guard_flat::PAGES * 4) };
        assert!(image[guard_flat::AT..SLOTS_AT] == *table, "the fixtures' table is the published one");
    }

    #[test]
    fn slots_fit_the_heap_and_do_not_overlap_the_header() {
        const { assert!(SLOT_BYTES >= TABLE_BYTES) };
        assert_eq!(Publisher::slot_offset(0), SLOTS_AT);
        assert_eq!(Publisher::slot_offset(GENERATIONS as u64 - 1) + SLOT_BYTES, HEAP_BYTES);
        const { assert!(COUNTER_AT + 4 <= HEADER_BYTES) };
    }

    #[test]
    fn ring_deep_cap_and_generations_scale_cleanly() {
        assert_eq!(ring_deep_cap(None), 32);
        assert_eq!(ring_deep_cap(Some("0")), 16);
        assert_eq!(ring_deep_cap(Some("off")), 16);
        assert_eq!(ring_deep_cap(Some("1")), 32);
        assert_eq!(ring_deep_cap(Some("true")), 32);
        assert_eq!(ring_deep_cap(Some("48")), 48);
        assert_eq!(ring_deep_cap(Some("128")), 64);
        assert_eq!(ring_deep_cap(Some("4")), 16);
        assert_eq!(generations_for_cap(16), 128);
        assert_eq!(generations_for_cap(32), 256);
        assert_eq!(generations_for_cap(64), 512);
        assert_eq!(Publisher::slot_offset_in(255, 256) + SLOT_BYTES, heap_bytes_for(256));
        assert_eq!(Publisher::slot_offset_in(256, 256), SLOTS_AT);
    }
}
