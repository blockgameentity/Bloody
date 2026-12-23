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

use crate::sanitize::TABLE_BYTES;

/// Table slots kept in rotation.
pub const GENERATIONS: usize = 128;

/// Bytes ahead of the first slot: the header.
pub const HEADER_BYTES: usize = 256;

/// Where the header's refused-access counter is, one `u32`.
pub const COUNTER_AT: usize = 8;

/// Where the header's "a refusal happened" flag is, one `u32` (`ptr_regs::FLAG_AT`).
pub const FLAG_AT: usize = 12;

/// Bytes of one slot: [`TABLE_BYTES`] rounded to a cache-friendly multiple.
pub const SLOT_BYTES: usize = TABLE_BYTES.next_multiple_of(256);

/// Bytes of the whole heap the publisher needs.
pub const HEAP_BYTES: usize = HEADER_BYTES + GENERATIONS * SLOT_BYTES;

/// The header and the rotating slots, over a host-visible mapping.
pub struct Publisher {
    mapped: usize,
    address: u64,
    published: u64,
}

impl Publisher {
    /// Wraps a mapping of at least [`HEAP_BYTES`] at `mapped`, whose device
    /// address is `address`. Nothing is published yet: the header is zero.
    ///
    /// # Safety
    /// `mapped` must be a live, writable, 8-byte-aligned mapping of
    /// [`HEAP_BYTES`] bytes that outlives the publisher.
    pub unsafe fn new(mapped: usize, address: u64) -> Self {
        // SAFETY: the caller's mapping covers the header.
        unsafe { std::ptr::write_bytes(mapped as *mut u8, 0, HEADER_BYTES) };
        Self { mapped, address, published: 0 }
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

    /// Byte offset of the slot generation `n` lives in.
    pub fn slot_offset(n: u64) -> usize {
        HEADER_BYTES + (n as usize % GENERATIONS) * SLOT_BYTES
    }

    /// Writes `words` into the next slot, then makes it current. Returns the
    /// device address of the slot now current.
    pub fn publish(&mut self, words: &[u32]) -> u64 {
        let n = self.published + 1;
        let offset = Self::slot_offset(n);
        let count = words.len().min(SLOT_BYTES / 4);
        // SAFETY: the slot lies inside the mapping (`HEAP_BYTES`), is not the
        // one the header names (`GENERATIONS` > 1), and the copy is bounded by
        // both lengths; the tail is zeroed so a stale entry is never a range.
        unsafe {
            let at = (self.mapped + offset) as *mut u8;
            for (i, word) in words.iter().take(count).enumerate() {
                std::ptr::copy_nonoverlapping(word.to_le_bytes().as_ptr(), at.add(i * 4), 4);
            }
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
        assert!(FLAG_AT + 4 <= HEADER_BYTES);
    }

    #[test]
    fn slots_fit_the_heap_and_do_not_overlap_the_header() {
        assert!(SLOT_BYTES >= TABLE_BYTES);
        assert_eq!(Publisher::slot_offset(0), HEADER_BYTES);
        assert_eq!(Publisher::slot_offset(GENERATIONS as u64 - 1) + SLOT_BYTES, HEAP_BYTES);
        assert!(COUNTER_AT + 4 <= HEADER_BYTES);
    }
}
