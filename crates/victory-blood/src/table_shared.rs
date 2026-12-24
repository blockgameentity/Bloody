//! Rust bindings for `blood/kernels/table_shared.blood`: compact fixed-capacity
//! per-thread 16-way SIMD SwissMap L1 cache for settled root-table stamps.
//!
//! Each [`SharedEntry`] is 64 bytes (1 cache line); default capacity 4096 entries
//! uses `4112 + 262144 = 266,256` bytes (~260 KiB) per thread.

pub const KEY_BUCKETS: usize = 1 << 16;
const CTRL_EMPTY: u8 = 0xff;
pub const DEFAULT_LOG2: u32 = 12;

/// 64-byte flat cache-line entry matching `kernels::SharedEntry` in `table_shared.blood`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedEntry {
    pub table: u64,
    pub fill_gen: u64,
    pub meaning_gen: u64,
    pub frame: u64,
    pub len: u16,
    pub tex_cnt: u16,
    pub b0: u16,
    pub b1: u16,
    pub b2: u16,
    pub b3: u16,
    pub digest: u32,
    pub epoch0: u32,
    pub epoch1: u32,
    pub epoch2: u32,
    pub epoch3: u32,
}

const _: () = assert!(std::mem::size_of::<SharedEntry>() == 64);

/// Query struct matching `kernels::HitQuery` in `table_shared.blood`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HitQuery {
    pub table: u64,
    pub cur_fill_hi: u64,
    pub cur_meaning_gen: u64,
    pub cur_frame: u64,
    pub out_len: u32,
    pub out_digest: u32,
}

/// What [`BloodTableShared::probe_raw`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// A validated entry: its slot count and write-generation digest.
    Hit(u16, u32),
    /// The table has an entry that no longer holds.
    Stale,
    /// The table has no entry.
    Absent,
}

unsafe extern "C" {
    fn victory_blood_table_shared_put(
        ctrl: *mut u8,
        ctrl_len: usize,
        entries: *mut SharedEntry,
        entries_len: usize,
        mask: u64,
        entry: *const SharedEntry,
    ) -> u32;

    fn victory_blood_table_shared_hit(
        ctrl: *const u8,
        ctrl_len: usize,
        entries: *const SharedEntry,
        entries_len: usize,
        mask: u64,
        key_epochs: *const u32,
        key_epochs_len: usize,
        query: *const HitQuery,
    ) -> u64;

    fn victory_blood_table_shared_invalidate(
        ctrl: *const u8,
        ctrl_len: usize,
        entries: *mut SharedEntry,
        entries_len: usize,
        mask: u64,
        table: u64,
    ) -> u32;
}

/// Fixed-capacity 16-way SIMD SwissMap L1 backed by Blood kernels.
/// Clears automatically at 7/8 load factor so no heap rehash or tombstones occur.
pub struct BloodTableShared {
    ctrl: Box<[u8]>,
    entries: Box<[SharedEntry]>,
    mask: u64,
    occupied: usize,
    limit: usize,
}

impl BloodTableShared {
    pub fn with_log2(log2: u32) -> Self {
        let log2 = log2.clamp(6, 16);
        let cap = 1usize << log2;
        Self {
            ctrl: vec![CTRL_EMPTY; cap + 16].into_boxed_slice(),
            entries: vec![SharedEntry::default(); cap].into_boxed_slice(),
            mask: (cap - 1) as u64,
            occupied: 0,
            limit: cap - (cap >> 3),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.ctrl.len() + self.entries.len() * std::mem::size_of::<SharedEntry>()
    }

    #[inline]
    pub fn occupied(&self) -> usize {
        self.occupied
    }

    #[inline]
    pub fn would_clear_on_put(&self) -> bool {
        self.occupied >= self.limit
    }

    #[inline]
    pub fn clear(&mut self) {
        self.ctrl.fill(CTRL_EMPTY);
        self.occupied = 0;
    }

    #[inline]
    pub fn put(&mut self, entry: SharedEntry) {
        if self.occupied >= self.limit {
            self.clear();
        }
        // SAFETY: `ctrl.len() == mask + 17`, `entries.len() == mask + 1`, and Blood
        // validates all indices upfront (`calls=0 setjmp=0`).
        let inserted = unsafe {
            victory_blood_table_shared_put(
                self.ctrl.as_mut_ptr(),
                self.ctrl.len(),
                self.entries.as_mut_ptr(),
                self.entries.len(),
                self.mask,
                &entry,
            )
        };
        if inserted == 1 {
            self.occupied += 1;
        }
    }

    /// Looks `table` up and validates its entry (an entry without textures holds across frames).
    ///
    /// # Safety
    /// `key_epochs_ptr` must point to at least [`KEY_BUCKETS`] (`65536`) live `u32` elements
    /// (atomically updated on texture retires).
    #[inline]
    pub unsafe fn probe_raw(
        &self,
        table: u64,
        cur_fill_hi: u64,
        cur_meaning_gen: u64,
        cur_frame: u64,
        key_epochs_ptr: *const u32,
    ) -> Probe {
        let q = HitQuery {
            table,
            cur_fill_hi,
            cur_meaning_gen,
            cur_frame,
            out_len: 0,
            out_digest: 0,
        };
        // SAFETY: caller guarantees `key_epochs_ptr` covers `KEY_BUCKETS` live `u32`s;
        // `ctrl`, `entries`, and `q` are live for the duration of the call.
        let packed = unsafe {
            victory_blood_table_shared_hit(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.entries.as_ptr(),
                self.entries.len(),
                self.mask,
                key_epochs_ptr,
                KEY_BUCKETS,
                &q,
            )
        };
        match packed {
            0 => Probe::Absent,
            p if p >> 63 != 0 => Probe::Hit((p >> 32) as u16, p as u32),
            _ => Probe::Stale,
        }
    }

    /// Safe wrapper for tests and callers holding a `key_epochs` slice.
    #[inline]
    pub fn hit(
        &self,
        table: u64,
        cur_fill_hi: u64,
        cur_meaning_gen: u64,
        cur_frame: u64,
        key_epochs: &[u32],
    ) -> Option<(u16, u32)> {
        if key_epochs.len() < KEY_BUCKETS {
            return None;
        }
        // SAFETY: length verified above.
        match unsafe { self.probe_raw(table, cur_fill_hi, cur_meaning_gen, cur_frame, key_epochs.as_ptr()) } {
            Probe::Hit(len, digest) => Some((len, digest)),
            Probe::Stale | Probe::Absent => None,
        }
    }

    #[inline]
    pub fn invalidate(&mut self, table: u64) -> bool {
        // SAFETY: `ctrl` and `entries` are valid live slices matching `mask`.
        unsafe {
            victory_blood_table_shared_invalidate(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.entries.as_mut_ptr(),
                self.entries.len(),
                self.mask,
                table,
            ) == 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(table: u64, fg: u32, digest: u32, mg: u64, frame: u64, len: u16, tex: &[(u16, u32)]) -> SharedEntry {
        let mut e = SharedEntry {
            table,
            fill_gen: (u64::from(fg) << 32) | u64::from(digest),
            meaning_gen: mg,
            frame,
            len,
            tex_cnt: tex.len() as u16,
            digest,
            ..Default::default()
        };
        if let Some(&(b, ep)) = tex.first() { e.b0 = b; e.epoch0 = ep; }
        if let Some(&(b, ep)) = tex.get(1) { e.b1 = b; e.epoch1 = ep; }
        if let Some(&(b, ep)) = tex.get(2) { e.b2 = b; e.epoch2 = ep; }
        if let Some(&(b, ep)) = tex.get(3) { e.b3 = b; e.epoch3 = ep; }
        e
    }

    #[test]
    fn put_hit_validate_invalidate_and_wrap() {
        let mut map = BloodTableShared::with_log2(DEFAULT_LOG2);
        assert_eq!(map.capacity(), 4096);
        assert_eq!(map.allocated_bytes(), 4112 + 4096 * 64);

        let mut epochs = vec![0u32; KEY_BUCKETS];
        epochs[7] = 11;
        epochs[42] = 22;
        epochs[1000] = 33;
        epochs[65535] = 44;

        let t = 0x1000_2000u64;
        let e = mk(t, 5, 0xdead_beef, 9, 100, 12, &[(7, 11), (42, 22), (1000, 33), (65535, 44)]);
        map.put(e);

        assert_eq!(map.hit(t, 5u64 << 32, 9, 100, &epochs), Some((12, 0xdead_beef)));
        // Mismatched fill_gen hi, meaning_gen, frame -> miss.
        assert_eq!(map.hit(t, 6u64 << 32, 9, 100, &epochs), None);
        assert_eq!(map.hit(t, 5u64 << 32, 10, 100, &epochs), None);
        assert_eq!(map.hit(t, 5u64 << 32, 9, 101, &epochs), None);
        // Texture epoch bump on slot 3 -> miss.
        epochs[65535] = 45;
        assert_eq!(map.hit(t, 5u64 << 32, 9, 100, &epochs), None);
        epochs[65535] = 44;
        assert_eq!(map.hit(t, 5u64 << 32, 9, 100, &epochs), Some((12, 0xdead_beef)));

        // Invalidate sets fill_gen = 0 without disturbing neighbors.
        assert!(map.invalidate(t));
        assert_eq!(map.hit(t, 5u64 << 32, 9, 100, &epochs), None);
        assert!(!map.invalidate(t + 32));

        // Update in place and verify 7/8 auto-clear keeps map healthy.
        for i in 0..4000u64 {
            map.put(mk(0x2000_0000 + i * 32, 1, i as u32, 3, 7, 4, &[(7, 11)]));
        }
        assert_eq!(
            map.hit(0x2000_0000 + 3999 * 32, 1u64 << 32, 3, 7, &epochs),
            Some((4, 3999))
        );
    }

    #[test]
    fn an_entry_without_textures_holds_across_frames_and_stale_is_not_absent() {
        let mut map = BloodTableShared::with_log2(6);
        let mut epochs = vec![0u32; KEY_BUCKETS];
        epochs[7] = 11;
        let (plain, textured) = (0x4000_0000u64, 0x4000_0040u64);
        map.put(mk(plain, 5, 1, 9, 100, 12, &[]));
        map.put(mk(textured, 5, 2, 9, 100, 12, &[(7, 11)]));
        // SAFETY: `epochs` holds `KEY_BUCKETS` words.
        let probe = |t: u64, fg: u64, mg: u64, frame: u64| unsafe { map.probe_raw(t, fg << 32, mg, frame, epochs.as_ptr()) };
        assert_eq!(probe(plain, 5, 9, 100), Probe::Hit(12, 1));
        assert_eq!(probe(plain, 5, 9, 103), Probe::Hit(12, 1), "nothing to touch in a new frame");
        assert_eq!(probe(textured, 5, 9, 100), Probe::Hit(12, 2));
        assert_eq!(probe(textured, 5, 9, 101), Probe::Stale, "its texture is touched once a frame");
        assert_eq!(probe(plain, 6, 9, 100), Probe::Stale, "filled again");
        assert_eq!(probe(plain, 5, 10, 100), Probe::Stale, "an import moved");
        assert_eq!(probe(0x4000_0080, 5, 9, 100), Probe::Absent);
    }

    #[test]
    fn ctrl_mirror_handles_slot_near_end() {
        let mut map = BloodTableShared::with_log2(6); // 64 slots
        let epochs = vec![0u32; KEY_BUCKETS];
        for i in 0..55u64 {
            map.put(mk(0x3000_0000 + i * 64, 2, i as u32, 1, 1, 8, &[]));
        }
        for i in 0..55u64 {
            assert_eq!(
                map.hit(0x3000_0000 + i * 64, 2u64 << 32, 1, 1, &epochs),
                Some((8, i as u32)),
                "entry {i}"
            );
        }
    }
}
