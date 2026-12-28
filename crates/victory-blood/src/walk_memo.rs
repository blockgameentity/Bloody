//! Safe Rust wrapper around `blood/kernels/walk_memo.blood` — a 16-way AVX2 SIMD
//! SwissMap + flat-slab arena for `victory_gpu::taint::walk_memo`.
//!
//! Replaces per-entry `Box<[[u32; 3]]>`, `Box<[(u32, u32)]>`, and `Box<[(u64, u64)]>`
//! heap allocations with three contiguous flat slabs and a 32-byte `WalkEntry` table,
//! eliminating allocator churn and pointer chasing on every root-table walk hit.

pub const STATUS_SKIP: u32 = 0;
pub const STATUS_LEARN: u32 = 1;
pub const STATUS_HIT: u32 = 2;
pub const STATUS_STALE: u32 = 3;
pub const STATUS_ERR: u32 = 4;

const CTRL_EMPTY: u8 = 0xff;
pub const FREES_LEN: usize = 1 << 18;

/// 32-byte compact descriptor stored in the 16-way SIMD SwissMap.
/// Must stay bit-identical to `WalkEntry` in `blood/kernels/walk_memo.blood`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkEntry {
    pub hash: u64,
    pub words_off: u32,
    pub frees_off: u32,
    pub ranges_off: u32,
    pub words_len: u16,
    pub frees_len: u16,
    pub uav_len: u16,
    pub tables_len: u16,
    pub placed_len: u16,
    pub uav_other: u16,
}

const _: () = assert!(std::mem::size_of::<WalkEntry>() == 32);

unsafe extern "C" {
    fn victory_blood_walk_memo_probe(
        ctrl: *const u8,
        ctrl_len: usize,
        entries: *const WalkEntry,
        entries_len: usize,
        seen: *mut u64,
        seen_len: usize,
        mask: u64,
        words_slab: *const u32,
        words_slab_len: usize,
        frees_slab: *const u32,
        frees_slab_len: usize,
        frees_table: *const u32,
        frees_table_len: usize,
        words: *const u32,
        words_len: usize,
        n_words: u64,
        out_res: *mut u64,
        out_res_len: usize,
    ) -> u32;

    fn victory_blood_walk_memo_put(
        ctrl: *mut u8,
        ctrl_len: usize,
        entries: *mut WalkEntry,
        entries_len: usize,
        mask: u64,
        words_slab: *const u32,
        words_slab_len: usize,
        words: *const u32,
        words_len: usize,
        entry: *const WalkEntry,
    ) -> u32;
}

/// Outcome of probing [`BloodWalkMemo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeOutcome<'a> {
    /// Hit: slices of `(uav, tables, uav_placed)` plus `uav_other`.
    Hit {
        uav: &'a [(u64, u64)],
        tables: &'a [(u64, u64)],
        placed: &'a [(u64, u64)],
        uav_other: usize,
    },
    /// Exact entry matched, but at least one kind-0 `entry_frees` changed.
    Stale(u64),
    /// Missed, but this table's hash was already seen before: learn on this walk.
    Learn(u64),
    /// First-time miss: admitted to `seen`, skip learning on this walk.
    Skip,
}

/// Per-thread Blood 16-way SIMD SwissMap + flat-slab walk memo.
pub struct BloodWalkMemo {
    ctrl: Vec<u8>,
    entries: Vec<WalkEntry>,
    seen: Vec<u64>,
    words_slab: Vec<u32>,
    frees_slab: Vec<u32>,
    ranges_slab: Vec<(u64, u64)>,
    mask: usize,
    len: usize,
    max_load: usize,
    max_words_u32: usize,
    max_frees_u32: usize,
    max_ranges: usize,
}

impl BloodWalkMemo {
    /// Creates a new walk memo with `1 << log2` SwissMap slots (`log2` clamped to `4..=17`).
    pub fn with_log2(log2: u32) -> Self {
        let log2 = log2.clamp(4, 17);
        let cap = 1usize << log2;
        Self {
            ctrl: vec![CTRL_EMPTY; cap + 16],
            entries: vec![WalkEntry::default(); cap],
            seen: vec![0u64; cap],
            words_slab: Vec::with_capacity(cap * 12),
            frees_slab: Vec::with_capacity(cap * 8),
            ranges_slab: Vec::with_capacity(cap * 4),
            mask: cap - 1,
            len: 0,
            // 75% load keeps SwissMap probe chains short (almost always 1 group).
            max_load: (cap * 3) / 4,
            // Bounded slab limits (~48 u32s/slot words, ~32 u32s/slot frees, ~16 ranges/slot).
            max_words_u32: cap * 48,
            max_frees_u32: cap * 32,
            max_ranges: cap * 16,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Clears all cached entries and resets the flat slabs (keeping allocated buffers).
    pub fn clear(&mut self) {
        self.ctrl.fill(CTRL_EMPTY);
        self.seen.fill(0);
        self.words_slab.clear();
        self.frees_slab.clear();
        self.ranges_slab.clear();
        self.len = 0;
    }

    /// Probes the Blood SIMD SwissMap for `words`, validating kind-0 free counts against
    /// `frees_table` (`FREES_LEN` `u32`s).
    ///
    /// # Safety
    /// `frees_table` must point to at least [`FREES_LEN`] readable `u32`s.
    #[inline]
    pub unsafe fn probe(&mut self, words: &[[u32; 3]], frees_table: *const u32) -> ProbeOutcome<'_> {
        // SAFETY: forwarded to `probe_with_frees`.
        unsafe { self.probe_with_frees(words, frees_table).0 }
    }

    /// Like [`probe`], also returning the entry's validated flat `[idx, count, ...]` frees slice
    /// on a [`ProbeOutcome::Hit`] so callers can populate an L0 cache without re-reading `frees_table`.
    ///
    /// # Safety
    /// `frees_table` must point to at least [`FREES_LEN`] readable `u32`s.
    #[inline]
    pub unsafe fn probe_with_frees(
        &mut self,
        words: &[[u32; 3]],
        frees_table: *const u32,
    ) -> (ProbeOutcome<'_>, &[u32]) {
        if words.is_empty() || words.len() > usize::from(u16::MAX) {
            return (ProbeOutcome::Skip, &[]);
        }
        let mut out_res = [0u64; 2];
        let words_u32_len = words.len() * 3;
        // SAFETY: `[u32; 3]` is contiguous `u32`s; all slice pointers/lengths match Blood guards;
        // caller guarantees `frees_table` has `FREES_LEN` readable `u32`s.
        let status = unsafe {
            victory_blood_walk_memo_probe(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.entries.as_ptr(),
                self.entries.len(),
                self.seen.as_mut_ptr(),
                self.seen.len(),
                self.mask as u64,
                self.words_slab.as_ptr(),
                self.words_slab.len(),
                self.frees_slab.as_ptr(),
                self.frees_slab.len(),
                frees_table,
                FREES_LEN,
                words.as_ptr().cast::<u32>(),
                words_u32_len,
                words.len() as u64,
                out_res.as_mut_ptr(),
                out_res.len(),
            )
        };
        match status {
            STATUS_HIT => {
                let slot = out_res[1] as usize;
                let e = self.entries[slot];
                let r_off = e.ranges_off as usize;
                let u = e.uav_len as usize;
                let t = e.tables_len as usize;
                let p = e.placed_len as usize;
                let total = u + t + p;
                debug_assert!(r_off + total <= self.ranges_slab.len());
                let base = &self.ranges_slab[r_off..r_off + total];
                let f_off = e.frees_off as usize;
                let f_end = f_off + (e.frees_len as usize) * 2;
                debug_assert!(f_end <= self.frees_slab.len());
                (
                    ProbeOutcome::Hit {
                        uav: &base[..u],
                        tables: &base[u..u + t],
                        placed: &base[u + t..],
                        uav_other: e.uav_other as usize,
                    },
                    &self.frees_slab[f_off..f_end],
                )
            }
            STATUS_STALE => (ProbeOutcome::Stale(out_res[0]), &[]),
            STATUS_LEARN => (ProbeOutcome::Learn(out_res[0]), &[]),
            _ => (ProbeOutcome::Skip, &[]),
        }
    }

    /// Inserts or updates a learned root table entry in the Blood SIMD SwissMap.
    #[allow(clippy::too_many_arguments)] // mirrors Blood SwissMap put kernel inputs
    pub fn put(
        &mut self,
        hash: u64,
        words: &[[u32; 3]],
        frees: &[(u32, u32)],
        uav: &[(u64, u64)],
        tables: &[(u64, u64)],
        placed: &[(u64, u64)],
        uav_other: usize,
    ) {
        if words.is_empty() {
            return;
        }
        let (Ok(words_len), Ok(frees_len), Ok(uav_len), Ok(tables_len), Ok(placed_len), Ok(uav_other_u16)) = (
            u16::try_from(words.len()),
            u16::try_from(frees.len()),
            u16::try_from(uav.len()),
            u16::try_from(tables.len()),
            u16::try_from(placed.len()),
            u16::try_from(uav_other),
        ) else {
            return;
        };

        let add_words = words.len() * 3;
        let add_frees = frees.len() * 2;
        let add_ranges = uav.len() + tables.len() + placed.len();

        if self.len >= self.max_load
            || self.words_slab.len() + add_words > self.max_words_u32
            || self.frees_slab.len() + add_frees > self.max_frees_u32
            || self.ranges_slab.len() + add_ranges > self.max_ranges
        {
            self.clear();
            if add_words > self.max_words_u32
                || add_frees > self.max_frees_u32
                || add_ranges > self.max_ranges
            {
                return;
            }
        }

        let words_off = self.words_slab.len() as u32;
        let frees_off = self.frees_slab.len() as u32;
        let ranges_off = self.ranges_slab.len() as u32;

        // SAFETY: `[u32; 3]` is contiguous `u32`s.
        let words_flat =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u32>(), add_words) };
        self.words_slab.extend_from_slice(words_flat);
        for &(idx, cnt) in frees {
            self.frees_slab.push(idx);
            self.frees_slab.push(cnt);
        }
        self.ranges_slab.extend_from_slice(uav);
        self.ranges_slab.extend_from_slice(tables);
        self.ranges_slab.extend_from_slice(placed);

        let entry = WalkEntry {
            hash,
            words_off,
            frees_off,
            ranges_off,
            words_len,
            frees_len,
            uav_len,
            tables_len,
            placed_len,
            uav_other: uav_other_u16,
        };

        // SAFETY: all slice pointers and lengths match Blood guards.
        let res = unsafe {
            victory_blood_walk_memo_put(
                self.ctrl.as_mut_ptr(),
                self.ctrl.len(),
                self.entries.as_mut_ptr(),
                self.entries.len(),
                self.mask as u64,
                self.words_slab.as_ptr(),
                self.words_slab.len(),
                words_flat.as_ptr(),
                words_flat.len(),
                &entry,
            )
        };
        if res == 1 {
            self.len += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_hit_stale_update_and_collision_safety() {
        let mut frees_table = vec![0u32; FREES_LEN];
        frees_table[7] = 3;
        frees_table[19] = 5;

        let mut memo = BloodWalkMemo::with_log2(6);
        let w_a: [[u32; 3]; 3] = [
            [0x4549_5676, 7, 1],
            [0x4549_5676, 19, 2],
            [0x4549_5676, 0x1234, 0x4000_0001],
        ];
        let w_b: [[u32; 3]; 3] = [
            [0x4549_5676, 8, 1],
            [0x4549_5676, 19, 2],
            [0x4549_5676, 0x5678, 0x4000_0001],
        ];

        // 1st probe: Skip (records in `seen`).
        assert_eq!(unsafe { memo.probe(&w_a, frees_table.as_ptr()) }, ProbeOutcome::Skip);
        // 2nd probe: Learn(hash).
        let h_a = match unsafe { memo.probe(&w_a, frees_table.as_ptr()) } {
            ProbeOutcome::Learn(h) => h,
            other => panic!("expected Learn, got {other:?}"),
        };
        assert_ne!(h_a, 0);

        memo.put(
            h_a,
            &w_a,
            &[(7, 3), (19, 5)],
            &[(0x1000, 0x200)],
            &[(0x2000, 0x400), (0x3000, 0x100)],
            &[(0x4000, 0x800)],
            2,
        );
        assert_eq!(memo.len(), 1);

        // 3rd probe: Hit with exact slices.
        assert_eq!(
            unsafe { memo.probe(&w_a, frees_table.as_ptr()) },
            ProbeOutcome::Hit {
                uav: &[(0x1000, 0x200)],
                tables: &[(0x2000, 0x400), (0x3000, 0x100)],
                placed: &[(0x4000, 0x800)],
                uav_other: 2,
            }
        );

        // Distinct table never matches w_a.
        assert_eq!(unsafe { memo.probe(&w_b, frees_table.as_ptr()) }, ProbeOutcome::Skip);

        // Bumping frees_table[19] invalidates w_a -> Stale(h_a).
        frees_table[19] = 6;
        assert_eq!(unsafe { memo.probe(&w_a, frees_table.as_ptr()) }, ProbeOutcome::Stale(h_a));

        // Re-putting updates in place without increasing `len`.
        memo.put(
            h_a,
            &w_a,
            &[(7, 3), (19, 6)],
            &[(0x9000, 0x100)],
            &[],
            &[],
            0,
        );
        assert_eq!(memo.len(), 1);
        assert_eq!(
            unsafe { memo.probe(&w_a, frees_table.as_ptr()) },
            ProbeOutcome::Hit {
                uav: &[(0x9000, 0x100)],
                tables: &[],
                placed: &[],
                uav_other: 0,
            }
        );
    }

    #[test]
    fn reset_on_load_cap_keeps_memo_healthy() {
        let frees_table = vec![0u32; FREES_LEN];
        let mut memo = BloodWalkMemo::with_log2(4); // cap 16, max_load 12
        for i in 0u32..40 {
            let w = [[0x4549_5676, i, i.wrapping_mul(17) + 1]];
            assert_eq!(unsafe { memo.probe(&w, frees_table.as_ptr()) }, ProbeOutcome::Skip);
            let h = match unsafe { memo.probe(&w, frees_table.as_ptr()) } {
                ProbeOutcome::Learn(h) => h,
                other => panic!("expected Learn for {i}, got {other:?}"),
            };
            memo.put(h, &w, &[], &[(u64::from(i) << 12, 64)], &[], &[], 0);
            assert_eq!(
                unsafe { memo.probe(&w, frees_table.as_ptr()) },
                ProbeOutcome::Hit {
                    uav: &[(u64::from(i) << 12, 64)],
                    tables: &[],
                    placed: &[],
                    uav_other: 0,
                }
            );
        }
        assert!(memo.len() <= 12);
    }
}
