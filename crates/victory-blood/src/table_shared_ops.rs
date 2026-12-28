//! Rust bindings for `blood/kernels/table_shared_ops.blood`:
//! - `validate_bucket` / `validate_hash` / `validate_soa`: 4-way parallel acquire-atomic epoch checks
//! - `dedup_tex`: AVX2 `u64x4` linear dedup for `total <= 8`, generation-stamped 128-slot flat table
//!   for `total <= 96` (zero `memset`, zero `vzeroupper`, zero inner-loop bounds traps).

use crate::stamp_memo::RecordedTex;

pub const KEY_BUCKETS: usize = 1 << 16;
pub const GEN_SLOTS: usize = 128;

/// Shared 16-byte `#[repr(C)]` layout matching `kernels::TsoTex` and
/// `victory_gpu::list::table_shared::Tex` (`bucket` fills the 2 padding bytes after `volatile`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TsoTex {
    pub key: u64,
    pub epoch: u32,
    pub volatile: u8,
    pub pad: u8,
    pub bucket: u16,
}

const _: () = assert!(std::mem::size_of::<TsoTex>() == 16);

/// 16-byte slot in the per-thread generation-stamped 128-slot flat dedup table.
/// Keeping `epoch` adjacent to `key` means each hash probe touches one cache line.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenSlot {
    pub key: u64,
    pub epoch: u32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<GenSlot>() == 16);

unsafe extern "C" {
    fn victory_blood_ts_validate_bucket(
        tex: *const TsoTex,
        tex_len: usize,
        key_epochs: *const u32,
        key_epochs_len: usize,
    ) -> u32;

    fn victory_blood_ts_validate_hash(
        tex: *const TsoTex,
        tex_len: usize,
        key_epochs: *const u32,
        key_epochs_len: usize,
    ) -> u32;

    fn victory_blood_ts_validate_soa(
        buckets: *const u16,
        buckets_len: usize,
        epochs: *const u32,
        epochs_len: usize,
        key_epochs: *const u32,
        key_epochs_len: usize,
    ) -> u32;

    fn victory_blood_ts_dedup_tex(
        out_keys: *mut u64,
        out_keys_len: usize,
        out_tex: *mut TsoTex,
        out_tex_len: usize,
        cur_len: u64,
        items: *const RecordedTex,
        items_len: usize,
        slots: *mut GenSlot,
        slots_len: usize,
        cur_gen: u32,
    ) -> u64;

    fn victory_blood_ts_dedup_gen128(
        out_keys: *mut u64,
        out_keys_len: usize,
        out_tex: *mut TsoTex,
        out_tex_len: usize,
        cur_len: u64,
        items: *const RecordedTex,
        items_len: usize,
        slots: *mut GenSlot,
        slots_len: usize,
        cur_gen: u32,
    ) -> u64;
}

/// Validates every texture epoch using precomputed `TsoTex::bucket` with 4-way parallel
/// acquire loads (`key_epochs_ptr` must cover [`KEY_BUCKETS`] live `u32` elements).
///
/// # Safety
/// `tex_ptr` must point to `tex_len` initialized [`TsoTex`] values; `key_epochs_ptr` must
/// point to at least [`KEY_BUCKETS`] live `u32` values (atomically updated on texture retires).
#[inline]
pub unsafe fn validate_bucket_raw(
    tex_ptr: *const TsoTex,
    tex_len: usize,
    key_epochs_ptr: *const u32,
) -> bool {
    if tex_len == 0 {
        return true;
    }
    // SAFETY: caller guarantees `tex_ptr..tex_len` and `key_epochs_ptr..KEY_BUCKETS` are valid.
    unsafe { victory_blood_ts_validate_bucket(tex_ptr, tex_len, key_epochs_ptr, KEY_BUCKETS) == 1 }
}

/// Validates every texture epoch by hashing `TsoTex::key` on the fly.
///
/// # Safety
/// Same as [`validate_bucket_raw`].
#[inline]
pub unsafe fn validate_hash_raw(
    tex_ptr: *const TsoTex,
    tex_len: usize,
    key_epochs_ptr: *const u32,
) -> bool {
    if tex_len == 0 {
        return true;
    }
    // SAFETY: caller guarantees valid slices.
    unsafe { victory_blood_ts_validate_hash(tex_ptr, tex_len, key_epochs_ptr, KEY_BUCKETS) == 1 }
}

/// Validates texture epochs from SoA `buckets` and `epochs` slices.
#[inline]
pub fn validate_soa(buckets: &[u16], epochs: &[u32], key_epochs: &[u32]) -> bool {
    if epochs.is_empty() {
        return true;
    }
    if buckets.len() < epochs.len() || key_epochs.len() < KEY_BUCKETS {
        return false;
    }
    // SAFETY: lengths verified above.
    unsafe {
        victory_blood_ts_validate_soa(
            buckets.as_ptr(),
            buckets.len(),
            epochs.as_ptr(),
            epochs.len(),
            key_epochs.as_ptr(),
            key_epochs.len(),
        ) == 1
    }
}

/// Lazy per-thread generation-stamped 128-slot flat dedup scratch table.
/// Allocates 0 bytes for threads whose batches never exceed `len + items.len() <= 8`.
pub struct DedupScratch {
    slots: Option<Box<[GenSlot; GEN_SLOTS]>>,
    cur_gen: u32,
}

impl DedupScratch {
    pub const fn new() -> Self {
        Self { slots: None, cur_gen: 0 }
    }

    #[inline]
    fn next_gen(&mut self) -> (*mut GenSlot, usize, u32) {
        let slots = self
            .slots
            .get_or_insert_with(|| Box::new([GenSlot::default(); GEN_SLOTS]));
        let next = self.cur_gen.wrapping_add(1);
        if next == 0 {
            slots.fill(GenSlot::default());
            self.cur_gen = 1;
        } else {
            self.cur_gen = next;
        }
        (slots.as_mut_ptr(), GEN_SLOTS, self.cur_gen)
    }

    /// Deduplicates `items` into raw `(out_keys, out_tex)` buffers with capacity `cap`
    /// starting at `cur_len`. Never constructs a Rust `&mut [TsoTex]` over uninitialized tail slots.
    ///
    /// # Safety
    /// - `out_keys` must be valid for writes up to `cap` `u64` elements, with `0..cur_len` initialized.
    /// - `out_tex` must be valid for writes up to `cap` [`TsoTex`] elements.
    #[inline]
    pub unsafe fn dedup_into_raw(
        &mut self,
        out_keys: *mut u64,
        out_tex: *mut TsoTex,
        cap: usize,
        cur_len: usize,
        items: &[RecordedTex],
    ) -> Option<usize> {
        let need = cur_len.checked_add(items.len())?;
        if need > cap || need > 96 {
            return None;
        }
        if items.is_empty() {
            return Some(cur_len);
        }
        let res = if need <= 8 {
            let mut dummy = GenSlot::default();
            // SAFETY: caller guarantees `out_keys..cap` and `out_tex..cap` are writable;
            // Blood never touches `slots` when `need <= 8`.
            unsafe {
                victory_blood_ts_dedup_tex(
                    out_keys,
                    cap,
                    out_tex,
                    cap,
                    cur_len as u64,
                    items.as_ptr(),
                    items.len(),
                    &mut dummy,
                    0,
                    1,
                )
            }
        } else {
            let (slots_ptr, slots_len, cur_gen) = self.next_gen();
            // SAFETY: caller guarantees `out_keys..cap` and `out_tex..cap` are writable;
            // `slots_ptr` holds `GEN_SLOTS` live entries and `cur_gen != 0`.
            unsafe {
                victory_blood_ts_dedup_gen128(
                    out_keys,
                    cap,
                    out_tex,
                    cap,
                    cur_len as u64,
                    items.as_ptr(),
                    items.len(),
                    slots_ptr,
                    slots_len,
                    cur_gen,
                )
            }
        };
        (res != u64::MAX).then_some(res as usize)
    }

    /// Deduplicates `items` into `(out_keys, out_tex)` starting at `cur_len`.
    /// Returns `Some(new_len)` on success, or `None` if `cur_len + items.len() > 96`
    /// or output slices lack capacity.
    #[inline]
    pub fn dedup_into(
        &mut self,
        out_keys: &mut [u64],
        out_tex: &mut [TsoTex],
        cur_len: usize,
        items: &[RecordedTex],
    ) -> Option<usize> {
        let cap = out_keys.len().min(out_tex.len());
        // SAFETY: `cap` bounds both live slices.
        unsafe { self.dedup_into_raw(out_keys.as_mut_ptr(), out_tex.as_mut_ptr(), cap, cur_len, items) }
    }
}

impl Default for DedupScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bkt(key: u64) -> u16 {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as u16
    }

    #[test]
    fn validate_and_dedup_parity() {
        let mut epochs = vec![0u32; KEY_BUCKETS];
        for (i, e) in epochs.iter_mut().enumerate() {
            *e = (i as u32).wrapping_mul(7).wrapping_add(3);
        }
        let mut tex = Vec::new();
        let mut bkts = Vec::new();
        let mut eps = Vec::new();
        for i in 0..37u64 {
            let k = 0x2000_0000 + i * 0x1040;
            let b = bkt(k);
            let ep = epochs[b as usize];
            tex.push(TsoTex { key: k, epoch: ep, volatile: (i & 1) as u8, pad: 0, bucket: b });
            bkts.push(b);
            eps.push(ep);
        }
        unsafe {
            assert!(validate_bucket_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()));
            assert!(validate_hash_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()));
        }
        assert!(validate_soa(&bkts, &eps, &epochs));
        let stale_b = tex[19].bucket as usize;
        epochs[stale_b] = epochs[stale_b].wrapping_add(1);
        unsafe {
            assert!(!validate_bucket_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()));
            assert!(!validate_hash_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()));
        }
        assert!(!validate_soa(&bkts, &eps, &epochs));

        // Dedup across small (<=8) and gen128 (>8) paths plus >96 refusal.
        let mut scratch = DedupScratch::new();
        for &(cur_len, n) in &[(0usize, 4usize), (4, 4), (4, 11), (8, 32), (16, 64)] {
            let mut keys = vec![0u64; cur_len + n];
            let mut out = vec![TsoTex::default(); cur_len + n];
            for i in 0..cur_len {
                let k = 0x1000_0000 + (i as u64) * 0x1040;
                keys[i] = k;
                out[i] = TsoTex { key: k, epoch: i as u32, volatile: 0, pad: 0, bucket: bkt(k) };
            }
            let mut items = Vec::with_capacity(n);
            let mut expected = keys[..cur_len].to_vec();
            for i in 0..n {
                let k = if i % 7 == 0 {
                    0
                } else if i % 4 == 3 && cur_len > 0 {
                    keys[i % cur_len]
                } else if i % 5 == 4 && i > 1 {
                    0x5000_0000 + ((i - 1) as u64) * 0x1340
                } else {
                    0x5000_0000 + (i as u64) * 0x1340
                };
                items.push(RecordedTex { key: k, epoch: i as u32, volatile: (i & 1) as u32 });
                if k != 0 && !expected.contains(&k) {
                    expected.push(k);
                }
            }
            let got = scratch.dedup_into(&mut keys, &mut out, cur_len, &items).unwrap();
            assert_eq!(got, expected.len(), "cur={cur_len} n={n}");
            assert_eq!(&keys[..got], &expected[..]);
            for j in cur_len..got {
                assert_eq!(out[j].key, expected[j]);
                assert_eq!(out[j].bucket, bkt(expected[j]));
            }
        }
        // >96 falls back cleanly with None.
        let mut keys = vec![0u64; 100];
        let mut out = vec![TsoTex::default(); 100];
        let items = vec![RecordedTex { key: 1, epoch: 1, volatile: 0 }; 100];
        assert_eq!(scratch.dedup_into(&mut keys, &mut out, 0, &items), None);
    }
}
