//! Rust bindings for `blood/kernels/table_shared_v2.blood` (W10-05):
//! 32-way AVX2 `vpmovmskb` SwissTable probing, wide tag-index ops, fused
//! Acquire-atomic epoch + volatile validation, and single-line `recent` set probing.
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported;
//! `VICTORY_BLOOD_TABLE_SHARED_V2=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::root_args::RecentProbe;
use crate::table_shared::{HitQuery, KEY_BUCKETS, Probe, SharedEntry};
use crate::table_shared_ops::TsoTex;

pub const CTRL_DELETED: u8 = 0x80;
pub const CTRL_EMPTY: u8 = 0xff;
pub const DEFAULT_LOG2: u32 = 12;
pub const NOT_FOUND: u32 = u32::MAX;

/// Result of [`WideTagIndex::put`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidePut {
    /// Updated an existing live slot.
    Updated(usize),
    /// Inserted into a previously empty slot.
    InsertedEmpty(usize),
    /// Inserted into a previously deleted tombstone slot.
    ReusedTombstone(usize),
}

/// Result of [`validate_epochs_vol_raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpochsVol {
    /// At least one texture epoch did not match `KEY_EPOCH`.
    Stale,
    /// All epochs matched and no texture is volatile.
    ValidClean,
    /// All epochs matched and at least one texture is volatile.
    ValidVolatile,
}

unsafe extern "C" {
    fn victory_blood_table_shared_v2_anchor() -> u64;
    fn victory_blood_tshv2_put(
        ctrl: *mut u8,
        ctrl_len: usize,
        entries: *mut SharedEntry,
        entries_len: usize,
        mask: u64,
        entry: *const SharedEntry,
    ) -> u32;
    fn victory_blood_tshv2_hit(
        ctrl: *const u8,
        ctrl_len: usize,
        entries: *const SharedEntry,
        entries_len: usize,
        mask: u64,
        key_epochs: *const u32,
        key_epochs_len: usize,
        query: *const HitQuery,
    ) -> u64;
    fn victory_blood_tshv2_invalidate(
        ctrl: *const u8,
        ctrl_len: usize,
        entries: *mut SharedEntry,
        entries_len: usize,
        mask: u64,
        table: u64,
    ) -> u32;
    fn victory_blood_tshv2_wide_find(
        ctrl: *const u8,
        ctrl_len: usize,
        tags: *const u64,
        tags_len: usize,
        mask: u64,
        table: u64,
    ) -> u32;
    fn victory_blood_tshv2_wide_put(
        ctrl: *mut u8,
        ctrl_len: usize,
        tags: *mut u64,
        tags_len: usize,
        mask: u64,
        table: u64,
    ) -> u32;
    fn victory_blood_tshv2_wide_remove(
        ctrl: *mut u8,
        ctrl_len: usize,
        tags: *mut u64,
        tags_len: usize,
        mask: u64,
        table: u64,
    ) -> u32;
    fn victory_blood_tshv2_validate_epochs_vol(
        tex: *const TsoTex,
        tex_len: usize,
        key_epochs: *const u32,
        key_epochs_len: usize,
    ) -> u32;
    fn victory_blood_tshv2_recent_probe_line(
        set_bytes: *const u8,
        set_bytes_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;
    fn victory_blood_tshv2_recent_victim_line(
        set_bytes: *const u8,
        set_bytes_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;
}

/// Ensures the linker retains all `table_shared_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_table_shared_v2_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `table_shared_v2.blood`.
#[inline]
pub fn supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

static ON: AtomicU8 = AtomicU8::new(0);

/// Whether `table_shared_v2` Blood kernels are enabled (default ON when supported;
/// `VICTORY_BLOOD_TABLE_SHARED_V2=0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => enabled_cold(),
    }
}

#[cold]
fn enabled_cold() -> bool {
    let env_on = std::env::var("VICTORY_BLOOD_TABLE_SHARED_V2")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Fixed-capacity 32-way AVX2 `vpmovmskb` SwissTable backed by `table_shared_v2.blood`.
/// Clears automatically at 7/8 load factor so no heap rehash or tombstones occur.
pub struct BloodTableSharedV2 {
    ctrl: Box<[u8]>,
    entries: Box<[SharedEntry]>,
    mask: u64,
    occupied: usize,
    limit: usize,
}

impl BloodTableSharedV2 {
    pub fn with_log2(log2: u32) -> Self {
        let log2 = log2.clamp(5, 16);
        let cap = 1usize << log2;
        Self {
            ctrl: vec![CTRL_EMPTY; cap + 32].into_boxed_slice(),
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
    pub fn occupied(&self) -> usize {
        self.occupied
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
        // SAFETY: `ctrl.len() == mask + 33`, `entries.len() == mask + 1`.
        let rc = unsafe {
            victory_blood_tshv2_put(
                self.ctrl.as_mut_ptr(),
                self.ctrl.len(),
                self.entries.as_mut_ptr(),
                self.entries.len(),
                self.mask,
                &entry,
            )
        };
        if rc == 1 {
            self.occupied += 1;
        }
    }

    /// Looks `table` up and validates its entry with Acquire-atomic `key_epochs` loads.
    ///
    /// # Safety
    /// `key_epochs_ptr` must point to at least [`KEY_BUCKETS`] live `u32` elements.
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
        // SAFETY: caller guarantees `key_epochs_ptr` covers `KEY_BUCKETS` live `u32`s.
        let packed = unsafe {
            victory_blood_tshv2_hit(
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
        // SAFETY: length checked above.
        match unsafe {
            self.probe_raw(table, cur_fill_hi, cur_meaning_gen, cur_frame, key_epochs.as_ptr())
        } {
            Probe::Hit(len, digest) => Some((len, digest)),
            Probe::Stale | Probe::Absent => None,
        }
    }

    #[inline]
    pub fn invalidate(&mut self, table: u64) -> bool {
        // SAFETY: `ctrl` and `entries` match `mask`.
        unsafe {
            victory_blood_tshv2_invalidate(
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

/// 32-way AVX2 `vpmovmskb` tag-only SwissTable index for `wide` entries (with tombstones).
pub struct WideTagIndex {
    ctrl: Box<[u8]>,
    tags: Box<[u64]>,
    mask: u64,
    occupied: usize,
    tombstones: usize,
    limit: usize,
}

impl WideTagIndex {
    pub fn with_log2(log2: u32) -> Self {
        let log2 = log2.clamp(5, 16);
        let cap = 1usize << log2;
        Self {
            ctrl: vec![CTRL_EMPTY; cap + 32].into_boxed_slice(),
            tags: vec![0u64; cap].into_boxed_slice(),
            mask: (cap - 1) as u64,
            occupied: 0,
            tombstones: 0,
            limit: cap - (cap >> 2),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.tags.len()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.ctrl.fill(CTRL_EMPTY);
        self.tags.fill(0);
        self.occupied = 0;
        self.tombstones = 0;
    }

    #[inline]
    pub fn needs_clear_before_put(&self) -> bool {
        self.occupied + self.tombstones >= self.limit
    }

    #[inline]
    pub fn find(&self, table: u64) -> Option<usize> {
        // SAFETY: `ctrl.len() == mask + 33`, `tags.len() == mask + 1`.
        let rc = unsafe {
            victory_blood_tshv2_wide_find(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.tags.as_ptr(),
                self.tags.len(),
                self.mask,
                table,
            )
        };
        (rc != NOT_FOUND).then_some(rc as usize)
    }

    #[inline]
    pub fn put(&mut self, table: u64) -> Option<WidePut> {
        if self.needs_clear_before_put() {
            self.clear();
        }
        // SAFETY: `ctrl.len() == mask + 33`, `tags.len() == mask + 1`.
        let rc = unsafe {
            victory_blood_tshv2_wide_put(
                self.ctrl.as_mut_ptr(),
                self.ctrl.len(),
                self.tags.as_mut_ptr(),
                self.tags.len(),
                self.mask,
                table,
            )
        };
        if rc == NOT_FOUND {
            return None;
        }
        let slot = (rc & 0x3fff_ffff) as usize;
        match rc >> 30 {
            0 => Some(WidePut::Updated(slot)),
            2 => {
                self.occupied += 1;
                Some(WidePut::InsertedEmpty(slot))
            }
            3 => {
                self.occupied += 1;
                self.tombstones = self.tombstones.saturating_sub(1);
                Some(WidePut::ReusedTombstone(slot))
            }
            _ => None,
        }
    }

    #[inline]
    pub fn remove(&mut self, table: u64) -> Option<usize> {
        // SAFETY: `ctrl.len() == mask + 33`, `tags.len() == mask + 1`.
        let rc = unsafe {
            victory_blood_tshv2_wide_remove(
                self.ctrl.as_mut_ptr(),
                self.ctrl.len(),
                self.tags.as_mut_ptr(),
                self.tags.len(),
                self.mask,
                table,
            )
        };
        if rc == NOT_FOUND {
            return None;
        }
        self.occupied = self.occupied.saturating_sub(1);
        self.tombstones += 1;
        Some(rc as usize)
    }
}

/// Fused 4-way Acquire-atomic texture epoch validation + `volatile` bit scan.
///
/// # Safety
/// `tex_ptr` must point to `tex_len` initialized [`TsoTex`] values; `key_epochs_ptr` must
/// point to at least [`KEY_BUCKETS`] live `u32` elements.
#[inline]
pub unsafe fn validate_epochs_vol_raw(
    tex_ptr: *const TsoTex,
    tex_len: usize,
    key_epochs_ptr: *const u32,
) -> EpochsVol {
    if tex_len == 0 {
        return EpochsVol::ValidClean;
    }
    // SAFETY: caller guarantees valid slices.
    match unsafe { victory_blood_tshv2_validate_epochs_vol(tex_ptr, tex_len, key_epochs_ptr, KEY_BUCKETS) } {
        1 => EpochsVol::ValidClean,
        2 => EpochsVol::ValidVolatile,
        _ => EpochsVol::Stale,
    }
}

/// Single-pointer 64B `Set` probe for `table_store_recent::Recent::get`.
///
/// # Safety
/// `set_ptr` must point to at least 48 readable bytes laid out as `[u64; 4]` keys
/// followed by `[u32; 4]` frames (matching `table_store_recent::Set`).
#[inline]
pub unsafe fn recent_probe_line_raw(set_ptr: *const u8, key: u64, frame: u32) -> RecentProbe {
    // SAFETY: caller guarantees 48 readable bytes at `set_ptr`.
    let raw = unsafe { victory_blood_tshv2_recent_probe_line(set_ptr, 48, key, frame) };
    let w = (raw & 3) as usize;
    if raw & 4 != 0 {
        RecentProbe::Hit(w)
    } else if raw & 8 != 0 {
        RecentProbe::Refilled(w)
    } else {
        RecentProbe::Absent(w)
    }
}

/// Single-pointer 64B `Set` victim selector for `table_store_recent::Recent::put`.
///
/// # Safety
/// `set_ptr` must point to at least 48 readable bytes laid out as `[u64; 4]` keys
/// followed by `[u32; 4]` frames (matching `table_store_recent::Set`).
#[inline]
pub unsafe fn recent_victim_line_raw(set_ptr: *const u8, key: u64, frame: u32) -> usize {
    // SAFETY: caller guarantees 48 readable bytes at `set_ptr`.
    (unsafe { victory_blood_tshv2_recent_victim_line(set_ptr, 48, key, frame) } & 3) as usize
}
