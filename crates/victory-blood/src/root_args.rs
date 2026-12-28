//! Safe wrappers for `blood/kernels/root_args.blood`:
//! - `recent_probe` / `recent_victim`: single-pass AVX2 4-way probe and victim selection for `table_store_recent`.
//! - `exclude_probe`: single-slice 4-way set-associative AVX2 SoA probe for `roots::set::exclude_table_if_needed`.
//! - `addr_mask` / `collect_masked`: 64-slot `#[repr(C, u64)]` `Root` mask scan & zero-alloc extractor.
//! - `write_gen_pages` / `write_gen_chunks`: Acquire-atomic hash mix over `PAGE_GEN` / `CHUNK_GEN`.

pub const RECENT_WAYS: usize = 4;
pub const EXCLUDE_SETS: usize = 16;
pub const EXCLUDE_WAYS: usize = 4;
pub const EXCLUDE_LEN: usize = EXCLUDE_SETS * EXCLUDE_WAYS;
pub const ROOT_SLOTS: usize = 64;
pub const ROOT_WORDS: usize = ROOT_SLOTS * 2;
pub const SENTINEL: u32 = u32::MAX;

unsafe extern "C" {
    fn victory_blood_root_recent_probe(
        keys: *const u64,
        keys_len: usize,
        frames: *const u32,
        frames_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;

    fn victory_blood_root_recent_victim(
        keys: *const u64,
        keys_len: usize,
        frames: *const u32,
        frames_len: usize,
        key: u64,
        frame: u32,
    ) -> u32;

    fn victory_blood_root_exclude_probe(
        keys: *const u64,
        keys_len: usize,
        p0: u64,
        p1: u64,
    ) -> u32;

    fn victory_blood_root_addr_mask(roots: *const u64, roots_len: usize) -> u64;

    fn victory_blood_root_collect_masked(
        roots: *const u64,
        roots_len: usize,
        mask: u64,
        out_slots: *mut u32,
        out_slots_len: usize,
        out_addrs: *mut u64,
        out_addrs_len: usize,
    ) -> u32;

    fn victory_blood_root_write_gen_pages(
        base_addr: u64,
        buckets_mask: u64,
        first: u64,
        last: u64,
        acc: u64,
    ) -> u64;

    fn victory_blood_root_write_gen_chunks(
        base_addr: u64,
        buckets_mask: u64,
        first: u64,
        last: u64,
        acc: u64,
    ) -> u64;
}

/// Whether this CPU supports the AVX2 + BMI1 + BMI2 instructions used by `root_args.blood`.
#[inline]
pub fn supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
    })
}

/// Result of [`recent_probe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecentProbe {
    /// Exact match at way `0..4`.
    Hit(usize),
    /// Miss, but another fill of the same table sits at way `0..4` (victim).
    Refilled(usize),
    /// Miss; recommended victim way `0..4` (empty or oldest frame).
    Absent(usize),
}

/// Single-pass AVX2 4-way probe over `table_store_recent::Set`.
///
/// # Safety
/// `keys` must point to 4 live readable `u64` words and `frames` to 4 live readable `u32` words.
/// Relaxed concurrent writes are tolerated (caller re-validates under seqlock).
#[inline]
pub unsafe fn recent_probe_raw(keys: *const u64, frames: *const u32, key: u64, frame: u32) -> RecentProbe {
    // SAFETY: caller guarantees valid 4-element arrays.
    let raw = unsafe { victory_blood_root_recent_probe(keys, RECENT_WAYS, frames, RECENT_WAYS, key, frame) };
    let way = (raw & 3) as usize;
    if raw & 4 != 0 {
        RecentProbe::Hit(way)
    } else if raw & 8 != 0 {
        RecentProbe::Refilled(way)
    } else {
        RecentProbe::Absent(way)
    }
}

/// Safe wrapper around [`recent_probe_raw`].
#[inline]
pub fn recent_probe(keys: &[u64; RECENT_WAYS], frames: &[u32; RECENT_WAYS], key: u64, frame: u32) -> RecentProbe {
    // SAFETY: fixed-size arrays guarantee valid 4-element pointers.
    unsafe { recent_probe_raw(keys.as_ptr(), frames.as_ptr(), key, frame) }
}

/// Single-pass AVX2 4-way victim selector for `table_store_recent::Recent::put`.
///
/// # Safety
/// `keys` must point to 4 live readable `u64` words and `frames` to 4 live readable `u32` words.
#[inline]
pub unsafe fn recent_victim_raw(keys: *const u64, frames: *const u32, key: u64, frame: u32) -> usize {
    // SAFETY: caller guarantees valid 4-element arrays.
    (unsafe { victory_blood_root_recent_victim(keys, RECENT_WAYS, frames, RECENT_WAYS, key, frame) } & 3) as usize
}

/// Safe wrapper around [`recent_victim_raw`].
#[inline]
pub fn recent_victim(keys: &[u64; RECENT_WAYS], frames: &[u32; RECENT_WAYS], key: u64, frame: u32) -> usize {
    // SAFETY: fixed-size arrays guarantee valid 4-element pointers.
    unsafe { recent_victim_raw(keys.as_ptr(), frames.as_ptr(), key, frame) }
}

/// Single-slice 4-way set-associative SoA cache for `roots::set::exclude_table_if_needed`.
/// `keys[0..64]` holds `p0` and `keys[64..128]` holds `p1` (1024 B total, 0 extra bytes).
#[repr(C, align(32))]
#[derive(Clone)]
pub struct ExcludeCache {
    pub keys: [u64; EXCLUDE_LEN * 2],
    next_way: [u8; EXCLUDE_SETS],
}

impl Default for ExcludeCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ExcludeCache {
    pub const fn new() -> Self {
        Self {
            keys: [u64::MAX; EXCLUDE_LEN * 2],
            next_way: [0; EXCLUDE_SETS],
        }
    }

    #[inline]
    pub fn set_of(p0: u64, p1: u64) -> usize {
        let h = p0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ p1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((h >> 60) & 15) as usize
    }

    #[inline]
    pub fn probe(&self, p0: u64, p1: u64) -> bool {
        // SAFETY: `keys` is a fixed-size 128-element 32-byte-aligned array.
        unsafe { victory_blood_root_exclude_probe(self.keys.as_ptr(), EXCLUDE_LEN * 2, p0, p1) != 0 }
    }

    #[inline]
    pub fn insert(&mut self, p0: u64, p1: u64) {
        let set = Self::set_of(p0, p1);
        let way = usize::from(self.next_way[set] & 3);
        let idx = set * EXCLUDE_WAYS + way;
        self.keys[idx] = p0;
        self.keys[EXCLUDE_LEN + idx] = p1;
        self.next_way[set] = self.next_way[set].wrapping_add(1) & 3;
    }
}

/// Scans 64 `#[repr(C, u64)]` `Root` entries (`128` `u64` words) using AVX2 and returns
/// the bitmask of slots whose discriminant word equals `1`.
///
/// # Safety
/// `roots` must point to 128 initialized `u64` words (64 `#[repr(C, u64)]` pairs).
#[inline]
pub unsafe fn addr_mask_raw(roots: *const u64) -> u64 {
    // SAFETY: caller guarantees 128 readable `u64` words.
    unsafe { victory_blood_root_addr_mask(roots, ROOT_WORDS) }
}

/// Extracts active `(slot, address)` pairs from 64 `#[repr(C, u64)]` `Root` entries
/// filtered by `mask`. Returns the number of pairs written.
///
/// # Safety
/// `roots` must point to 128 initialized `u64` words; `out_slots` and `out_addrs` must each
/// have capacity for at least 64 elements and not alias `roots`.
#[inline]
pub unsafe fn collect_masked_raw(
    roots: *const u64,
    mask: u64,
    out_slots: *mut u32,
    out_addrs: *mut u64,
) -> usize {
    // SAFETY: caller guarantees non-aliasing valid buffers.
    unsafe {
        victory_blood_root_collect_masked(
            roots,
            ROOT_WORDS,
            mask,
            out_slots,
            ROOT_SLOTS,
            out_addrs,
            ROOT_SLOTS,
        ) as usize
    }
}

/// Acquire-atomic hash mix over `PaddedGen` (64 B stride) for `first..=last`.
///
/// # Safety
/// `base_addr + ((at & buckets_mask) * 64)` must be a valid 8-byte-aligned readable
/// `u64` / `AtomicU64` for every `at` in `first..=last`.
#[inline]
pub unsafe fn write_gen_pages_raw(
    base_addr: u64,
    buckets_mask: u64,
    first: u64,
    last: u64,
    acc: u64,
) -> u64 {
    // SAFETY: caller guarantees valid aligned atomic table spanning `buckets_mask + 1` entries.
    unsafe { victory_blood_root_write_gen_pages(base_addr, buckets_mask, first, last, acc) }
}

/// Acquire-atomic 4-way pipelined hash mix over contiguous `CHUNK_GEN` (8 B stride).
///
/// # Safety
/// `base_addr + ((at & buckets_mask) * 8)` must be a valid 8-byte-aligned readable
/// `u64` / `AtomicU64` for every `at` in `first..=last`.
#[inline]
pub unsafe fn write_gen_chunks_raw(
    base_addr: u64,
    buckets_mask: u64,
    first: u64,
    last: u64,
    acc: u64,
) -> u64 {
    // SAFETY: caller guarantees valid aligned atomic table spanning `buckets_mask + 1` entries.
    unsafe { victory_blood_root_write_gen_chunks(base_addr, buckets_mask, first, last, acc) }
}
