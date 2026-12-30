//! `VICTORY_MEM_SERIESX_V4=1` — immediate OS page reclamation for read-once pipeline binary blobs.
//!
//! Default-OFF runtime switch (`1|on|true`, trimmed ASCII case-insensitive; cached `AtomicU8`;
//! no shader cache key change).
//!
//! When enabled, large owned `Vec<u8>` binary buffers consumed by `vkCreatePipelineBinariesKHR`
//! or exported and published by `BinaryStore` have their strictly interior full OS pages advised
//! `MADV_DONTNEED` immediately before `drop`, returning physical pages to the kernel without
//! waiting for mimalloc/glibc lazy purge thresholds or risking any allocator header/neighbor byte.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use victory_pipeline::{Binary, Entry};

/// Minimum buffer capacity eligible for explicit `MADV_DONTNEED` before `drop` (64 KiB).
/// Smaller blobs stay on the fast allocator free-list without extra syscall overhead.
pub const MIN_ADVISE_BYTES: usize = 64 << 10;

static ENABLED: AtomicU8 = AtomicU8::new(0);
static BLOBS_RELEASED: AtomicU64 = AtomicU64::new(0);
static BLOB_BYTES_RELEASED: AtomicU64 = AtomicU64::new(0);
static BLOB_ADVISED_BYTES: AtomicU64 = AtomicU64::new(0);
static BLOB_MADVISE_CALLS: AtomicU64 = AtomicU64::new(0);
static BLOB_MADVISE_FAILED: AtomicU64 = AtomicU64::new(0);

/// Snapshot of `pipeline_binary` reclamation counters for `mem_seriesx_v4.*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeriesXV4Counts {
    pub blobs_released: u64,
    pub blob_bytes_released: u64,
    pub blob_advised_bytes: u64,
    pub blob_madvise_calls: u64,
    pub blob_madvise_failed: u64,
}

/// Parses `VICTORY_MEM_SERIESX_V4` (`1|on|true`, trimmed ASCII case-insensitive).
#[inline]
pub fn parse_mem_seriesx_v4(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Whether `VICTORY_MEM_SERIESX_V4=1` is enabled (cached single relaxed atomic load).
#[inline]
pub fn mem_seriesx_v4() -> bool {
    match ENABLED.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(),
    }
}

#[cold]
fn init_enabled() -> bool {
    let on = parse_mem_seriesx_v4(std::env::var("VICTORY_MEM_SERIESX_V4").ok().as_deref());
    ENABLED.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Current snapshot of `pipeline_binary` V4 reclamation counters.
pub fn seriesx_v4_counts() -> SeriesXV4Counts {
    SeriesXV4Counts {
        blobs_released: BLOBS_RELEASED.load(Relaxed),
        blob_bytes_released: BLOB_BYTES_RELEASED.load(Relaxed),
        blob_advised_bytes: BLOB_ADVISED_BYTES.load(Relaxed),
        blob_madvise_calls: BLOB_MADVISE_CALLS.load(Relaxed),
        blob_madvise_failed: BLOB_MADVISE_FAILED.load(Relaxed),
    }
}

/// Computes the maximal page-aligned range strictly inside `[ptr, ptr + cap)`.
///
/// Guarantees that every byte in the returned `(aligned_start, aligned_len)` belongs exclusively
/// to the allocation `[ptr, ptr + cap)` so `MADV_DONTNEED` can never touch an allocator header or
/// neighbouring allocation sharing a boundary page.
#[inline]
pub fn page_aligned_inner_range(ptr: usize, cap: usize, page_size: usize) -> Option<(usize, usize)> {
    if cap == 0 || page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let end = ptr.checked_add(cap)?;
    let mask = page_size - 1;
    let start = ptr.checked_add(mask)? & !mask;
    let aligned_end = end & !mask;
    if aligned_end <= start {
        return None;
    }
    Some((start, aligned_end - start))
}

#[inline]
fn os_page_size() -> usize {
    #[cfg(unix)]
    {
        static PAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let p = PAGE.load(Relaxed);
        if p != 0 {
            return p;
        }
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page = if n > 0 && (n as usize).is_power_of_two() {
            n as usize
        } else {
            4096
        };
        PAGE.store(page, Relaxed);
        page
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

/// Advises `MADV_DONTNEED` on the strictly interior full OS pages of an owned large `Vec<u8>`,
/// then immediately drops it. Returns the number of bytes advised (0 when small or disabled).
pub fn release_vec_pages(data: Vec<u8>) -> u64 {
    if !mem_seriesx_v4() {
        return 0;
    }
    release_vec_pages_always(data, MIN_ADVISE_BYTES)
}

/// Unconditional helper (used by tests and gated callers) that advises full interior OS pages
/// of `data` when `data.capacity() >= min_bytes`, records counters, and drops `data`.
fn release_vec_pages_always(data: Vec<u8>, min_bytes: usize) -> u64 {
    let cap = data.capacity();
    if cap == 0 {
        return 0;
    }
    let mut advised = 0u64;
    if cap >= min_bytes
        && let Some((start, len)) = page_aligned_inner_range(data.as_ptr() as usize, cap, os_page_size())
    {
        advised = advise_dontneed_inner(start, len);
    }
    BLOBS_RELEASED.fetch_add(1, Relaxed);
    BLOB_BYTES_RELEASED.fetch_add(cap as u64, Relaxed);
    drop(data);
    advised
}

#[cfg(target_os = "linux")]
fn advise_dontneed_inner(start: usize, len: usize) -> u64 {
    BLOB_MADVISE_CALLS.fetch_add(1, Relaxed);
    // SAFETY: Caller owns the exclusive heap buffer covering `[start, start + len)`,
    // `start` and `len` are page-aligned and strictly inside the allocation, and the
    // buffer is dropped immediately afterward without reading its bytes again.
    let rc = unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_DONTNEED) };
    if rc == 0 {
        BLOB_ADVISED_BYTES.fetch_add(len as u64, Relaxed);
        len as u64
    } else {
        BLOB_MADVISE_FAILED.fetch_add(1, Relaxed);
        0
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_dontneed_inner(_start: usize, _len: usize) -> u64 {
    0
}

/// Releases a batch of consumed pipeline binaries, advising interior pages of large blobs when
/// `VICTORY_MEM_SERIESX_V4=1`.
pub(super) fn release_binaries(binaries: Vec<Binary>) {
    if !mem_seriesx_v4() {
        drop(binaries);
        return;
    }
    for binary in binaries {
        let _ = release_vec_pages_always(binary.data, MIN_ADVISE_BYTES);
    }
}

/// Releases a published/discarded [`Entry`], advising interior pages of large blobs when
/// `VICTORY_MEM_SERIESX_V4=1`.
pub(super) fn release_entry(entry: Entry) {
    if !mem_seriesx_v4() {
        drop(entry);
        return;
    }
    release_binaries(entry.binaries);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_defaults_off_and_parses_truthy_values() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("auto")] {
            assert!(!parse_mem_seriesx_v4(off), "{off:?}");
        }
        for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some(" True ")] {
            assert!(parse_mem_seriesx_v4(on), "{on:?}");
        }
    }

    #[test]
    fn page_aligned_inner_range_never_escapes_allocation() {
        const P: usize = 4096;
        // Smaller than one page or spanning boundary with no interior page.
        assert_eq!(page_aligned_inner_range(0x1000, 0, P), None);
        assert_eq!(page_aligned_inner_range(0x1000, 4095, P), None);
        assert_eq!(page_aligned_inner_range(0x1001, 4096, P), None);
        assert_eq!(page_aligned_inner_range(0x1001, 8190, P), None);
        // Exact single page and misaligned buffer holding exactly one full inner page.
        assert_eq!(page_aligned_inner_range(0x1000, 4096, P), Some((0x1000, 4096)));
        assert_eq!(page_aligned_inner_range(0x1001, 8191, P), Some((0x2000, 4096)));
        assert_eq!(page_aligned_inner_range(0x1800, 12288, P), Some((0x2000, 8192)));
        // Overflow & invalid page size rejected cleanly.
        assert_eq!(page_aligned_inner_range(usize::MAX - 16, 64, P), None);
        assert_eq!(page_aligned_inner_range(0x1000, 8192, 0), None);
        assert_eq!(page_aligned_inner_range(0x1000, 8192, 3000), None);
    }

    #[test]
    fn release_vec_pages_always_reclaims_large_buffer_and_updates_counters() {
        let before = seriesx_v4_counts();
        let buf = vec![0xabu8; 128 << 10];
        let cap = buf.capacity() as u64;
        let advised = release_vec_pages_always(buf, MIN_ADVISE_BYTES);
        let after = seriesx_v4_counts();
        assert_eq!(after.blobs_released, before.blobs_released + 1);
        assert_eq!(after.blob_bytes_released, before.blob_bytes_released + cap);
        #[cfg(target_os = "linux")]
        {
            assert!(advised >= (120 << 10), "expected >=120 KiB advised, got {advised}");
            assert!(after.blob_advised_bytes >= before.blob_advised_bytes + advised);
            assert!(after.blob_madvise_calls > before.blob_madvise_calls);
        }
        #[cfg(not(target_os = "linux"))]
        assert_eq!(advised, 0);

        // Below threshold: still dropped and counted, zero madvise calls.
        let calls_before = after.blob_madvise_calls;
        let small = vec![1u8; 4096];
        let advised_small = release_vec_pages_always(small, MIN_ADVISE_BYTES);
        assert_eq!(advised_small, 0);
        assert_eq!(seriesx_v4_counts().blob_madvise_calls, calls_before);
    }
}
