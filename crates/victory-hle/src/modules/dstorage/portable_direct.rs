//! `VICTORY_DSTORAGE_DIRECT=1`: `O_DIRECT` reads for the portable pipe (off by default, runtime, no warm).
//!
//! Pack files are tens of GiB, read once, and 99.8 % uncompressed on this machine's btrfs (`compress=zstd:1`
//! on dm-crypt). Reading them through the page cache and dropping them again costs CPU (page-cache inserts,
//! copies, `fadvise` drains) and memory pressure. When `O_DIRECT` is enabled:
//!
//! * buffers are 4096-aligned ([`AlignedBuf`]), and unaligned `(offset, len)` windows are rounded outward
//!   to 4096-byte boundaries (`head` points at the caller's first byte, avoiding extra copies for spans);
//! * unaligned file tails (`aend > file_len`), refused opens/reads (`EINVAL`), or files that repeatedly
//!   show silent buffered fallback (`cachestat` reports new cached pages after an `O_DIRECT` read on an
//!   uncached prefix) fall back to buffered `pread` + `drop_range_pressed` per file;
//! * bytes served from `O_DIRECT` and bytes served from fallback are counted separately and logged on the
//!   `reads so far` line (`direct_mib`, `direct_fallback_mib`, `direct_reads`, `direct_fallback_reads`).
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use super::queue::DStorageFile;

pub(super) const ALIGN: usize = 4096;

#[cfg(target_os = "linux")]
const UNPROBED: u8 = 0;
#[cfg(target_os = "linux")]
const DIRECT: u8 = 1;
const FALLBACK: u8 = 2;

#[repr(align(64))]
struct AlignedU64(AtomicU64);

impl AlignedU64 {
    const fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

static DIRECT_READS: AlignedU64 = AlignedU64::new(0);
static DIRECT_BYTES: AlignedU64 = AlignedU64::new(0);
static FALLBACK_READS: AlignedU64 = AlignedU64::new(0);
static FALLBACK_BYTES: AlignedU64 = AlignedU64::new(0);

/// Whether `VICTORY_DSTORAGE_DIRECT=1` is set (off by default, read once).
#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(state: &AtomicU8) -> bool {
    let on = std::env::var("VICTORY_DSTORAGE_DIRECT").is_ok_and(|v| v.trim() == "1");
    state.store(if on { 1 } else { 2 }, Ordering::Relaxed);
    if on {
        tracing::info!("dstorage(portable): VICTORY_DSTORAGE_DIRECT=1, using O_DIRECT with per-file fallback");
    }
    on
}

/// Counts bytes served via the buffered fallback path while direct reads are requested.
#[inline]
pub(super) fn note_fallback(bytes: usize) {
    FALLBACK_READS.0.fetch_add(1, Ordering::Relaxed);
    FALLBACK_BYTES.0.fetch_add(bytes as u64, Ordering::Relaxed);
}

/// `(direct_reads, direct_bytes, fallback_reads, fallback_bytes)`.
pub(super) fn totals() -> (u64, u64, u64, u64) {
    (
        DIRECT_READS.0.load(Ordering::Relaxed),
        DIRECT_BYTES.0.load(Ordering::Relaxed),
        FALLBACK_READS.0.load(Ordering::Relaxed),
        FALLBACK_BYTES.0.load(Ordering::Relaxed),
    )
}

/// Rounds `[offset, offset + len)` outward to 4096-byte boundaries.
/// Returns `(aligned_offset, head_skip, aligned_len)`.
#[inline]
pub(super) fn align_window(offset: u64, len: usize) -> Option<(u64, usize, usize)> {
    let mask = (ALIGN as u64) - 1;
    let aoff = offset & !mask;
    let head = (offset - aoff) as usize;
    let end = offset.checked_add(len as u64)?;
    let aend = end.checked_add(mask)? & !mask;
    let alen = usize::try_from(aend - aoff).ok()?;
    Some((aoff, head, alen))
}

/// A heap buffer aligned to [`ALIGN`] (4096 bytes) without zero-filling on growth.
pub(super) struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
    len: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its allocation, like `Vec<u8>`.
unsafe impl Send for AlignedBuf {}
// SAFETY: sharing `&AlignedBuf` only allows shared reads of initialized bytes.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub(super) const fn new() -> Self {
        Self { ptr: std::ptr::null_mut(), cap: 0, len: 0 }
    }

    /// Ensures capacity >= `len` (rounded up to [`ALIGN`]) and sets `self.len = len`.
    /// Contents after growth are uninitialized until overwritten by `pread`.
    pub(super) fn prepare(&mut self, len: usize) {
        let need = len.checked_add(ALIGN - 1).expect("aligned len overflow") & !(ALIGN - 1);
        if need > self.cap {
            self.realloc_to(need);
        }
        self.len = len;
    }

    pub(super) fn shrink_if_large(&mut self) {
        const MAX_CAP: usize = 1 << 20;
        const KEEP_CAP: usize = 256 << 10;
        if self.cap > MAX_CAP {
            self.realloc_to(KEEP_CAP);
            self.len = self.len.min(KEEP_CAP);
        }
    }

    fn realloc_to(&mut self, new_cap: usize) {
        self.dealloc();
        if new_cap == 0 {
            return;
        }
        let layout = std::alloc::Layout::from_size_align(new_cap, ALIGN).expect("aligned layout");
        // SAFETY: `new_cap > 0` and `ALIGN` is a power of two.
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        self.ptr = ptr;
        self.cap = new_cap;
    }

    fn dealloc(&mut self) {
        if self.cap > 0 && !self.ptr.is_null() {
            let layout = std::alloc::Layout::from_size_align(self.cap, ALIGN).expect("aligned layout");
            // SAFETY: allocated with the exact same `layout`.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
            self.len = 0;
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: callers only read slices written by `pread`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub(super) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[cfg(test)]
    pub(super) fn ptr_addr(&self) -> usize {
        self.ptr as usize
    }

    #[inline]
    pub(super) fn cap(&self) -> usize {
        self.cap
    }

    /// Shrinks capacity back to `keep_cap` only if it exceeds `max_cap`.
    pub(super) fn shrink_if_over(&mut self, max_cap: usize, keep_cap: usize) {
        if self.cap > max_cap {
            self.realloc_to(keep_cap);
            self.len = self.len.min(keep_cap);
        }
    }

    /// Clears the logical length without releasing the aligned allocation.
    #[inline]
    pub(super) fn clear(&mut self) {
        self.len = 0;
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        self.dealloc();
    }
}

/// Per-file `O_DIRECT` handle and probe state.
pub struct DirectFile {
    #[cfg(target_os = "linux")]
    file: std::fs::File,
    #[cfg(target_os = "linux")]
    file_len: u64,
    state: AtomicU8,
    #[cfg(target_os = "linux")]
    silent_fallbacks: AtomicU8,
}

impl DirectFile {
    /// Opens `host_path` with `O_DIRECT` when supported by the filesystem.
    pub(super) fn open(host_path: &Path, buffered: &std::fs::File) -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let file_len = buffered.metadata().ok()?.len();
            match std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(host_path)
            {
                Ok(file) => Some(Self {
                    file,
                    file_len,
                    state: AtomicU8::new(UNPROBED),
                    silent_fallbacks: AtomicU8::new(0),
                }),
                Err(error) => {
                    tracing::info!(
                        host = %host_path.display(),
                        %error,
                        "dstorage(portable): O_DIRECT refused on open; using buffered reads for this file"
                    );
                    None
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (host_path, buffered);
            None
        }
    }

    /// Disables `O_DIRECT` for this file (subsequent reads go buffered).
    #[cfg(test)]
    pub(super) fn force_fallback(&self) {
        self.state.store(FALLBACK, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn state(&self) -> u8 {
        self.state.load(Ordering::Acquire)
    }
}

/// Opens a `DirectFile` when `VICTORY_DSTORAGE_DIRECT=1`, else returns `None`.
pub(super) fn open_if_enabled(host_path: &Path, buffered: &std::fs::File) -> Option<DirectFile> {
    if !enabled() {
        return None;
    }
    DirectFile::open(host_path, buffered)
}

/// Reads `[offset, offset + len)` from `dfile` into `buf` using `O_DIRECT`.
///
/// On `Ok(Some(head))`, `buf.as_slice()[head..head + len]` holds the exact requested bytes and
/// direct counters are incremented. On `Ok(None)`, the caller should fall back to buffered I/O
/// (and call [`note_fallback`] if counting fallback bytes).
pub(super) fn read_direct(
    dfile: &DStorageFile,
    offset: u64,
    len: usize,
    buf: &mut AlignedBuf,
) -> Option<usize> {
    if len == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let direct = dfile.direct.as_ref()?;
        let state = direct.state.load(Ordering::Acquire);
        if state == FALLBACK {
            return None;
        }
        let (aoff, head, alen) = align_window(offset, len)?;
        if alen == 0 || aoff.checked_add(alen as u64)? > direct.file_len {
            // Unaligned file tail (or past EOF): buffered path handles exact bytes and EOF.
            return None;
        }

        let probe_len = alen.min(64 << 10) as u64;
        let pre_cached = if state == UNPROBED {
            cachestat_cached(dfile.file.as_raw_fd(), aoff, probe_len)
        } else {
            None
        };

        buf.prepare(alen);
        let fd = direct.file.as_raw_fd();
        let mut done = 0usize;
        while done < alen {
            // SAFETY: `buf` holds `alen` writable bytes starting at `buf.as_mut_ptr()`.
            let n = unsafe {
                libc::pread(
                    fd,
                    buf.as_mut_ptr().add(done).cast(),
                    alen - done,
                    (aoff + done as u64) as libc::off_t,
                )
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                if err.raw_os_error() == Some(libc::EINVAL) {
                    direct.state.store(FALLBACK, Ordering::Release);
                    tracing::info!(
                        path = %dfile.path,
                        offset = aoff,
                        len = alen,
                        "dstorage(portable): O_DIRECT read refused (EINVAL); falling back to buffered for this file"
                    );
                }
                return None;
            }
            if n == 0 {
                return None;
            }
            done += n as usize;
        }

        if state == UNPROBED {
            match pre_cached {
                Some(0) => {
                    if let Some(post) = cachestat_cached(dfile.file.as_raw_fd(), aoff, probe_len) {
                        if post == 0 {
                            direct.state.store(DIRECT, Ordering::Release);
                        } else {
                            let hits = direct.silent_fallbacks.fetch_add(1, Ordering::Relaxed) + 1;
                            if hits >= 3 {
                                direct.state.store(FALLBACK, Ordering::Release);
                                tracing::info!(
                                    path = %dfile.path,
                                    hits,
                                    post_pages = post,
                                    "dstorage(portable): O_DIRECT silently fell back to buffered; disabling for this file"
                                );
                            }
                            note_fallback(len);
                            return Some(head);
                        }
                    } else {
                        direct.state.store(DIRECT, Ordering::Release);
                    }
                }
                Some(_) => {
                    // Range was already cached before the read; stay UNPROBED until an uncached read.
                }
                None => {
                    // `cachestat` unavailable: trust `O_DIRECT` until refused.
                    direct.state.store(DIRECT, Ordering::Release);
                }
            }
        }

        DIRECT_READS.0.fetch_add(1, Ordering::Relaxed);
        DIRECT_BYTES.0.fetch_add(len as u64, Ordering::Relaxed);
        Some(head)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (dfile, offset, len, buf);
        None
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn cachestat_cached(fd: i32, off: u64, len: u64) -> Option<u64> {
    #[repr(C)]
    struct Range {
        off: u64,
        len: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Stat {
        nr_cache: u64,
        nr_dirty: u64,
        nr_writeback: u64,
        nr_evicted: u64,
        nr_recently_evicted: u64,
    }
    const SYS_CACHESTAT: libc::c_long = 451;
    let range = Range { off, len };
    let mut out = Stat::default();
    // SAFETY: Linux `cachestat(fd, &range, &out, 0)` only reads page-cache residency metadata.
    let rc = unsafe { libc::syscall(SYS_CACHESTAT, fd, &range, &mut out, 0i32) };
    (rc == 0).then_some(out.nr_cache)
}

#[cfg(all(target_os = "linux", not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
fn cachestat_cached(_fd: i32, _off: u64, _len: u64) -> Option<u64> {
    None
}

#[cfg(test)]
#[path = "portable_direct_tests.rs"]
mod tests;
