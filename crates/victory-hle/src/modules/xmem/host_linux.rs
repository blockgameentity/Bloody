//! The Linux half of the page backing: a sparse `memfd` per allocation, mapped
//! `MAP_SHARED | MAP_FIXED` wherever the title shows its pages. `host_windows.rs`
//! is the same set of calls over pagefile-backed sections and placeholders.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use super::pages::{PAGE, PageSlice};

/// The physical pages of one `XMemAllocatePhysicalPages` call.
pub(super) struct Backing {
    pub(super) fd: i32,
    /// The file's length in bytes (it never changes after creation).
    pub(super) size: usize,
    /// Lazy persistent `MAP_SHARED` mapping of this memfd so `dstorage`
    /// workers copy directly without contending on the kernel `tmpfs` inode
    /// `i_rwsem` lock in `pwrite` (which cost 74.8 s of `write_ms`).
    mapped: OnceLock<Option<usize>>,
}

impl Backing {
    /// A sparse backing of `size` bytes.
    pub(super) fn create(size: usize) -> Option<Arc<Backing>> {
        let name = c"victory-xmem";
        // SAFETY: valid NUL-terminated name and flags.
        let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        // SAFETY: newly created memfd sized to `size` bytes (sparse until touched).
        if unsafe { libc::ftruncate(fd, size as libc::off_t) } != 0 {
            unsafe { libc::close(fd) };
            return None;
        }
        Some(Arc::new(Backing {
            fd,
            size,
            mapped: OnceLock::new(),
        }))
    }

    /// What the GPU side is told the backing is (`PhysRun::fd`): the memfd.
    pub(super) fn id(&self) -> i32 {
        self.fd
    }

    fn mapped_base(&self) -> Option<*mut u8> {
        let ptr = *self.mapped.get_or_init(|| {
            if self.fd < 0 || self.size == 0 {
                return None;
            }
            // SAFETY: `self.fd` is a valid memfd of length `self.size`.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    self.size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    self.fd,
                    0,
                )
            };
            (p != libc::MAP_FAILED).then_some(p as usize)
        });
        ptr.map(|a| a as *mut u8)
    }

    /// Writes `bytes` at byte `start` of the backing, whether or not it is
    /// shown anywhere.
    pub(super) fn write_at(&self, start: usize, bytes: &[u8]) -> bool {
        if let Some(end) = start.checked_add(bytes.len())
            && end <= self.size
            && let Some(base) = self.mapped_base()
        {
            // SAFETY: `start..end` lies inside the persistent `MAP_SHARED`
            // mapping, pinned by `&self`.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(start), bytes.len()) };
            return true;
        }
        let mut at = 0usize;
        while at < bytes.len() {
            // SAFETY: an owned memfd, and a buffer that lives across the call.
            let n = unsafe {
                libc::pwrite(
                    self.fd,
                    bytes[at..].as_ptr().cast(),
                    bytes.len() - at,
                    (start + at) as libc::off_t,
                )
            };
            if n <= 0 {
                return false;
            }
            at += n as usize;
        }
        true
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Some(Some(base)) = self.mapped.get() {
            // SAFETY: mapped by `mapped_base` with length `self.size`.
            unsafe { libc::munmap(*base as *mut c_void, self.size) };
        }
        if self.fd >= 0 {
            // SAFETY: owned memfd descriptor.
            unsafe { libc::close(self.fd) };
        }
    }
}

fn hugepages_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HUGEPAGES").is_some_and(|v| v == "0"))
}

/// Shows `len` bytes of `backing` from `offset` at `addr`, in place of
/// whatever is there.
pub(super) fn map_shared(addr: usize, len: usize, backing: &Arc<Backing>, offset: usize) -> bool {
    super::host_stats::timed(super::host_stats::Kind::Shared, len / PAGE, || map_shared_call(addr, len, backing, offset))
}

fn map_shared_call(addr: usize, len: usize, backing: &Arc<Backing>, offset: usize) -> bool {
    // SAFETY: a fixed shared mapping of an owned memfd over title address
    // space the caller names as the destination.
    unsafe {
        let p = libc::mmap(
            addr as *mut c_void,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            backing.fd,
            offset as libc::off_t,
        );
        if p == libc::MAP_FAILED {
            return false;
        }
        if len >= 2 * 1024 * 1024 && hugepages_enabled() {
            libc::madvise(addr as *mut c_void, len, libc::MADV_HUGEPAGE);
        }
    }
    true
}

/// Fresh zero pages (read-write, no commit charge) at `[addr, addr + len)`.
pub(super) fn map_zero(addr: usize, len: usize) -> bool {
    super::host_stats::timed(super::host_stats::Kind::Zero, len / PAGE, || map_zero_call(addr, len))
}

fn map_zero_call(addr: usize, len: usize) -> bool {
    // SAFETY: a fixed anonymous mapping over title address space.
    let p = unsafe {
        libc::mmap(
            addr as *mut c_void,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    p != libc::MAP_FAILED
}

/// `[addr, addr + len)` shows nothing and is not accessible, but stays
/// reserved.
pub(super) fn map_none(addr: usize, len: usize) {
    super::host_stats::timed(super::host_stats::Kind::None, len / PAGE, || map_none_call(addr, len));
}

fn map_none_call(addr: usize, len: usize) {
    // SAFETY: a fixed anonymous mapping over title address space.
    unsafe {
        libc::mmap(
            addr as *mut c_void,
            len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
            -1,
            0,
        );
    }
}

/// A contiguous writable window onto pages, scatter included.
pub(super) struct Window {
    base: *mut u8,
    mapped: usize,
}

impl Window {
    /// Maps `slices` one after another; `None` if the host refuses.
    pub(super) fn new(slices: &[PageSlice]) -> Option<Window> {
        super::host_stats::timed(super::host_stats::Kind::Window, slices.len(), || Self::make(slices))
    }

    fn make(slices: &[PageSlice]) -> Option<Window> {
        let mapped = slices.len().checked_mul(PAGE)?;
        // Reserve every virtual page first. MAP_FIXED below can therefore only
        // replace this window's own reservation, never an unrelated mapping.
        // SAFETY: an anonymous reservation.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return None;
        }
        // Dropping the window unmaps the reservation and earlier runs.
        let window = Window {
            base: base.cast(),
            mapped,
        };
        let mut i = 0usize;
        while i < slices.len() {
            let first = &slices[i];
            let run = super::pages::run_len(&slices[i..]);
            let at = window.base as usize + i * PAGE;
            if !map_shared(at, run * PAGE, &first.backing, first.index * PAGE) {
                return None;
            }
            i += run;
        }
        Some(window)
    }

    pub(super) fn ptr(&self) -> *mut u8 {
        self.base
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: this window's own reservation, still wholly mapped.
        unsafe { libc::munmap(self.base.cast(), self.mapped) };
    }
}

/// Gives freed pages inside a still-live backing back to the kernel (opt-in,
/// `VICTORY_MEMFD_PUNCH=1`: the title frees pages that aliases still show).
pub(super) fn punch(backing: &Backing, index: usize, run: usize) {
    // SAFETY: a hole in an owned memfd.
    unsafe {
        libc::fallocate(
            backing.fd,
            libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
            (index * PAGE) as libc::off_t,
            (run * PAGE) as libc::off_t,
        );
    }
}
