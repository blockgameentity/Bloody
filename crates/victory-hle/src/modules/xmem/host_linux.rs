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
    /// `(st_dev major, minor)` and `st_ino` of the memfd: what a VMA of it reports
    /// (`vma_probe::shows_file`).
    dev: (u32, u32),
    ino: u64,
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
        // SAFETY: `fd` is an open descriptor, `st` a zeroed out-parameter.
        let (dev, ino) = unsafe {
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(fd, &mut st) == 0 {
                ((libc::major(st.st_dev), libc::minor(st.st_dev)), st.st_ino as u64)
            } else {
                ((u32::MAX, u32::MAX), 0)
            }
        };
        Some(Arc::new(Backing {
            fd,
            size,
            dev,
            ino,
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
        // The 32-bit arena (descriptor heap, root tables, constants) is shown in pieces; a piece without the advice
        // splits the block it shares with its neighbour.
        let low = addr + len <= 1 << 32 && victory_core::huge::enabled();
        if (len >= 2 * 1024 * 1024 && !victory_core::thp::refused() || low) && hugepages_enabled() {
            libc::madvise(addr as *mut c_void, len, libc::MADV_HUGEPAGE);
        }
        if low && hugepages_enabled() {
            collapse_low(addr, len, offset);
        }
    }
    true
}

/// `VICTORY_HUGE_TABLES=1`: the 2 MiB blocks that `[addr, addr + len)` completes, on huge pages before anything reads
/// or pins them (a GPU import pins the arena within half a second, and pinned pages cannot be collapsed). Nothing for a
/// view whose address and file offset differ modulo 2 MiB: no 2 MiB entry can show it.
fn collapse_low(addr: usize, len: usize, offset: usize) {
    use victory_core::huge::{BLOCK, collapse};
    if let Some(blocks) = low_blocks(addr, len, offset) {
        let began = std::time::Instant::now();
        let asked = blocks.len() / BLOCK;
        // SAFETY: `madvise` of title address space; where a block runs into a neighbour that is not mapped or shows
        // something else, the kernel refuses it.
        let made = asked - unsafe { collapse(blocks) }.len();
        tracing::info!(at = format_args!("{addr:#x}"), asked, made, ms = began.elapsed().as_millis() as u64, "huge tables: the title's low arena");
    }
}

fn low_blocks(addr: usize, len: usize, offset: usize) -> Option<std::ops::Range<usize>> {
    use victory_core::huge::BLOCK;
    let blocks = addr / BLOCK * BLOCK..(addr + len) / BLOCK * BLOCK;
    (addr % BLOCK == offset % BLOCK && !blocks.is_empty()).then_some(blocks)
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

/// Whether the kernel already shows `len` bytes of `backing` from `offset` at `addr`, read-write
/// and shared: a map of it would replace the VMA by an identical one. `None` = cannot tell.
pub(super) fn kernel_shows(addr: usize, len: usize, backing: &Backing, offset: usize) -> Option<bool> {
    if backing.ino == 0 {
        return None;
    }
    let walk = super::host_stats::timed(super::host_stats::Kind::Probe, len / PAGE, || {
        super::vma_probe::shows_file(addr, len, backing.dev, backing.ino, offset)
    });
    match walk {
        super::vma_probe::Walk::Yes => Some(true),
        super::vma_probe::Walk::No => Some(false),
        super::vma_probe::Walk::Unsupported => None,
    }
}

/// Fresh zero pages at `[addr, addr + len)` without replacing the VMA: when the range is private
/// anonymous read-write memory already, `MADV_DONTNEED` drops its pages (they read zero again, a
/// pinned import keeps its old ones exactly as with a new mapping) under the read side of the
/// address-space lock. False = not done (not that kind of memory, the kernel refused, no probe):
/// the caller maps as before.
pub(super) fn zero_in_place(addr: usize, len: usize) -> bool {
    let anon = super::host_stats::timed(super::host_stats::Kind::Probe, len / PAGE, || super::vma_probe::private_anon_rw(addr, len));
    if anon != super::vma_probe::Walk::Yes {
        return false;
    }
    super::host_stats::timed(super::host_stats::Kind::ZeroInPlace, len / PAGE, || {
        // SAFETY: title address space the caller names as the destination, private anonymous
        // memory as just seen.
        unsafe { libc::madvise(addr as *mut c_void, len, libc::MADV_DONTNEED) == 0 }
    })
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
#[allow(dead_code)]
pub(super) struct Window {
    base: *mut u8,
    mapped: usize,
}

#[allow(dead_code)]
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

#[cfg(test)]
mod huge_tests {
    use super::low_blocks;

    /// The five views of w360, in the order the title maps them.
    #[test]
    fn the_descriptor_heap_pieces_complete_each_block_once() {
        assert_eq!(low_blocks(0xf6d0_0000, 0x2f0_0000, 0), None, "1 MiB off its file offset");
        assert_eq!(low_blocks(0xf9c0_0000, 0x640_0000, 0x2f0_0000), None);
        assert_eq!(low_blocks(0xf470_0000, 0xa0_0000, 0x930_0000), Some(0xf460_0000..0xf500_0000));
        assert_eq!(low_blocks(0xf510_0000, 0x10_0000, 0x9d0_0000), Some(0xf500_0000..0xf520_0000));
        assert_eq!(low_blocks(0xf520_0000, 0x1b0_0000, 0x9e0_0000), Some(0xf520_0000..0xf6c0_0000));
        assert_eq!(low_blocks(0xf510_0000, 0x1_0000, 0x9d0_0000), None, "completes nothing");
    }
}
