//! The host half of a chunk: a private view of a backing's bytes, the page
//! residency of a view, and the backing handle's own operations.
//!
//! A *backing* is named by an `i32` in [`crate::PhysRun::fd`]: a memfd on
//! Linux; on Windows the pagefile-backed **section HANDLE** (`CreateFileMappingW`
//! with `SEC_COMMIT`, created so `FILE_MAP_READ | FILE_MAP_WRITE` can be asked;
//! the handle value is 32-bit significant and sign-extended back by `handle`).
//! `-1` = none. Either way the backing is mapped once more, privately, and that
//! view is what `VK_EXT_external_memory_host` imports. On NVIDIA Windows the
//! import pins the view's pages as it does on Linux (`vkAllocateMemory` faults
//! the whole range in and holds it), so a chunk's pinned bytes count against
//! the same cap.

pub(crate) use imp::*;

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) static MAP_CALLS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MAP_US: AtomicU64 = AtomicU64::new(0);
static UNMAP_CALLS: AtomicU64 = AtomicU64::new(0);

/// `(name, value)` for the counters dump (`phys.map_view.*`): every call is an acquisition of the address-space lock
/// for writing, `us` the wall time of the mapping calls (the wait for the lock included).
pub(crate) fn fields() -> [(&'static str, u64); 3] {
    [("map_view.calls", MAP_CALLS.load(Relaxed)), ("map_view.us", MAP_US.load(Relaxed)), ("map_view.unmaps", UNMAP_CALLS.load(Relaxed))]
}

/// A private view of a backing's chunk.
pub(crate) struct View {
    /// First byte the caller asked for (a multiple of the alignment).
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
    /// What the unmap takes (Windows: the 64 KiB-aligned base the section was mapped at).
    base: *mut u8,
    /// Linux: the reservation's length.
    span: usize,
}

// SAFETY: a plain mapping owned by the chunk; nothing in it is aliased by Rust.
unsafe impl Send for View {}
// SAFETY: as above; the view is only read through its imported buffer.
unsafe impl Sync for View {}

impl Drop for View {
    fn drop(&mut self) {
        let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileMap);
        UNMAP_CALLS.fetch_add(1, Relaxed);
        imp::unmap(self);
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::View;

    /// Maps `len` bytes of `fd` from `offset`, shared, with the address a multiple of `align`.
    pub(crate) fn map_view(fd: i32, offset: u64, len: u64, align: u64) -> Option<View> {
        let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileMap);
        let began = std::time::Instant::now();
        let view = map_view_inner(fd, offset, len, align, direct());
        super::MAP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        super::MAP_US.fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        view
    }

    /// `VICTORY_MAP_VIEW_DIRECT` (default on, `=0` = reserve first, as before).
    fn direct() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !matches!(std::env::var("VICTORY_MAP_VIEW_DIRECT").ok().as_deref(), Some("0" | "off")))
    }

    /// The view of a page-aligned request: one `mmap` of the file, the kernel picks the address. The reservation
    /// below exists so a *more* aligned address can be cut out of it; a page-aligned one needs none, and each
    /// `mmap` is an acquisition of the address-space lock for writing (a queue every page fault waits behind).
    fn map_view_direct(fd: i32, offset: u64, len: u64) -> Option<View> {
        // SAFETY: a fresh shared mapping of the caller's fd; the kernel chooses the address.
        let got = unsafe {
            libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, offset as libc::off_t)
        };
        if got == libc::MAP_FAILED {
            return None;
        }
        Some(View { ptr: got.cast(), len: len as usize, base: got.cast(), span: len as usize })
    }

    /// `map_view` with the reservation switch chosen by the caller (tests compare the two).
    pub(crate) fn map_view_inner(fd: i32, offset: u64, len: u64, align: u64, direct: bool) -> Option<View> {
        let slack = if align > 4096 { align } else { 0 };
        if slack == 0 && len > 0 && direct {
            return map_view_direct(fd, offset, len);
        }
        // SAFETY: an anonymous reservation first, so the aligned part can be
        // replaced by the file mapping without racing another mmap.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                (len + slack) as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return None;
        }
        let at = (raw as u64).next_multiple_of(align.max(4096));
        // SAFETY: inside the reservation above.
        let got = unsafe {
            libc::mmap(
                at as *mut _,
                len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                offset as libc::off_t,
            )
        };
        if got == libc::MAP_FAILED {
            // SAFETY: the reservation made above.
            unsafe { libc::munmap(raw, (len + slack) as usize) };
            return None;
        }
        // Give back the head and tail the alignment left.
        // SAFETY: pieces of the reservation, outside the file mapping.
        unsafe {
            if at > raw as u64 {
                libc::munmap(raw, (at - raw as u64) as usize);
            }
            let tail = raw as u64 + len + slack - (at + len);
            if tail > 0 {
                libc::munmap((at + len) as *mut _, tail as usize);
            }
        }
        Some(View { ptr: at as *mut u8, len: len as usize, base: at as *mut u8, span: len as usize })
    }

    pub(super) fn unmap(v: &mut View) {
        // SAFETY: mapped by `map_view`, unmapped once.
        unsafe { libc::munmap(v.base.cast(), v.span) };
    }

    /// Bytes of `[ptr, ptr+len)` already in the page cache (a mapping nobody touched yet).
    pub(crate) fn resident_bytes(ptr: *const u8, len: usize) -> u64 {
        let mut v = vec![0u8; len.div_ceil(4096)];
        // SAFETY: `ptr..ptr+len` is a mapping of ours; `v` has one byte per page.
        if unsafe { libc::mincore(ptr as *mut _, len, v.as_mut_ptr()) } != 0 {
            return 0;
        }
        v.iter().filter(|b| **b & 1 != 0).count() as u64 * 4096
    }

    /// A second handle on the backing that outlives the books' (`-1`: none).
    pub(crate) fn dup_backing(fd: i32) -> i32 {
        // SAFETY: a dup of the books' fd, closed by `close_backing`.
        unsafe { libc::dup(fd) }
    }

    pub(crate) fn close_backing(fd: i32) {
        // SAFETY: our dup.
        unsafe { libc::close(fd) };
    }

    /// Frees `[at, at+len)` of the backing (keeps its size).
    pub(crate) fn punch(fd: i32, at: u64, len: u64) -> bool {
        // SAFETY: a hole in the title's own backing memfd; the pages were never CPU-meaningful.
        unsafe { libc::fallocate(fd, libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, at as i64, len as i64) == 0 }
    }
}

#[cfg(windows)]
mod imp {
    use super::View;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Memory::{
        FILE_MAP_READ, FILE_MAP_WRITE, MEM_RELEASE, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, MapViewOfFileEx,
        PAGE_NOACCESS, UnmapViewOfFile, VirtualAlloc, VirtualFree,
    };
    use windows_sys::Win32::System::ProcessStatus::{PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// Section views start on the allocation granularity.
    const GRANULE: u64 = 64 << 10;

    /// The section HANDLE a backing id names (handle values are 32-bit significant).
    pub(crate) fn handle(fd: i32) -> HANDLE {
        fd as isize as HANDLE
    }

    /// Maps `len` bytes of the section `fd` from `offset`, shared, with the address a multiple of `align`.
    /// The view is made from the 64 KiB-aligned offset below `offset` and `ptr` points `offset % 64 KiB`
    /// into it (so `ptr` is aligned whenever `offset` is).
    pub(crate) fn map_view(fd: i32, offset: u64, len: u64, align: u64) -> Option<View> {
        if fd < 0 || len == 0 {
            return None;
        }
        let align = align.max(1);
        let head = offset & (GRANULE - 1);
        let file_off = offset - head;
        let total = (len + head) as usize;
        let access = FILE_MAP_READ | FILE_MAP_WRITE;
        let (hi, lo) = ((file_off >> 32) as u32, file_off as u32);
        // SAFETY: a view of the caller's section; null = any address.
        let mut base = unsafe { MapViewOfFile(handle(fd), access, hi, lo, total) }.Value as u64;
        // The address must keep the import alignment; 64 KiB covers every adapter
        // seen. Above that, find a hole of the right alignment and map there (a
        // lost race retries).
        if base != 0 && !(base + head).is_multiple_of(align) {
            // SAFETY: the view just made.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut _ }) };
            base = 0;
            for _ in 0..8 {
                // SAFETY: a throwaway reservation to learn a free address, released at once.
                let probe = unsafe { VirtualAlloc(std::ptr::null(), total + align as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64;
                if probe == 0 {
                    return None;
                }
                let want = (probe + head).next_multiple_of(align) - head;
                // SAFETY: freeing what was just reserved, then mapping at an address inside it.
                let got = unsafe {
                    VirtualFree(probe as *mut _, 0, MEM_RELEASE);
                    MapViewOfFileEx(handle(fd), access, hi, lo, total, want as *const _)
                }
                .Value as u64;
                if got != 0 {
                    base = got;
                    break;
                }
            }
        }
        if base == 0 {
            return None;
        }
        Some(View { ptr: (base + head) as *mut u8, len: len as usize, base: base as *mut u8, span: 0 })
    }

    pub(super) fn unmap(v: &mut View) {
        // SAFETY: mapped by `map_view`, unmapped once.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v.base.cast() }) };
    }

    /// Bytes of `[ptr, ptr+len)` in our working set (a section view nobody touched is not).
    pub(crate) fn resident_bytes(ptr: *const u8, len: usize) -> u64 {
        const BATCH: usize = 16384;
        let mut total = 0u64;
        let mut done = 0usize;
        let mut info = Vec::<PSAPI_WORKING_SET_EX_INFORMATION>::new();
        while done < len {
            let n = (len - done).div_ceil(4096).min(BATCH);
            info.clear();
            info.extend((0..n).map(|i| PSAPI_WORKING_SET_EX_INFORMATION {
                VirtualAddress: (ptr as usize + done + i * 4096) as *mut _,
                // SAFETY: a plain-integer union, zero is a valid value.
                VirtualAttributes: unsafe { std::mem::zeroed() },
            }));
            // SAFETY: `info` holds `n` entries, as many as the byte size says.
            let ok = unsafe {
                QueryWorkingSetEx(
                    GetCurrentProcess(),
                    info.as_mut_ptr().cast(),
                    (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
                )
            };
            if ok == 0 {
                return total;
            }
            // Bit 0 of the attributes is `Valid`: the page is in the working set.
            // SAFETY: reading the union's integer view.
            total += info.iter().filter(|e| unsafe { e.VirtualAttributes.Flags } & 1 != 0).count() as u64 * 4096;
            done += n * 4096;
        }
        total
    }

    /// No second handle is kept: a section has no hole punching.
    pub(crate) fn dup_backing(_fd: i32) -> i32 {
        -1
    }

    pub(crate) fn close_backing(_fd: i32) {}

    pub(crate) fn punch(_fd: i32, _at: u64, _len: u64) -> bool {
        false
    }
}
