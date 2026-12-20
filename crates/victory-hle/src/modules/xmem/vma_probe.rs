//! What the kernel says a range of title memory is right now (`PROCMAP_QUERY`, Linux 6.11+).
//!
//! Two calls of the title's physical-page API can be answered without a write of the address-space
//! lock (`docs/status/xmem-map-calls-2026-12-20.md`):
//!
//! * a map of pages the range already shows (same memfd, same offset, read-write, shared): an
//!   `mmap(MAP_FIXED)` would replace the VMA by an identical one;
//! * a map of "nothing" (fresh zero pages) over a range that is already private anonymous
//!   read-write memory: `madvise(MADV_DONTNEED)` gives the same fresh zero pages, takes the lock
//!   for reading only (the per-VMA lock on current kernels) and leaves the VMA alone.
//!
//! The *kernel's* answer is used, not our books: the books know which pages the title mapped,
//! not what a `VirtualProtect`, a VRAM tile (`PROT_NONE`) or the device-memory trap did to the
//! protection since. A VMA that is not exactly what the skip needs makes the caller map as before.
//! No `PROCMAP_QUERY` (old kernel, `/proc` closed): [`Walk::Unsupported`], the caller maps as before.

use std::os::fd::AsRawFd;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// `PROCMAP_QUERY_VMA_*` bits of `vma_flags`.
const READABLE: u64 = 0x01;
const WRITABLE: u64 = 0x02;
const SHARED: u64 = 0x08;

/// What one VMA is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Vma {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) flags: u64,
    /// File offset of `start`.
    pub(super) offset: u64,
    pub(super) inode: u64,
    pub(super) dev: (u32, u32),
}

impl Vma {
    pub(super) fn read_write(&self) -> bool {
        self.flags & (READABLE | WRITABLE) == READABLE | WRITABLE
    }
    pub(super) fn shared(&self) -> bool {
        self.flags & SHARED != 0
    }
}

/// `struct procmap_query` (104 bytes).
#[repr(C)]
struct Query {
    size: u64,
    query_flags: u64,
    query_addr: u64,
    vma_start: u64,
    vma_end: u64,
    vma_flags: u64,
    vma_page_size: u64,
    vma_offset: u64,
    inode: u64,
    dev_major: u32,
    dev_minor: u32,
    vma_name_size: u32,
    build_id_size: u32,
    vma_name_addr: u64,
    build_id_addr: u64,
}

/// The answer for one address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Answer {
    Found(Vma),
    Absent,
    Unsupported,
}

/// The VMA covering `address`.
pub(super) fn vma_at(address: usize) -> Answer {
    const PROCMAP_QUERY: u64 = 0xC068_6611; // _IOWR('f', 17, 104)
    static UNSUPPORTED: AtomicBool = AtomicBool::new(false);
    static FD: OnceLock<Option<std::fs::File>> = OnceLock::new();
    if UNSUPPORTED.load(Ordering::Relaxed) {
        return Answer::Unsupported;
    }
    let Some(file) = FD.get_or_init(|| std::fs::File::open("/proc/self/maps").ok()) else {
        return Answer::Unsupported;
    };
    let mut q = Query {
        size: std::mem::size_of::<Query>() as u64,
        query_flags: 0,
        query_addr: address as u64,
        vma_start: 0,
        vma_end: 0,
        vma_flags: 0,
        vma_page_size: 0,
        vma_offset: 0,
        inode: 0,
        dev_major: 0,
        dev_minor: 0,
        vma_name_size: 0,
        build_id_size: 0,
        vma_name_addr: 0,
        build_id_addr: 0,
    };
    unsafe extern "C" {
        fn ioctl(fd: i32, request: u64, ...) -> i32;
    }
    loop {
        // SAFETY: an open `/proc/self/maps` descriptor and a `struct procmap_query` with `size`
        // set; the name and build-id buffers are null / 0.
        let rc = unsafe { ioctl(file.as_raw_fd(), PROCMAP_QUERY, &mut q as *mut Query) };
        if rc == 0 {
            return Answer::Found(Vma {
                start: q.vma_start,
                end: q.vma_end,
                flags: q.vma_flags,
                offset: q.vma_offset,
                inode: q.inode,
                dev: (q.dev_major, q.dev_minor),
            });
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::ENOENT) => return Answer::Absent,
            Some(libc::EINTR) => continue,
            _ => {
                UNSUPPORTED.store(true, Ordering::Relaxed);
                return Answer::Unsupported;
            }
        }
    }
}

/// How a walk over a range ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Walk {
    /// Every VMA of the range passed the test.
    Yes,
    /// A hole, or a VMA that failed it.
    No,
    Unsupported,
}

/// The most VMAs a range may span before the answer is "no" (a skip is worth a few `ioctl`s, not a
/// scan).
const MAX_VMAS: usize = 16;

/// Whether `[addr, addr + len)` is covered, without a hole, by VMAs that all pass `ok(vma, at)`
/// (`at` = where the range's part in that VMA starts).
pub(super) fn walk(addr: usize, len: usize, mut ok: impl FnMut(&Vma, usize) -> bool) -> Walk {
    let end = addr + len;
    let mut at = addr;
    for _ in 0..MAX_VMAS {
        match vma_at(at) {
            Answer::Unsupported => return Walk::Unsupported,
            Answer::Absent => return Walk::No,
            Answer::Found(v) => {
                if v.start as usize > at || !ok(&v, at) {
                    return Walk::No;
                }
                at = v.end as usize;
                if at >= end {
                    return Walk::Yes;
                }
            }
        }
    }
    Walk::No
}

/// The range shows `offset..offset + len` of the file `(dev, inode)` read-write and shared.
pub(super) fn shows_file(addr: usize, len: usize, dev: (u32, u32), inode: u64, offset: usize) -> Walk {
    walk(addr, len, |v, at| {
        v.read_write()
            && v.shared()
            && v.inode == inode
            && v.dev == dev
            && v.offset as usize + (at - v.start as usize) == offset + (at - addr)
    })
}

/// The range is private anonymous read-write memory (no file, no `PROT_NONE`).
pub(super) fn private_anon_rw(addr: usize, len: usize) -> Walk {
    walk(addr, len, |v, _| v.read_write() && !v.shared() && v.inode == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: usize = 4096;

    fn anon(len: usize, prot: i32) -> usize {
        // SAFETY: a private anonymous mapping owned by the test.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, prot, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_ne!(p, libc::MAP_FAILED);
        p as usize
    }

    #[test]
    fn private_anon_rw_tells_memory_apart_from_none_and_files() {
        if vma_at(anon(P, libc::PROT_READ | libc::PROT_WRITE)) == Answer::Unsupported {
            return;
        }
        let rw = anon(4 * P, libc::PROT_READ | libc::PROT_WRITE);
        assert_eq!(private_anon_rw(rw, 4 * P), Walk::Yes);
        // SAFETY: protecting the test's own page.
        unsafe { libc::mprotect((rw + P) as *mut _, P, libc::PROT_NONE) };
        assert_eq!(private_anon_rw(rw, 4 * P), Walk::No, "a PROT_NONE page in the middle");
        assert_eq!(private_anon_rw(rw + 2 * P, 2 * P), Walk::Yes);
        assert_eq!(private_anon_rw(rw, P), Walk::Yes, "a range inside one of the VMAs");
        // SAFETY: unmapping the test's own page.
        unsafe { libc::munmap((rw + 3 * P) as *mut _, P) };
        assert_eq!(private_anon_rw(rw + 2 * P, 2 * P), Walk::No, "a hole at the end");
    }
}
