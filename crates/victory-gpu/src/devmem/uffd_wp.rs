//! Synchronous `userfaultfd` write-protect (`UFFDIO_WRITEPROTECT`, Linux 5.19+ on shared memfd):
//! low-level ioctls, feature detection, and async-signal-safe clear for `devmem/orphan.rs`.
//!
//! `UFFDIO_WRITEPROTECT` takes `mmap_lock` for **reading** only and does **not** split VMAs (it sets
//! `_PAGE_UFFD_WP` in the PTE). Unlike `MADV_GUARD_INSTALL` (which blocks both reads and writes),
//! a write-protected page stays readable at full speed while any user-mode write blocks in the
//! kernel and delivers a `UFFD_EVENT_PAGEFAULT` (`UFFD_PAGEFAULT_FLAG_WP`) message on [`fd`].
//!
//! **Linux 7.3.9 quirk (verified 2026-12-25):** calling `MADV_GUARD_INSTALL` on a PTE that currently
//! holds `_PAGE_UFFD_WP` hangs the calling thread indefinitely (even with a reader thread polling
//! `uffd`). Callers must never install a guard marker over an active WP page; use
//! `mprotect(PROT_NONE)` then [`clear`].
//!
//! **Safety with `devmem/orphan.rs`:** `UFFD_WP` survives `mprotect(PROT_READ | PROT_WRITE)`, just
//! like a guard marker, so [`clear`] runs beside `marker::lift` in both `orphan::open_page` and
//! `orphan::open_rw`. It is a single relaxed load while [`used`] is false, and async-signal-safe
//! (raw `ioctl` on a stack struct) once true.

use std::os::fd::AsRawFd;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::Relaxed};

pub(crate) const PAGE: u64 = 4096;

const UFFD_USER_MODE_ONLY: i32 = 1;
const UFFD_API: u64 = 0xAA;
const FEAT_PAGEFAULT_FLAG_WP: u64 = 1 << 0;
const FEAT_WP_SHMEM: u64 = 1 << 12;
const FEAT_WP_UNPOP: u64 = 1 << 13;
const REG_MODE_WP: u64 = 1 << 1;
const WP_MODE_WP: u64 = 1 << 0;

// Verified against <linux/userfaultfd.h> on Linux 7.3.9.
const UFFDIO_API: u64 = 0xc018_aa3f;
const UFFDIO_REGISTER: u64 = 0xc020_aa00;
const UFFDIO_WAKE: u64 = 0x8010_aa02;
const UFFDIO_WRITEPROTECT: u64 = 0xc018_aa06;

pub(crate) const UFFD_EVENT_PAGEFAULT: u8 = 0x12;
pub(crate) const UFFD_PAGEFAULT_FLAG_WP: u64 = 1 << 1;

const PROCMAP_QUERY: u64 = 0xC068_6611; // _IOWR('f', 17, 104)
pub(crate) const VMA_READABLE: u64 = 0x01;
pub(crate) const VMA_WRITABLE: u64 = 0x02;
pub(crate) const VMA_SHARED: u64 = 0x08;

#[repr(C)]
struct Api {
    api: u64,
    features: u64,
    ioctls: u64,
}

#[repr(C)]
struct Register {
    start: u64,
    len: u64,
    mode: u64,
    ioctls: u64,
}

#[repr(C)]
struct Range {
    start: u64,
    len: u64,
}

#[repr(C)]
struct Wp {
    start: u64,
    len: u64,
    mode: u64,
}

/// Raw `struct uffd_msg` (32 bytes on x86_64 Linux).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Msg {
    pub(crate) event: u8,
    reserved1: u8,
    reserved2: u16,
    reserved3: u32,
    pub(crate) flags: u64,
    pub(crate) address: u64,
    pub(crate) ptid: u64,
}

#[repr(C)]
struct ProcmapQuery {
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

/// The single process-wide `userfaultfd` descriptor (`-1` until initialized or if unavailable).
static FD: AtomicI32 = AtomicI32::new(-1);
/// Set before the first `UFFDIO_WRITEPROTECT(..., WP)` call, never cleared.
static USED: AtomicBool = AtomicBool::new(false);

pub(crate) fn used() -> bool {
    USED.load(Relaxed)
}

pub(crate) fn fd() -> Option<i32> {
    let f = FD.load(Relaxed);
    (f >= 0).then_some(f)
}

fn open_uffd() -> Option<i32> {
    // SAFETY: plain syscall creating a process-owned fd.
    let f = unsafe {
        libc::syscall(
            libc::SYS_userfaultfd,
            libc::O_CLOEXEC | libc::O_NONBLOCK | UFFD_USER_MODE_ONLY,
        )
    };
    if f < 0 {
        return None;
    }
    let f = f as i32;
    let mut api = Api {
        api: UFFD_API,
        features: FEAT_PAGEFAULT_FLAG_WP | FEAT_WP_SHMEM | FEAT_WP_UNPOP,
        ioctls: 0,
    };
    // SAFETY: valid struct for `UFFDIO_API`.
    if unsafe { libc::ioctl(f, UFFDIO_API as _, &mut api) } < 0 {
        // SAFETY: owned fd.
        unsafe { libc::close(f) };
        return None;
    }
    Some(f)
}

/// Opens and caches the shared `userfaultfd` descriptor, or returns `None` if unavailable.
pub(crate) fn ensure() -> Option<i32> {
    static INIT: OnceLock<Option<i32>> = OnceLock::new();
    *INIT.get_or_init(|| {
        let f = open_uffd()?;
        // Smoke-test on a scratch shared anonymous page so we confirm shmem WP works end-to-end.
        // SAFETY: private scratch mapping, unmapped before return.
        let ok = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                PAGE as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if p == libc::MAP_FAILED {
                false
            } else {
                let addr = p as u64;
                let mut reg = Register { start: addr, len: PAGE, mode: REG_MODE_WP, ioctls: 0 };
                let r1 = libc::ioctl(f, UFFDIO_REGISTER as _, &mut reg) == 0;
                let mut wp = Wp { start: addr, len: PAGE, mode: WP_MODE_WP };
                let r2 = r1 && libc::ioctl(f, UFFDIO_WRITEPROTECT as _, &mut wp) == 0;
                let mut cl = Wp { start: addr, len: PAGE, mode: 0 };
                let r3 = r2 && libc::ioctl(f, UFFDIO_WRITEPROTECT as _, &mut cl) == 0;
                libc::munmap(p, PAGE as usize);
                r3
            }
        };
        if !ok {
            // SAFETY: owned fd.
            unsafe { libc::close(f) };
            return None;
        }
        FD.store(f, Relaxed);
        Some(f)
    })
}

/// Whether this kernel supports synchronous `userfaultfd` write-protect on shared mappings.
pub(crate) fn supported() -> bool {
    ensure().is_some()
}

/// Returns `(vma_start, vma_end, vma_flags)` for the VMA covering `addr` via `PROCMAP_QUERY`.
pub(crate) fn vma_bounds(addr: u64) -> Option<(u64, u64, u64)> {
    static MAPS: OnceLock<Option<std::fs::File>> = OnceLock::new();
    let file = MAPS.get_or_init(|| std::fs::File::open("/proc/self/maps").ok()).as_ref()?;
    let mut q = ProcmapQuery {
        size: std::mem::size_of::<ProcmapQuery>() as u64,
        query_flags: 0,
        query_addr: addr,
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
    // SAFETY: valid struct for `PROCMAP_QUERY` on `/proc/self/maps`.
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), PROCMAP_QUERY as _, &mut q) };
    (rc == 0 && q.vma_end > q.vma_start).then_some((q.vma_start, q.vma_end, q.vma_flags))
}

/// Registers `[start, start + len)` with `UFFDIO_REGISTER_MODE_WP` (idempotent on Linux 7.x).
pub(crate) fn register(start: u64, len: u64) -> Result<(), std::io::Error> {
    let f = fd().ok_or_else(|| std::io::Error::from_raw_os_error(libc::ENOSYS))?;
    let mut reg = Register { start, len, mode: REG_MODE_WP, ioctls: 0 };
    // SAFETY: valid struct over caller's VMA range.
    if unsafe { libc::ioctl(f, UFFDIO_REGISTER as _, &mut reg) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

fn wp_ioctl(f: i32, start: u64, len: u64, mode: u64) -> Result<(), std::io::Error> {
    let mut w = Wp { start, len, mode };
    loop {
        // SAFETY: valid struct for `UFFDIO_WRITEPROTECT`; changes PTE WP bit only.
        if unsafe { libc::ioctl(f, UFFDIO_WRITEPROTECT as _, &mut w) } == 0 {
            return Ok(());
        }
        let e = std::io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::EINTR) {
            return Err(e);
        }
    }
}

/// Marks `[start, start + len)` write-protected (under `mmap_read_lock`, no VMA split).
pub(crate) fn protect(start: u64, len: u64) -> Result<(), std::io::Error> {
    let f = fd().ok_or_else(|| std::io::Error::from_raw_os_error(libc::ENOSYS))?;
    USED.store(true, Relaxed);
    wp_ioctl(f, start, len, WP_MODE_WP)
}

/// Clears write-protect on `[start, start + len)` and wakes any thread blocked on a WP fault there.
/// Async-signal-safe (atomics + raw `ioctl`); walks page-by-page across holes or unregistered pages.
pub(crate) fn clear(start: u64, len: u64) {
    if len == 0 || !used() {
        return;
    }
    let f = FD.load(Relaxed);
    if f < 0 {
        return;
    }
    let a = start & !(PAGE - 1);
    let end = start.saturating_add(len).next_multiple_of(PAGE);
    if wp_ioctl(f, a, end - a, 0).is_ok() || end - a <= PAGE {
        return;
    }
    let mut p = a;
    while p < end {
        let _ = wp_ioctl(f, p, PAGE, 0);
        p += PAGE;
    }
}

/// Wakes any thread blocked on a fault in `[start, start + len)` without clearing WP
/// (used when `on_fault` returns a retryable outcome such as `stale_retry`).
pub(crate) fn wake(start: u64, len: u64) {
    let f = FD.load(Relaxed);
    if f < 0 || len == 0 {
        return;
    }
    let mut r = Range { start: start & !(PAGE - 1), len: len.next_multiple_of(PAGE) };
    // SAFETY: valid `uffdio_range` struct.
    unsafe {
        let _ = libc::ioctl(f, UFFDIO_WAKE as _, &mut r);
    }
}

/// Polls `f` for readability up to `timeout_ms`.
pub(crate) fn poll_fd(f: i32, timeout_ms: i32) -> bool {
    let mut pfd = libc::pollfd { fd: f, events: libc::POLLIN, revents: 0 };
    // SAFETY: valid stack `pollfd`.
    unsafe { libc::poll(&mut pfd, 1, timeout_ms) > 0 && (pfd.revents & libc::POLLIN) != 0 }
}

/// Reads available `uffd_msg` records into `out` (non-blocking).
pub(crate) fn read_msgs(f: i32, out: &mut [Msg]) -> usize {
    let bytes = std::mem::size_of_val(out);
    // SAFETY: `out` is a valid slice of `Msg` (32 bytes, matching `struct uffd_msg`).
    let n = unsafe { libc::read(f, out.as_mut_ptr().cast(), bytes) };
    if n <= 0 {
        return 0;
    }
    (n as usize) / std::mem::size_of::<Msg>()
}
