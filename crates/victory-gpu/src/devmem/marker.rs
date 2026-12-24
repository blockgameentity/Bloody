//! Guard markers in the page table (`MADV_GUARD_INSTALL` / `MADV_GUARD_REMOVE`, Linux 6.15+ on shared mappings): the two calls and the
//! one rule everyone who opens a page follows.
//!
//! A marker closes a page whatever the mapping's protection is, and it stays through `mprotect`, `MADV_DONTNEED` and a hole punched in the
//! backing: only `MADV_GUARD_REMOVE` or a new mapping takes it away. So `mprotect(READ | WRITE)` alone opens a page only where nobody
//! installed one. [`lift`] goes beside it. It costs nothing while no marker was ever installed ([`used`]), it is async-signal-safe (atomics
//! and `madvise`), and it cannot fail in a way that leaves a marker behind unseen: what the kernel refuses (`EINVAL`: a mapping that takes no
//! markers or a kernel without them, `ENOMEM`: a hole) has none.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

pub(crate) const INSTALL: i32 = 102;
pub(crate) const REMOVE: i32 = 103;
const PAGE: u64 = 4096;

/// A marker may exist somewhere. Set before the first install, never cleared.
static USED: AtomicBool = AtomicBool::new(false);

pub(crate) fn used() -> bool {
    USED.load(Relaxed)
}

/// One `madvise` over `[a, a + l)`, asked again while the kernel says "again".
fn advise(a: u64, l: u64, advice: i32) -> Result<(), std::io::Error> {
    loop {
        // SAFETY: title pages the caller closes or opens; a marker changes no byte of the shared backing.
        if unsafe { libc::madvise(a as *mut _, l as usize, advice) } == 0 {
            return Ok(());
        }
        let e = std::io::Error::last_os_error();
        if !matches!(e.raw_os_error(), Some(libc::EINTR | libc::EAGAIN)) {
            return Err(e);
        }
    }
}

/// Closes `[a, a + l)`. An error may leave a part of it closed: the caller opens or closes all of it another way.
pub(crate) fn install(a: u64, l: u64) -> Result<(), std::io::Error> {
    USED.store(true, Relaxed);
    advise(a, l, INSTALL)
}

/// Takes the markers off `[a, a + l)`, past holes and mappings that hold none. What the mapping itself allows then holds.
pub(crate) fn lift(a: u64, l: u64) {
    if l == 0 || !used() {
        return;
    }
    // The kernel goes on past a hole (`ENOMEM` at the end) but stops at a mapping that takes no markers (`EINVAL`).
    match advise(a, l, REMOVE) {
        Ok(()) => return,
        Err(e) if e.raw_os_error() == Some(libc::ENOMEM) => {}
        Err(_) if l <= PAGE => return,
        Err(_) => {}
    }
    let mut p = a & !(PAGE - 1);
    while p < a.saturating_add(l) {
        let _ = advise(p, PAGE, REMOVE);
        p += PAGE;
    }
}

/// Whether this kernel installs and removes markers on a shared mapping (asked on one of our own).
pub(crate) fn supported() -> bool {
    // SAFETY: a fresh anonymous shared mapping, unmapped below.
    unsafe {
        let p = libc::mmap(std::ptr::null_mut(), PAGE as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_ANONYMOUS, -1, 0);
        if p == libc::MAP_FAILED {
            return false;
        }
        let ok = advise(p as u64, PAGE, INSTALL).is_ok() && advise(p as u64, PAGE, REMOVE).is_ok();
        libc::munmap(p, PAGE as usize);
        ok
    }
}
