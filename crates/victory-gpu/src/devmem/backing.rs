//! The host's grip on a title backing and the page-protection calls, per OS.
//!
//! A [`Held`] keeps a backing usable after the books forget it: on Linux a `dup` of the memfd; on
//! Windows the section HANDLE the books published (`PhysRun::fd`) plus the run's `keep`
//! reference, which owns the handle. `fd()` is what `phys::map_view` takes on both.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use crate::phys::PhysRun;

pub(crate) struct Held {
    fd: i32,
    _hold: Arc<dyn Any + Send + Sync>,
}

impl Held {
    pub(crate) fn of(run: &PhysRun) -> Result<Arc<Held>, String> {
        #[cfg(unix)]
        {
            // SAFETY: a dup of the books' fd, owned by us from here (a remap evacuates first, but
            // the fd must not depend on it).
            let fd = unsafe { libc::dup(run.fd) };
            if fd < 0 {
                return Err("dup".into());
            }
            // SAFETY: `fd` is a fresh descriptor nobody else owns.
            let owned: Arc<std::os::fd::OwnedFd> = Arc::new(unsafe { std::os::fd::FromRawFd::from_raw_fd(fd) });
            Ok(Arc::new(Held { fd, _hold: owned }))
        }
        #[cfg(windows)]
        {
            if run.fd < 0 {
                return Err("no section handle".into());
            }
            Ok(Arc::new(Held { fd: run.fd, _hold: run.keep.clone() }))
        }
    }

    pub(crate) fn fd(&self) -> i32 {
        self.fd
    }
}

/// `PROT_NONE` (`none`) or read-write on title memory the books say we mapped.
pub(crate) fn protect(ranges: &[(u64, u64)], none: bool) -> Result<(), String> {
    #[cfg(unix)]
    {
        let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileProtect);
        for &(a, l) in ranges {
            if none {
                // Marked before the call: a page closed is a page the orphan check may open (`orphan.rs`).
                super::orphan::note_range(a, l);
                // SAFETY: title memory the books say we mapped; a protection change only.
                if unsafe { libc::mprotect(a as *mut _, l as usize, libc::PROT_NONE) } != 0 {
                    return Err(format!("mprotect {a:#x}+{l:#x}: {}", std::io::Error::last_os_error()));
                }
            } else {
                // Not a bare `mprotect`: a hole in the range must not leave the pages after it closed.
                super::orphan::open_rw(a, l)?;
            }
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        if none { victory_devmem::winmem::protect_none(ranges) } else { victory_devmem::winmem::unprotect(ranges) }
    }
}

/// Granules whose host pages could not be reclaimed (Windows: title sections are not per-granule).
pub(crate) static PUNCH_KEPT: AtomicU64 = AtomicU64::new(0);

/// Frees `granule` bytes at `at` of the backing (keeps its size). Windows: the title's sections are
/// large, so the bytes are kept (counted in [`PUNCH_KEPT`]), never an error and never a fault.
pub(crate) fn punch(held: &Held, at: u64, granule: u64) -> Result<(), String> {
    #[cfg(unix)]
    {
        // SAFETY: a hole in the title's own backing memfd; KEEP_SIZE leaves the length alone.
        let r = unsafe { libc::fallocate(held.fd, libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, at as i64, granule as i64) };
        if r != 0 {
            return Err(format!("fallocate: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        let _ = (held, at);
        PUNCH_KEPT.fetch_add(granule, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}
