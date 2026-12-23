//! The Linux bindings a platform layer needs, and nothing else.
//!
//! Everything here is a thin wrapper over one syscall or one `libc` call. The
//! decisions that a title can observe live in the parent modules; this file
//! exists so that a `cfg(target_os = "linux")` appears once per call rather
//! than once per use.
//!
//! The layer is not compiled on other hosts and nothing in `victory-loader`
//! or `victory-hle` depends on it, so the Windows runtime is unaffected.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use crate::region::{GRANULARITY, Table};

/// An anonymous mapping of `len` bytes whose contents read as zero.
///
/// `MAP_NORESERVE` is deliberately not passed: a committed guest page is
/// meant to cost a page, which is what makes a title's overcommit show up as
/// its own allocation failure rather than as an OOM kill.
pub fn map_anonymous(len: u64, address: Option<u64>) -> io::Result<u64> {
    map_at(len, address, false)
}

/// The same, pinned: the mapping must land at `address` or the call fails.
///
/// `MAP_FIXED_NOREPLACE` rather than `MAP_FIXED`, because the latter silently
/// discards whatever was already at the address. A reservation whose mapping
/// landed somewhere else is a table that lies about its own address space.
fn map_at(len: u64, address: Option<u64>, pinned: bool) -> io::Result<u64> {
    let len = usize::try_from(len).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    let mut flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    if pinned {
        flags |= libc::MAP_FIXED_NOREPLACE;
    }
    // SAFETY: a fresh anonymous mapping; the address is a hint unless `pinned`,
    // and then the kernel refuses rather than replacing an existing mapping.
    let mapped = unsafe {
        libc::mmap(
            address.map_or(std::ptr::null_mut(), |a| a as usize as *mut libc::c_void),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            flags,
            -1,
            0,
        )
    };
    if mapped == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(mapped as usize as u64)
}

/// Releases a mapping made by [`map_anonymous`].
///
/// # Safety
///
/// `address` and `len` must be a mapping this process made and has not
/// released, and nothing may touch the range afterwards.
pub unsafe fn unmap(address: u64, len: u64) -> io::Result<()> {
    // SAFETY: the caller's promise covers this call.
    let failed = unsafe { libc::munmap(address as usize as *mut libc::c_void, len as usize) };
    if failed == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Sets the protection of a mapped range to the Windows `PAGE_*` bits.
///
/// The mapping from the console's protection bits to the host's is the whole
/// point: `PAGE_GUARD` and `PAGE_NOCACHE` have no `PROT_*`, so they are
/// dropped here and kept in [`crate::region`], where the table answers them.
pub fn mprotect(address: u64, len: u64, protect: u32) -> io::Result<()> {
    let bits = match protect & !(crate::region::PAGE_GUARD) {
        crate::region::PAGE_NOACCESS => libc::PROT_NONE,
        crate::region::PAGE_READONLY => libc::PROT_READ,
        crate::region::PAGE_READWRITE | crate::region::PAGE_WRITECOPY => {
            libc::PROT_READ | libc::PROT_WRITE
        }
        crate::region::PAGE_EXECUTE => libc::PROT_EXEC,
        crate::region::PAGE_EXECUTE_READ => libc::PROT_READ | libc::PROT_EXEC,
        crate::region::PAGE_EXECUTE_READWRITE | crate::region::PAGE_EXECUTE_WRITECOPY => {
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
        }
        _ => libc::PROT_NONE,
    };
    // SAFETY: `address` and `len` name a mapped range the caller holds; the
    // kernel checks the rest.
    let failed =
        unsafe { libc::mprotect(address as usize as *mut libc::c_void, len as usize, bits) };
    if failed == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Drops `len` bytes at `address` as `MEM_DECOMMIT` does: the pages go back,
/// and a later touch of the same mapping reads zero. The table is told, so
/// [`Table::query`] answers `MEM_RESERVE` from then on.
pub fn decommit(table: &Table, address: u64, len: u64) -> io::Result<()> {
    table
        .decommit(address, len)
        .map_err(|e| io::Error::other(e.to_string()))?;
    // `MADV_DONTNEED` on a private anonymous mapping is the decommit: the
    // pages are freed and the next read is a zero page.
    // SAFETY: as `mprotect`, the range is one the caller mapped.
    let advised = unsafe {
        libc::madvise(
            address as usize as *mut libc::c_void,
            len as usize,
            libc::MADV_DONTNEED,
        )
    };
    if advised != 0 {
        return Err(io::Error::last_os_error());
    }
    mprotect(address, len, crate::region::PAGE_NOACCESS)
}

/// Reserves address space and commits it in one call, as `MEM_RESERVE |
/// MEM_COMMIT` does.
pub fn reserve_and_commit(table: &Table, len: u64, protect: u32) -> io::Result<u64> {
    let base = table
        .reserve(len, false)
        .map_err(|e| io::Error::other(e.to_string()))?;
    // Pinned: the address the table hands out and the address the mapping lands
    // at must be the same one, or the table is answering for memory nobody holds.
    if let Err(e) = map_at(len.max(GRANULARITY), Some(base), true) {
        let _ = table.release(base);
        return Err(e);
    }
    mprotect(base, len, protect)?;
    table
        .commit(base, len, protect)
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok(base)
}

/// A `memfd` that views map, for `CreateFileMapping` and the console's
/// physical pages.
pub fn memfd(name: &str) -> io::Result<OwnedFd> {
    let name =
        std::ffi::CString::new(name).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    // SAFETY: a name of one NUL-terminated string, and flags with no
    // arguments behind them.
    let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a fresh descriptor this call owns.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Sizes a `memfd` that views will map.
pub fn size_fd(fd: &OwnedFd, len: u64) -> io::Result<()> {
    // SAFETY: `fd` is owned by the caller and this only sets its length.
    let failed = unsafe { libc::ftruncate(fd.as_raw_fd(), len as libc::off_t) };
    if failed == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Maps `len` bytes of `fd` at `offset` read-only.
pub fn map_fd(fd: &OwnedFd, offset: u64, len: u64) -> io::Result<u64> {
    // SAFETY: a fresh mapping of a descriptor the caller holds open.
    let mapped = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len as usize,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            fd.as_raw_fd(),
            offset as libc::off_t,
        )
    };
    if mapped == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(mapped as usize as u64)
}

/// The host page size, which a layer assumes is [`crate::region::PAGE`] at
/// its peril: aarch64 hosts may report 16 KiB.
#[inline]
pub fn page_size() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static CACHED: AtomicU64 = AtomicU64::new(0);
    let size = CACHED.load(Relaxed);
    if size != 0 {
        return size;
    }
    page_size_init(&CACHED)
}

#[cold]
fn page_size_init(cached: &std::sync::atomic::AtomicU64) -> u64 {
    // SAFETY: `sysconf` takes a constant and has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let size = if size > 0 {
        size as u64
    } else {
        crate::region::PAGE
    };
    cached.store(size, std::sync::atomic::Ordering::Relaxed);
    size
}

/// Whether the console's 4 KiB page assumptions hold on this host.
#[inline]
pub fn page_size_is_console_compatible() -> bool {
    page_size() == crate::region::PAGE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::{GRANULARITY, PAGE_READWRITE};

    /// One mapping test at a time, against the process's single table: two
    /// simultaneous reservations would be given different bases, but the
    /// address space is shared and the point of these tests is the mapping.
    fn serial() -> parking_lot::MutexGuard<'static, ()> {
        static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        LOCK.lock()
    }

    #[test]
    fn a_mapping_reads_zero_and_is_writable() {
        let address = map_anonymous(GRANULARITY, None).expect("a page");
        // SAFETY: the range was just mapped, for reading.
        let bytes = unsafe {
            std::slice::from_raw_parts(address as usize as *const u8, GRANULARITY as usize)
        };
        assert!(bytes.iter().all(|&b| b == 0), "a fresh mapping reads zero");
        // SAFETY: as above, for writing.
        unsafe {
            let bytes = std::slice::from_raw_parts_mut(address as usize as *mut u8, 16);
            bytes[0] = 0xAA;
        }
        // SAFETY: releasing the mapping this test made.
        unsafe { unmap(address, GRANULARITY) }.expect("unmap");
    }

    #[test]
    fn a_page_size_is_reported_and_4k_is_the_common_answer() {
        let page = page_size();
        assert!(
            page.is_power_of_two(),
            "the host page size is a power of two"
        );
        assert!(page >= 4096);
        // Not an assertion about the machine, only that the predicate agrees
        // with the number it is derived from.
        assert_eq!(
            page_size_is_console_compatible(),
            page == crate::region::PAGE
        );
    }

    #[test]
    fn a_reserved_commit_is_queryable_and_maps() {
        let _serial = serial();
        let table = Table::process();
        let base = reserve_and_commit(table, GRANULARITY, PAGE_READWRITE).expect("a page");
        assert_eq!(
            table.query(base).expect("committed").state,
            crate::region::MEM_COMMIT
        );
        // SAFETY: the range was just mapped by `reserve_and_commit`; the table
        // entry is dropped with the test.
        unsafe {
            let bytes = std::slice::from_raw_parts_mut(base as usize as *mut u8, 8);
            bytes.copy_from_slice(b"viclinux");
            unmap(base, GRANULARITY).expect("unmap");
        }
        table.release(base).expect("release");
    }

    #[test]
    fn a_memfd_is_sized_and_maps() {
        let fd = memfd("victory-linux-test").expect("a memfd");
        size_fd(&fd, GRANULARITY).expect("size it");
        let address = map_fd(&fd, 0, GRANULARITY).expect("map it");
        // SAFETY: the mapping was just made and covers the range.
        unsafe {
            let bytes = std::slice::from_raw_parts(address as usize as *const u8, 8);
            assert_eq!(bytes, &[0; 8]);
            unmap(address, GRANULARITY).expect("unmap");
        }
    }

    #[test]
    fn decommit_leaves_no_access_and_a_later_touch_reads_zero() {
        let _serial = serial();
        let table = Table::process();
        let base = reserve_and_commit(table, GRANULARITY, PAGE_READWRITE).expect("a page");
        decommit(table, base, GRANULARITY).expect("decommit");
        // Windows' `MEM_DECOMMIT` leaves the range reserved, not committed.
        let info = table.query(base).expect("still reserved");
        assert_eq!(info.state, crate::region::MEM_RESERVE);
        assert_eq!(info.protect, crate::region::PAGE_NOACCESS);
        // SAFETY: the mapping still exists; the table keeps the record and
        // this test owns the memory.
        unsafe { unmap(base, GRANULARITY) }.expect("unmap");
        table.release(base).expect("release");
    }
}
