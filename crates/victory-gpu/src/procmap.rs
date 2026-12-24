//! `PROCMAP_QUERY` (Linux 6.11+): one VMA of this process by address, from a cached
//! `/proc/self/maps` descriptor, with no text to format or parse.
//!
//! `maps::readable_end` used to read and parse the whole file (27k lines in a loaded title) on a
//! 20 ms snapshot, behind one mutex: in `b13` that was 37.7k questions, 129 s of `readable` stage
//! time summed over the threads (1359 ms per frame), max 1.8 s per question, all of it the file
//! (the XMem probe answered 3.9M others in 0.007 s). A query is a tree lookup in the kernel,
//! ~1-2 us, takes no lock of ours and is never stale. `VICTORY_READABLE_PROCMAP=0` = the snapshot.
//! Kernels without the ioctl answer `ENOTTY`/`EINVAL`: [`Query::Unsupported`], the caller falls back.

/// `PROCMAP_QUERY_VMA_READABLE`: only a VMA with read permission matches.
pub(crate) const VMA_READABLE: u64 = 0x01;

/// One VMA: `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Vma {
    pub start: u64,
    pub end: u64,
}

/// The answer of one query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Query {
    /// The VMA covering the address that has the permissions asked for.
    Found(Vma),
    /// No such VMA (unmapped, or mapped without those permissions).
    Absent,
    /// The kernel has no `PROCMAP_QUERY`.
    Unsupported,
}

/// Where readable memory containing `address` starts and ends, walking adjacent readable VMAs
/// (one allocation is often several `/proc/self/maps` lines, as in [`crate::maps::end_in`]):
/// `Ok(None)` when `address` is not readable, `Err(())` when `ask` says the kernel cannot answer.
/// At most 512 VMAs are walked: a shorter extent only makes a texture wait for a later bind.
pub(crate) fn readable_range(
    address: u64,
    mut ask: impl FnMut(u64) -> Query,
) -> Result<Option<(u64, u64)>, ()> {
    let (start, mut end) = match ask(address) {
        Query::Found(v) if v.start <= address && address < v.end => (v.start, v.end),
        Query::Found(_) | Query::Absent => return Ok(None),
        Query::Unsupported => return Err(()),
    };
    for _ in 0..512 {
        match ask(end) {
            Query::Found(v) if v.start == end && v.end > end => end = v.end,
            _ => break,
        }
    }
    Ok(Some((start, end)))
}

/// Where readable memory at `address` ends, walking adjacent readable VMAs.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn readable_extent(
    address: u64,
    ask: impl FnMut(u64) -> Query,
) -> Result<Option<u64>, ()> {
    readable_range(address, ask).map(|r| r.map(|(_, end)| end))
}

/// `struct procmap_query` (104 bytes).
#[cfg(target_os = "linux")]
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

/// One `PROCMAP_QUERY` of the live process.
#[cfg(target_os = "linux")]
pub(crate) fn query(address: u64, flags: u64) -> Query {
    use std::os::fd::AsRawFd;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};

    const PROCMAP_QUERY: u64 = 0xC068_6611; // _IOWR('f', 17, 104)
    static UNSUPPORTED: AtomicBool = AtomicBool::new(false);
    static FD: OnceLock<Option<std::fs::File>> = OnceLock::new();
    if UNSUPPORTED.load(Ordering::Relaxed) {
        return Query::Unsupported;
    }
    let Some(file) = FD.get_or_init(|| std::fs::File::open("/proc/self/maps").ok()) else {
        return Query::Unsupported;
    };
    let mut q = ProcmapQuery {
        size: std::mem::size_of::<ProcmapQuery>() as u64,
        query_flags: flags,
        query_addr: address,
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
        // SAFETY: `fd` is an open `/proc/self/maps` descriptor and `q` matches Linux's
        // `struct procmap_query` with `size` set; the name and build-id buffers are null/0.
        let rc = unsafe { ioctl(file.as_raw_fd(), PROCMAP_QUERY, &mut q as *mut ProcmapQuery) };
        if rc == 0 {
            return Query::Found(Vma { start: q.vma_start, end: q.vma_end });
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(2) => return Query::Absent, // ENOENT
            Some(4) => continue,             // EINTR
            _ => {
                UNSUPPORTED.store(true, Ordering::Relaxed);
                return Query::Unsupported;
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn query(_address: u64, _flags: u64) -> Query {
    Query::Unsupported
}

/// [`readable_range`] over the live process.
pub(crate) fn readable_range_live(address: u64) -> Result<Option<(u64, u64)>, ()> {
    readable_range(address, |a| query(a, VMA_READABLE))
}

/// [`readable_extent`] over the live process.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn readable_end_live(address: u64) -> Result<Option<u64>, ()> {
    readable_range_live(address).map(|r| r.map(|(_, end)| end))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(r: &[(u64, u64)]) -> impl FnMut(u64) -> Query + '_ {
        move |a| match r.iter().find(|(s, e)| *s <= a && a < *e) {
            Some(&(start, end)) => Query::Found(Vma { start, end }),
            None => Query::Absent,
        }
    }

    #[test]
    fn adjacent_readable_vmas_extend_and_a_gap_stops() {
        let r = [(0x1000, 0x2000), (0x2000, 0x3000), (0x4000, 0x5000)];
        assert_eq!(readable_extent(0x1800, rows(&r)), Ok(Some(0x3000)));
        assert_eq!(readable_extent(0x2000, rows(&r)), Ok(Some(0x3000)));
        assert_eq!(readable_extent(0x3800, rows(&r)), Ok(None));
        assert_eq!(readable_extent(0x4fff, rows(&r)), Ok(Some(0x5000)));
        assert_eq!(readable_extent(0x500, rows(&r)), Ok(None));
    }

    #[test]
    fn readable_range_returns_start_of_initial_vma_and_merged_end() {
        let r = [(0x1000, 0x2000), (0x2000, 0x3000), (0x4000, 0x5000)];
        assert_eq!(readable_range(0x1800, rows(&r)), Ok(Some((0x1000, 0x3000))));
        assert_eq!(readable_range(0x2500, rows(&r)), Ok(Some((0x2000, 0x3000))));
        assert_eq!(readable_range(0x3800, rows(&r)), Ok(None));
        assert_eq!(readable_range(0x4000, rows(&r)), Ok(Some((0x4000, 0x5000))));
    }

    #[test]
    fn an_old_kernel_is_an_error_not_unreadable() {
        assert_eq!(readable_extent(0x1000, |_| Query::Unsupported), Err(()));
        assert_eq!(readable_range(0x1000, |_| Query::Unsupported), Err(()));
    }
}
