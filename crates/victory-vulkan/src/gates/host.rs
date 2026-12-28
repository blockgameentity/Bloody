//! Host-side helpers of the gates: address-space reservations, `/proc`
//! lookups and the copy loops whose speed the gates record.

use std::time::Instant;

/// 2^40: the DXR rule's ceiling for title graphics memory (AGENTS.md).
pub const LIMIT_2_40: u64 = 1 << 40;

/// Reserves `size` bytes of address space below 2^40 with `PROT_NONE`, at one
/// of a few fixed candidates (`MAP_FIXED_NOREPLACE`, so an occupied range is
/// refused rather than clobbered).
pub fn reserve_below_2_40(size: u64) -> Option<*mut u8> {
    // Candidates well under 1 TiB and far from the heap and the loader.
    for step in 0..64_u64 {
        let want = 0x00A0_0000_0000_u64 + step * 0x0004_0000_0000;
        if want + size > LIMIT_2_40 {
            break;
        }
        // SAFETY: an anonymous PROT_NONE mapping at a hinted fixed address
        // that must not replace anything; no memory is touched.
        let got = unsafe {
            libc::mmap(
                want as *mut libc::c_void,
                size as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE
                    | libc::MAP_ANONYMOUS
                    | libc::MAP_NORESERVE
                    | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if got != libc::MAP_FAILED && got as u64 == want {
            return Some(got.cast());
        }
        if got != libc::MAP_FAILED {
            // An old kernel ignored the flag and moved it: give it back.
            // SAFETY: the mapping was just made here.
            unsafe { libc::munmap(got, size as usize) };
        }
    }
    None
}

/// Releases a reservation.
pub fn release(at: *mut u8, size: u64) {
    // SAFETY: the caller made the mapping with `reserve_below_2_40` or mmap.
    unsafe { libc::munmap(at.cast(), size as usize) };
}

/// Whether `addr..addr+len` is free: a `MAP_FIXED_NOREPLACE` attempt, undone
/// at once. `Err(errno)` is the refusal (`EEXIST` = occupied).
pub fn try_claim(addr: u64, len: u64) -> Result<(), i32> {
    // SAFETY: as in `reserve_below_2_40`; a success is unmapped straight away.
    let got = unsafe {
        libc::mmap(
            addr as *mut libc::c_void,
            len as usize,
            libc::PROT_NONE,
            libc::MAP_PRIVATE
                | libc::MAP_ANONYMOUS
                | libc::MAP_NORESERVE
                | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if got == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0));
    }
    if got as u64 != addr {
        // SAFETY: made just above.
        unsafe { libc::munmap(got, len as usize) };
        return Err(libc::EEXIST);
    }
    // SAFETY: made just above.
    unsafe { libc::munmap(got, len as usize) };
    Ok(())
}

/// The `/proc/self/maps` line that covers `addr`, if any.
pub fn maps_line(addr: u64) -> Option<String> {
    let text = std::fs::read_to_string("/proc/self/maps").ok()?;
    text.lines()
        .find(|l| {
            let range = l.split_whitespace().next().unwrap_or("");
            let (a, b) = range.split_once('-').unwrap_or(("0", "0"));
            let a = u64::from_str_radix(a, 16).unwrap_or(0);
            let b = u64::from_str_radix(b, 16).unwrap_or(0);
            (a..b).contains(&addr)
        })
        .map(str::to_owned)
}

/// Resident set in KiB from `/proc/self/statm`.
#[allow(dead_code)]
pub fn rss_kib() -> u64 {
    let text = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    text.split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u64>().ok())
        .map_or(0, |pages| pages * 4)
}

/// Writes `bytes` into `dst` with `memcpy` from a RAM buffer (in 4 MiB
/// pieces, over and over): the title's sequential-write pattern. GB/s.
pub fn write_gbps(dst: *mut u8, bytes: usize) -> f64 {
    let piece = 4 << 20;
    let source = vec![0xA5_u8; piece];
    let start = Instant::now();
    let mut done = 0;
    while done < bytes {
        let n = piece.min(bytes - done);
        // SAFETY: the caller owns `bytes` writable bytes at `dst`.
        unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), dst.add(done), n) };
        done += n;
    }
    bytes as f64 / start.elapsed().as_secs_f64() / 1e9
}

/// `memset` of `bytes` at `dst`: GB/s.
pub fn fill_gbps(dst: *mut u8, bytes: usize) -> f64 {
    let start = Instant::now();
    // SAFETY: the caller owns `bytes` writable bytes at `dst`.
    unsafe { std::ptr::write_bytes(dst, 0x5A, bytes) };
    bytes as f64 / start.elapsed().as_secs_f64() / 1e9
}

/// Reads `bytes` from `src` with `memcpy` into RAM: MB/s.
pub fn read_mbps(src: *const u8, bytes: usize) -> f64 {
    let mut sink = vec![0_u8; bytes];
    let start = Instant::now();
    // SAFETY: the caller owns `bytes` readable bytes at `src`.
    unsafe { std::ptr::copy_nonoverlapping(src, sink.as_mut_ptr(), bytes) };
    let secs = start.elapsed().as_secs_f64();
    std::hint::black_box(&sink);
    bytes as f64 / secs / 1e6
}

/// Reads `bytes` from `src` with 8-byte volatile loads (a title's read of one
/// field, not a streaming copy): MB/s.
pub fn read_u64_mbps(src: *const u64, words: usize) -> f64 {
    let start = Instant::now();
    let mut sum = 0_u64;
    for i in 0..words {
        // SAFETY: the caller owns `words` readable words at `src`.
        sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(src.add(i)) });
    }
    std::hint::black_box(sum);
    (words * 8) as f64 / start.elapsed().as_secs_f64() / 1e6
}

/// Ordinary anonymous memory, touched, for the RAM side of a comparison.
pub struct Ram {
    pub ptr: *mut u8,
    pub len: usize,
}

impl Ram {
    pub fn new(len: usize) -> Ram {
        // SAFETY: an anonymous private read/write mapping.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED, "mmap of {len} bytes of RAM");
        // SAFETY: just mapped, `len` bytes writable: touch every page.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 1, len) };
        Ram {
            ptr: ptr.cast(),
            len,
        }
    }
}

impl Drop for Ram {
    fn drop(&mut self) {
        // SAFETY: mapped in `new`.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

/// A `memfd` of `len` bytes (sparse), for the import gate.
pub fn memfd(len: u64) -> i32 {
    // SAFETY: plain syscalls; the fd is the caller's to close.
    unsafe {
        let fd = libc::memfd_create(c"victory-gate".as_ptr(), 0);
        assert!(fd >= 0, "memfd_create");
        assert_eq!(libc::ftruncate(fd, len as libc::off_t), 0, "ftruncate");
        fd
    }
}

/// Maps `len` bytes of `fd` shared read/write, anywhere (`None` = failed).
pub fn map_shared(fd: i32, len: u64, at: Option<u64>) -> Result<*mut u8, i32> {
    let (addr, flags) = match at {
        Some(a) => (
            a as *mut libc::c_void,
            libc::MAP_SHARED | libc::MAP_FIXED_NOREPLACE,
        ),
        None => (std::ptr::null_mut(), libc::MAP_SHARED),
    };
    // SAFETY: a shared mapping of an fd the caller owns.
    let got = unsafe {
        libc::mmap(
            addr,
            len as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            flags,
            fd,
            0,
        )
    };
    if got == libc::MAP_FAILED {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
    } else {
        Ok(got.cast())
    }
}

/// `strerror` text for an errno.
pub fn errno_text(e: i32) -> String {
    format!("{} (errno {e})", std::io::Error::from_raw_os_error(e))
}

/// Bytes the memfd really holds (allocated pages), in KiB: `st_blocks` of an
/// `fstat`. Pages a driver faults in or pins at import show up here.
pub fn memfd_blocks_kib(fd: i32) -> u64 {
    // SAFETY: an owned fd and a zeroed `stat` the call fills.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: as above.
    assert_eq!(unsafe { libc::fstat(fd, &mut st) }, 0, "fstat");
    st.st_blocks as u64 / 2
}

/// This process's resident shared-memory pages (`RssShmem` of
/// `/proc/self/status`), in KiB: memfd pages mapped and touched here.
pub fn rss_shmem_kib() -> u64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    text.lines()
        .find_map(|l| l.strip_prefix("RssShmem:"))
        .and_then(|v| v.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}
