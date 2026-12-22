//! CPU probes of G24 on a mapping of video memory: the speed of each way to read and write it,
//! locked operations, and whether the kernel paths the port uses on title memory accept it.

use std::time::Instant;

use super::host;

/// Reads `bytes` (16 B aligned) with `MOVNTDQA` streaming loads, the one fast read of a
/// write-combined mapping: MB/s, or 0 without SSE4.1.
pub(super) fn stream_read_mbps(src: *const u8, bytes: usize) -> f64 {
    #[target_feature(enable = "sse4.1")]
    fn go(src: *const u8, bytes: usize) -> f64 {
        use std::arch::x86_64::{__m128i, _mm_add_epi64, _mm_setzero_si128, _mm_stream_load_si128};
        let start = Instant::now();
        let mut sum = _mm_setzero_si128();
        for i in 0..bytes / 16 {
            // SAFETY: the caller owns `bytes` readable, 16 B aligned bytes at `src`.
            sum = _mm_add_epi64(sum, unsafe { _mm_stream_load_si128(src.cast::<__m128i>().add(i)) });
        }
        std::hint::black_box(sum);
        bytes as f64 / start.elapsed().as_secs_f64() / 1e6
    }
    if !std::arch::is_x86_feature_detected!("sse4.1") {
        return 0.0;
    }
    // SAFETY: SSE4.1 was detected.
    unsafe { go(src, bytes) }
}

/// Nanoseconds per `lock add` on a `u64` at `at`, over `n` operations on the same word.
pub(super) fn locked_ns(at: *mut u64, n: u32) -> f64 {
    // SAFETY: the caller owns an aligned word at `at`, touched by nobody else meanwhile.
    let word = unsafe { std::sync::atomic::AtomicU64::from_ptr(at) };
    let start = Instant::now();
    for _ in 0..n {
        word.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    start.elapsed().as_secs_f64() * 1e9 / f64::from(n)
}

fn errno() -> String {
    host::errno_text(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
}

fn outcome(got: isize, want: usize) -> String {
    if got == want as isize { "ok".into() } else if got < 0 { errno() } else { format!("short {got}") }
}

/// What the kernel paths the port runs on title memory answer for `len` bytes (>= 128 KiB, page
/// aligned) of a mapping at `at`. A driver mapping refuses `get_user_pages`, so `process_vm_readv`
/// (value waits, `host::read_into`) is expected to fail here.
pub(super) fn syscalls(at: *mut u8, len: usize) -> String {
    let n = 4096_usize;
    let mut buf = vec![0_u8; n];
    let local = libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: n };
    let remote = libc::iovec { iov_base: at.cast(), iov_len: n };
    // SAFETY: both vectors describe live memory of this process.
    let readv = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    let readv = outcome(readv, n);
    let fd = host::memfd(len as u64);
    let data = vec![7_u8; n];
    // SAFETY: an owned fd and live buffers; `at` is `len` bytes of a mapping.
    let (put, pread, pwrite) = unsafe {
        let put = libc::pwrite(fd, data.as_ptr().cast(), n, 0);
        let pread = libc::pread(fd, at.cast(), n, 0);
        let pwrite = libc::pwrite(fd, at.cast(), n, 8192);
        (put, pread, pwrite)
    };
    let (pread, pwrite) = (outcome(pread, n), outcome(pwrite, n));
    // SAFETY: a plain close.
    unsafe { libc::close(fd) };
    debug_assert_eq!(put, n as isize);
    let page = 64 << 10;
    assert!(len >= 2 * page);
    // SAFETY: a whole 64 KiB inside the mapping, restored to read/write before anything writes it.
    let (ro, rw) = unsafe {
        let ro = libc::mprotect(at.add(page).cast(), page, libc::PROT_READ);
        let ro = if ro == 0 { "ok".to_owned() } else { errno() };
        let rw = libc::mprotect(at.add(page).cast(), page, libc::PROT_READ | libc::PROT_WRITE);
        (ro, if rw == 0 { "ok".to_owned() } else { errno() })
    };
    // SAFETY: advice on a whole 64 KiB inside the mapping; a driver mapping refuses it.
    let advice = unsafe { libc::madvise(at.add(page).cast(), page, libc::MADV_DONTNEED) };
    let advice = if advice == 0 { "ok".to_owned() } else { errno() };
    format!("process_vm_readv {readv}, pread into {pread}, pwrite from {pwrite}, mprotect RO {ro} then RW {rw}, madvise DONTNEED {advice}")
}
