//! G8 (CPU only, no GPU): userfaultfd write-protect in async mode plus
//! PAGEMAP_SCAN on a memfd with two aliased MAP_SHARED views.
//!
//! Prints `G8 ...` lines; asserts only what the design relies on. Skips (passes
//! with a note) when the kernel refuses userfaultfd (unprivileged setting) or
//! lacks the features. `G8_MIB` = populated MiB for the scaling run (default 512,
//! at most 2048: this machine's RAM is shared with the desktop).
#![cfg(target_os = "linux")]

use std::time::Instant;

const PAGE: usize = 4096;
const UFFD_USER_MODE_ONLY: libc::c_long = 1;
const FEAT_WP_ASYNC: u64 = 1 << 15;
const FEAT_WP_UNPOP: u64 = 1 << 13;
const FEAT_WP_HUGETLBFS_SHMEM: u64 = 1 << 12;
const FEAT_PAGEFAULT_FLAG_WP: u64 = 1 << 0;
const REG_WP: u64 = 1 << 1;
const WP_MODE_WP: u64 = 1;
const PM_WRITTEN: u64 = 1 << 1;
const PM_WP_MATCHING: u64 = 1 << 0;
const PM_CHECK_WPASYNC: u64 = 1 << 1;

#[repr(C)]
struct UffdioApi { api: u64, features: u64, ioctls: u64 }
#[repr(C)]
struct UffdioRegister { start: u64, len: u64, mode: u64, ioctls: u64 }
#[repr(C)]
struct UffdioWp { start: u64, len: u64, mode: u64 }
#[repr(C)]
#[derive(Default)]
struct PmScanArg {
    size: u64, flags: u64, start: u64, end: u64, walk_end: u64, vec: u64, vec_len: u64,
    max_pages: u64, category_inverted: u64, category_mask: u64, category_anyof_mask: u64, return_mask: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PageRegion { start: u64, end: u64, categories: u64 }

const fn ioc(dir: u64, ty: u64, nr: u64, size: u64) -> u64 { dir << 30 | size << 16 | ty << 8 | nr }
const UFFDIO_API: u64 = ioc(3, 0xAA, 0x3F, 24);
const UFFDIO_REGISTER: u64 = ioc(3, 0xAA, 0x00, 32);
const UFFDIO_WRITEPROTECT: u64 = ioc(3, 0xAA, 0x06, 24);
const PAGEMAP_SCAN: u64 = ioc(3, b'f' as u64, 16, 96);

struct Uffd(i32);

fn uffd() -> Result<Uffd, String> {
    // SAFETY: plain syscall.
    let fd = unsafe { libc::syscall(libc::SYS_userfaultfd, libc::O_CLOEXEC | libc::O_NONBLOCK | UFFD_USER_MODE_ONLY as i32) };
    if fd < 0 {
        return Err(format!("userfaultfd: {}", std::io::Error::last_os_error()));
    }
    let mut api = UffdioApi { api: 0xAA, features: FEAT_WP_ASYNC | FEAT_WP_UNPOP | FEAT_WP_HUGETLBFS_SHMEM | FEAT_PAGEFAULT_FLAG_WP, ioctls: 0 };
    // SAFETY: valid struct for this ioctl.
    if unsafe { libc::ioctl(fd as i32, UFFDIO_API as _, &mut api) } < 0 {
        return Err(format!("UFFDIO_API (async wp + shmem): {}", std::io::Error::last_os_error()));
    }
    Ok(Uffd(fd as i32))
}

impl Uffd {
    /// Registers and write-protects `len` bytes at `addr`.
    fn arm(&self, addr: *mut u8, len: usize) -> Result<(), String> {
        let mut r = UffdioRegister { start: addr as u64, len: len as u64, mode: REG_WP, ioctls: 0 };
        // SAFETY: a mapping of ours.
        if unsafe { libc::ioctl(self.0, UFFDIO_REGISTER as _, &mut r) } < 0 {
            return Err(format!("UFFDIO_REGISTER wp: {}", std::io::Error::last_os_error()));
        }
        let mut w = UffdioWp { start: addr as u64, len: len as u64, mode: WP_MODE_WP };
        // SAFETY: as above.
        if unsafe { libc::ioctl(self.0, UFFDIO_WRITEPROTECT as _, &mut w) } < 0 {
            return Err(format!("UFFDIO_WRITEPROTECT: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

/// Written pages in `[addr, addr+len)` as merged ranges; re-arms what it returns.
fn scan(addr: *mut u8, len: usize, out: &mut Vec<PageRegion>) -> Result<usize, String> {
    out.resize(4096, PageRegion::default());
    let mut total = 0usize;
    let mut at = addr as u64;
    let end = addr as u64 + len as u64;
    while at < end {
        let mut a = PmScanArg {
            size: 96, flags: PM_WP_MATCHING | PM_CHECK_WPASYNC, start: at, end,
            vec: out.as_mut_ptr() as u64, vec_len: out.len() as u64,
            category_mask: PM_WRITTEN, return_mask: PM_WRITTEN, ..Default::default()
        };
        let pagemap = std::fs::File::open("/proc/self/pagemap").map_err(|e| e.to_string())?;
        use std::os::fd::AsRawFd;
        // SAFETY: valid arg; vec points into `out`.
        let n = unsafe { libc::ioctl(pagemap.as_raw_fd(), PAGEMAP_SCAN as _, &mut a) };
        if n < 0 {
            return Err(format!("PAGEMAP_SCAN: {}", std::io::Error::last_os_error()));
        }
        total += out[..n as usize].iter().map(|r| ((r.end - r.start) as usize) / PAGE).sum::<usize>();
        if n as usize == out.len() && a.walk_end < end { at = a.walk_end; } else { break; }
    }
    Ok(total)
}

fn scan_list(addr: *mut u8, len: usize) -> Result<Vec<usize>, String> {
    let mut out = vec![PageRegion::default(); 4096];
    let mut a = PmScanArg {
        size: 96, flags: PM_WP_MATCHING | PM_CHECK_WPASYNC, start: addr as u64, end: addr as u64 + len as u64,
        vec: out.as_mut_ptr() as u64, vec_len: out.len() as u64,
        category_mask: PM_WRITTEN, return_mask: PM_WRITTEN, ..Default::default()
    };
    let pagemap = std::fs::File::open("/proc/self/pagemap").map_err(|e| e.to_string())?;
    use std::os::fd::AsRawFd;
    // SAFETY: valid arg.
    let n = unsafe { libc::ioctl(pagemap.as_raw_fd(), PAGEMAP_SCAN as _, &mut a) };
    if n < 0 {
        return Err(format!("PAGEMAP_SCAN: {}", std::io::Error::last_os_error()));
    }
    let mut pages = Vec::new();
    for r in &out[..n as usize] {
        for p in (r.start..r.end).step_by(PAGE) { pages.push(((p - addr as u64) as usize) / PAGE); }
    }
    Ok(pages)
}

fn memfd(len: usize) -> i32 {
    // SAFETY: plain syscalls.
    unsafe {
        let fd = libc::memfd_create(c"g8".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0 && libc::ftruncate(fd, len as i64) == 0);
        fd
    }
}

fn map(fd: i32, len: usize) -> *mut u8 {
    // SAFETY: shared mapping of our own memfd.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
    assert!(p != libc::MAP_FAILED);
    p as *mut u8
}

fn fault_count() -> u64 {
    // minor faults of this process
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let rest = &s[s.rfind(')').unwrap() + 2..];
    rest.split(' ').nth(7).unwrap().parse().unwrap() // minflt
}

#[test]
fn g8_async_wp_two_views() {
    let u = match uffd() {
        Ok(u) => u,
        Err(e) => { eprintln!("G8 SKIP {e}"); return; }
    };
    let len = 64 * PAGE;
    let fd = memfd(len);
    let (a, b) = (map(fd, len), map(fd, len));
    // Populate through A so pages exist (WP_UNPOPULATED covers the rest).
    // SAFETY: our mappings.
    unsafe { std::ptr::write_bytes(a, 1, len) };
    if let Err(e) = u.arm(a, len).and_then(|_| u.arm(b, len)) { eprintln!("G8 SKIP {e}"); return; }
    // a clean scan returns nothing (and re-arms)
    match scan_list(a, len) { Ok(_) => {}, Err(e) => { eprintln!("G8 SKIP {e}"); return; } }
    scan_list(b, len).unwrap();
    let f0 = fault_count();
    // SAFETY: inside the mappings.
    unsafe { *a.add(3 * PAGE) = 9; *b.add(10 * PAGE + 7) = 9; *b.add(11 * PAGE) = 9; }
    let (da, db) = (scan_list(a, len).unwrap(), scan_list(b, len).unwrap());
    let faults = fault_count() - f0;
    eprintln!("G8 view A dirty {da:?}, view B dirty {db:?}, minor faults during writes+scans {faults}");
    assert_eq!(da, vec![3], "a write through A shows in A's scan");
    assert_eq!(db, vec![10, 11], "a write through B shows in B's scan");
    // Cross-view: a write through A is NOT in B's scan (per-VMA PTE tracking): the books must OR all views.
    eprintln!("G8 cross-view: A's write seen in B's scan = {}", db.contains(&3));
    // re-armed: a second scan is clean
    assert!(scan_list(a, len).unwrap().is_empty() && scan_list(b, len).unwrap().is_empty());
    // a kernel (DMA-like) write through pwrite() does not set the bit
    // SAFETY: valid fd and buffer.
    unsafe { libc::pwrite(fd, [7u8; 16].as_ptr().cast(), 16, (20 * PAGE) as i64) };
    eprintln!("G8 pwrite (stand-in for GPU/DMA) dirty in A: {:?}", scan_list(a, len).unwrap());
    // SAFETY: unmap what we mapped.
    unsafe { libc::munmap(a.cast(), len); libc::munmap(b.cast(), len); libc::close(fd); }
}

#[test]
fn g8_scan_cost() {
    let u = match uffd() {
        Ok(u) => u,
        Err(e) => { eprintln!("G8 SKIP {e}"); return; }
    };
    let mib: usize = std::env::var("G8_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(512).min(2048);
    let len = mib << 20;
    let fd = memfd(len);
    let a = map(fd, len);
    // SAFETY: our mapping.
    unsafe { for p in (0..len).step_by(PAGE) { *a.add(p) = 1; } }
    if let Err(e) = u.arm(a, len) { eprintln!("G8 SKIP {e}"); return; }
    let mut v = Vec::new();
    if let Err(e) = scan(a, len, &mut v) { eprintln!("G8 SKIP {e}"); return; }
    let t = Instant::now();
    scan(a, len, &mut v).unwrap();
    let clean = t.elapsed();
    {
        let np = (len / PAGE).min(16384);
        let t = Instant::now();
        // SAFETY: inside the mapping.
        unsafe { for i in 0..np { *a.add(i * PAGE + 2) = 3; } }
        let el = t.elapsed();
        eprintln!("G8 first write to {np} armed pages (async wp, kernel-resolved): {el:?} = {:.2} us each", el.as_secs_f64() * 1e6 / np as f64);
        scan(a, len, &mut v).unwrap();
    }
    for dirty_pages in [256usize, 4096, 16384] {
        let step = (len / PAGE) / dirty_pages.min(len / PAGE);
        // SAFETY: inside the mapping.
        unsafe { for i in 0..dirty_pages.min(len / PAGE) { *a.add(i * step * PAGE + 1) = 2; } }
        let t = Instant::now();
        let n = scan(a, len, &mut v).unwrap();
        eprintln!("G8 scan of {mib} MiB populated: {} dirty pages found -> {:?}", n, t.elapsed());
        assert!(n >= dirty_pages.min(len / PAGE) * 99 / 100);
    }
    eprintln!("G8 scan of {mib} MiB populated, nothing dirty: {clean:?} ({:.2} ms/GiB)", clean.as_secs_f64() * 1000.0 * 1024.0 / mib as f64);
    // SAFETY: unmap what we mapped.
    unsafe { libc::munmap(a.cast(), len); libc::close(fd); }
}

/// The fallback: mprotect(PROT_READ) + SIGSEGV handler marking the page and reopening it. Cost per first write.
#[test]
fn g8_mprotect_fallback_cost() {
    use std::sync::atomic::{AtomicUsize, Ordering::*};
    static BASE: AtomicUsize = AtomicUsize::new(0);
    static HITS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn handler(_: i32, info: *mut libc::siginfo_t, _: *mut libc::c_void) {
        // SAFETY: si_addr of a SIGSEGV; mprotect is async-signal-safe.
        unsafe {
            let a = (*info).si_addr() as usize & !(PAGE - 1);
            libc::mprotect(a as *mut _, PAGE, libc::PROT_READ | libc::PROT_WRITE);
        }
        HITS.fetch_add(1, Relaxed);
    }
    let pages = 4096usize;
    let len = pages * PAGE;
    let fd = memfd(len);
    let a = map(fd, len);
    BASE.store(a as usize, Relaxed);
    // SAFETY: install a SEGV handler for the test, restore after.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handler as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_NODEFER;
        let mut old: libc::sigaction = std::mem::zeroed();
        libc::sigaction(libc::SIGSEGV, &sa, &mut old);
        std::ptr::write_bytes(a, 1, len);
        let t = Instant::now();
        libc::mprotect(a.cast(), len, libc::PROT_READ);
        let arm = t.elapsed();
        let t = Instant::now();
        for p in 0..pages { *a.add(p * PAGE) = 2; }
        let el = t.elapsed();
        eprintln!("G8 mprotect fallback: arm {pages} pages {arm:?}; {} first-write faults {el:?} = {:.2} us each", HITS.load(Relaxed), el.as_secs_f64() * 1e6 / pages as f64);
        assert_eq!(HITS.load(Relaxed), pages);
        libc::sigaction(libc::SIGSEGV, &old, std::ptr::null_mut());
        libc::munmap(a.cast(), len);
        libc::close(fd);
    }
}
