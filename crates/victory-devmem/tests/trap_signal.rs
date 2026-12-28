//! A real SIGSEGV on a PROT_NONE page: handler -> `Trap::on_fault` parks the
//! faulting thread -> service thread "reads back" and reopens the page -> the
//! access is retried and sees the bytes. Also: a fault on an unwatched page is
//! not swallowed (the handler reports it passed).
#![cfg(target_os = "linux")]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};

use victory_devmem::park::Trap;

static TRAP: OnceLock<Trap> = OnceLock::new();
static PASSED: AtomicU64 = AtomicU64::new(0);
const PAGE: usize = 4096;

extern "C" fn handler(_: i32, info: *mut libc::siginfo_t, _: *mut libc::c_void) {
    // SAFETY: si_addr of a SIGSEGV.
    let addr = unsafe { (*info).si_addr() } as u64;
    if TRAP.get().is_some_and(|t| t.on_fault(addr)) {
        return;
    }
    PASSED.fetch_add(1, Relaxed);
    // Not ours: open it so the test continues instead of looping.
    // SAFETY: async-signal-safe.
    unsafe { libc::mprotect((addr & !(PAGE as u64 - 1)) as *mut _, PAGE, libc::PROT_READ | libc::PROT_WRITE) };
}

#[test]
fn a_protected_page_is_served_from_a_service_thread_and_the_access_retries() {
    TRAP.set(Trap::new().unwrap()).ok();
    // SAFETY: test-owned mapping and handler.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handler as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_NODEFER;
        libc::sigaction(libc::SIGSEGV, &sa, std::ptr::null_mut());
        let p = libc::mmap(std::ptr::null_mut(), 4 * PAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) as *mut u8;
        assert!(p as isize != -1);
        let base = p as u64;
        // page 1 lives "in VRAM": protected; its bytes are held by the service side
        let vram = vec![0xABu8; PAGE];
        TRAP.get().unwrap().protected(base + PAGE as u64);
        libc::mprotect(p.add(PAGE).cast(), PAGE, libc::PROT_NONE);
        let svc = std::thread::spawn(move || {
            let t = TRAP.get().unwrap();
            t.serve_once(true, |addr, _| {
                let page = addr & !(PAGE as u64 - 1);
                libc::mprotect(page as *mut _, PAGE, libc::PROT_READ | libc::PROT_WRITE);
                std::ptr::copy_nonoverlapping(vram.as_ptr(), page as *mut u8, PAGE); // the readback
                t.unprotected(page);
                true
            });
        });
        // the "title" reads the protected page: faults, parks, resumes, sees the bytes
        let seen = std::ptr::read_volatile(p.add(PAGE + 17));
        svc.join().unwrap();
        assert_eq!(seen, 0xAB);
        assert_eq!(TRAP.get().unwrap().counts(), (1, 0));
        // an unwatched protected page is a real fault the handler could not serve
        libc::mprotect(p.add(2 * PAGE).cast(), PAGE, libc::PROT_NONE);
        std::ptr::write_volatile(p.add(2 * PAGE), 1);
        assert_eq!(PASSED.load(Relaxed), 1);
        libc::munmap(p.cast(), 4 * PAGE);
    }
}
