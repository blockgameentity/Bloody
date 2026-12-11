//! The Windows trap end to end, no GPU: a thread touches a protected 64 KiB granule, the real vectored
//! handler (`report_crashes`) asks `devtrap`, the hook (`Trap::on_fault`) parks the thread in
//! `WaitOnAddress` while a service thread brings the bytes home, the access retries and completes.
#![cfg(windows)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

use victory_devmem::GRANULE;
use victory_devmem::park::Trap;
use victory_devmem::winmem::{self, Backing};

static TRAP: OnceLock<Trap> = OnceLock::new();
static ASKED: AtomicU64 = AtomicU64::new(0);

fn hook(addr: u64) -> bool {
    ASKED.fetch_add(1, Relaxed);
    TRAP.get().is_some_and(|t| t.on_fault(addr))
}

fn install() -> &'static Trap {
    TRAP.get_or_init(|| Trap::new().unwrap());
    victory_windows::report_crashes();
    victory_windows::devtrap::set(hook);
    TRAP.get().unwrap()
}

/// One test body at a time: the trap, hook and counters are process-wide.
static ONE_AT_A_TIME: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[test]
fn a_noaccess_granule_is_served_from_a_service_thread_and_the_touch_retries() {
    let _g = ONE_AT_A_TIME.lock();
    let trap = install();
    let before = trap.counts().0;
    let base = winmem::alloc_write_watch(GRANULE).unwrap(); // any committed private memory will do
    winmem::protect_none(&[(base, GRANULE)]).unwrap();
    trap.protected(base);
    let service = std::thread::spawn(move || {
        let n = trap.serve_once(true, |addr, _| {
            assert_eq!(addr, base + 17);
            std::thread::sleep(Duration::from_millis(60)); // "the readback": the faulting thread must wait for it
            winmem::unprotect(&[(base, GRANULE)]).unwrap();
            unsafe { std::ptr::write_bytes(base as *mut u8, 0xAB, GRANULE as usize) };
            trap.unprotected(base);
            true
        });
        assert_eq!(n, 1);
    });
    let toucher = std::thread::spawn(move || {
        let t = Instant::now();
        // SAFETY: faults, parks, and is retried once the service made the page readable.
        let v = unsafe { std::ptr::read_volatile((base + 17) as *const u8) };
        (v, t.elapsed())
    });
    let (seen, waited) = toucher.join().unwrap();
    service.join().unwrap();
    assert_eq!(seen, 0xAB, "the access completed with the brought-home bytes");
    assert!(waited >= Duration::from_millis(50), "parked for the service, not spun: {waited:?}");
    assert_eq!(trap.counts().0 - before, 1, "one fault");
    // A write through the same path (store to a fresh NOACCESS granule) also retries and lands.
    winmem::protect_none(&[(base, GRANULE)]).unwrap();
    trap.protected(base);
    let service = std::thread::spawn(move || {
        trap.serve_once(true, |_, _| {
            winmem::unprotect(&[(base, GRANULE)]).unwrap();
            trap.unprotected(base);
            true
        })
    });
    std::thread::spawn(move || unsafe { std::ptr::write_volatile((base + 4096) as *mut u8, 7) }).join().unwrap();
    service.join().unwrap();
    assert_eq!(unsafe { *((base + 4096) as *const u8) }, 7);
    assert_eq!(trap.counts().0 - before, 2);
    winmem::free(base);
}

#[test]
fn a_released_granule_faults_into_the_trap_and_is_restored_with_its_bytes() {
    let _g = ONE_AT_A_TIME.lock();
    let trap = install();
    let mem: &'static Backing = Box::leak(Box::new(Backing::new(4, 2).unwrap())); // view 0 = title's, 1 = side
    let (title, side) = (mem.view(0), mem.view(1));
    unsafe { std::ptr::write_bytes((title + GRANULE) as *mut u8, 0x5C, GRANULE as usize) };
    let kept = unsafe { std::slice::from_raw_parts((side + GRANULE) as *const u8, GRANULE as usize) }.to_vec(); // "VRAM"
    let committed = winmem::committed_bytes(title, 4 * GRANULE);
    assert_eq!(committed, 4 * GRANULE);
    mem.release(1).unwrap();
    assert_eq!(winmem::committed_bytes(title, 4 * GRANULE), committed - GRANULE, "the granule's pages are gone");
    trap.protected(title + GRANULE);
    let service = std::thread::spawn(move || {
        trap.serve_once(true, |addr, _| {
            assert_eq!(addr, title + GRANULE + 5);
            mem.restore(1, true).unwrap(); // fresh zero pages, title view guarded
            unsafe { std::ptr::copy_nonoverlapping(kept.as_ptr(), (side + GRANULE) as *mut u8, kept.len()) };
            winmem::unprotect(&[(title + GRANULE, GRANULE)]).unwrap();
            trap.unprotected(title + GRANULE);
            true
        })
    });
    let seen = std::thread::spawn(move || unsafe { std::ptr::read_volatile((title + GRANULE + 5) as *const u8) }).join().unwrap();
    service.join().unwrap();
    assert_eq!(seen, 0x5C);
    assert_eq!(winmem::committed_bytes(title, 4 * GRANULE), committed);
}
