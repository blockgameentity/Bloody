use super::*;
use crate::probe_spec::DEFAULT_WATCH_HITS as DEFAULT_HITS;

#[test]
fn parses_watch_specs() {
    let s = |base, deref, off, len, hits| {
        Some(Spec {
            base,
            deref,
            off,
            len,
            hits,
        })
    };
    assert_eq!(
        parse_spec("*+0x98448a8+8"),
        s(Base::Rva(0x98448a8), true, 8, 8, DEFAULT_HITS)
    );
    assert_eq!(
        parse_spec("+0x98448a8:8:3"),
        s(Base::Rva(0x98448a8), false, 0, 8, 3)
    );
    assert_eq!(
        parse_spec("0x1498448a8+0x10:4"),
        s(Base::Va(0x1498448a8), false, 0x10, 4, DEFAULT_HITS)
    );
    assert_eq!(
        parse_spec("*0x7f00:2::"),
        s(Base::Va(0x7f00), true, 0, 2, DEFAULT_HITS)
    );
    assert_eq!(parse_spec("+0x10:3"), None);
    assert_eq!(parse_spec("nothex"), None);
}

#[test]
fn resolves_and_aligns() {
    let spec = Spec {
        base: Base::Rva(0x10),
        deref: false,
        off: 0x7f0003,
        len: 8,
        hits: 1,
    };
    assert_eq!(
        resolve(&spec, 0x1_4000_0000),
        Some(0x1_4000_0000 + 0x7f0010)
    );
}

static TARGET: AtomicU64 = AtomicU64::new(0);

extern "C" fn on_sigtrap(_: i32, info: *mut libc::siginfo_t, raw: *mut libc::c_void) {
    // SAFETY: the kernel passes a valid siginfo and ucontext.
    let (si, uc) = unsafe { (&*info, &*(raw as *const libc::ucontext_t)) };
    if !on_trap(si, uc) {
        // SAFETY: a trap that is not ours; nothing else in this test raises one.
        unsafe { libc::abort() };
    }
}

/// The real path: a breakpoint armed on this process, a store from this
/// thread and from one created after arming (`inherit`), each taken by
/// [`on_trap`] with the value it wrote. Skips where the kernel refuses
/// breakpoints (containers, `perf_event_paranoid` 3).
#[test]
fn a_watched_write_traps_the_writer_and_threads_made_later() {
    // SAFETY: installs a SIGTRAP handler for this test process (nextest runs each test alone).
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigtrap as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        libc::sigaction(libc::SIGTRAP, &action, std::ptr::null_mut());
    }
    WATCHES[0].max_hits.store(5, Ordering::Relaxed);
    WATCH_COUNT.store(1, Ordering::Release);
    arm(0, TARGET.as_ptr() as u64, 8);
    if FDS[0][0].load(Ordering::Acquire) < 0 {
        eprintln!("skipped: perf_event_open refused a hardware breakpoint here");
        return;
    }
    TARGET.store(0x1234, Ordering::Relaxed);
    assert_eq!(WATCHES[0].hits.load(Ordering::Relaxed), 1);
    assert_eq!(WATCHES[0].last.load(Ordering::Relaxed), 0x1234);
    std::thread::spawn(|| TARGET.store(0x5678, Ordering::Relaxed))
        .join()
        .unwrap();
    assert_eq!(WATCHES[0].hits.load(Ordering::Relaxed), 2);
    assert_eq!(WATCHES[0].last.load(Ordering::Relaxed), 0x5678);
    // A read is not a write.
    assert_eq!(TARGET.load(Ordering::Relaxed), 0x5678);
    assert_eq!(WATCHES[0].hits.load(Ordering::Relaxed), 2);
}
