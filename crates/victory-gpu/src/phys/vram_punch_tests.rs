use super::*;

const K: u64 = 1 << 20;

type Setup = (Mutex<Ledger>, RwLock<()>, Mutex<()>, AtomicBool);

fn setup() -> Setup {
    (Mutex::new(Ledger::default()), RwLock::new(()), Mutex::new(()), AtomicBool::new(false))
}

fn go(s: &Setup) -> Vec<(u64, u64)> {
    let mut got = Vec::new();
    run(&s.0, &s.1, &s.2, &s.3, &mut |o, l| {
        got.push((o, l));
        true
    });
    got
}

fn armed(s: &Setup, off: u64, len: u64) {
    let mut l = s.0.lock();
    l.snapshotted(off, len);
    l.noted(off, len);
    l.rearmed();
}

#[test]
fn a_rearmed_snapshot_is_punched_once() {
    let s = setup();
    s.0.lock().snapshotted(K, 2 * K);
    assert!(go(&s).is_empty(), "readable: nothing yet");
    s.0.lock().noted(K, 2 * K);
    assert!(go(&s).is_empty(), "noted, not re-armed: nothing");
    s.0.lock().rearmed();
    assert_eq!(go(&s), vec![(K, 2 * K)]);
    assert!(go(&s).is_empty(), "dealt with");
}

#[test]
fn a_fault_during_rearm_keeps_its_pages() {
    // Alias B snapshots the same bytes after A was re-armed but before the punch: B is Readable.
    let s = setup();
    armed(&s, 0, 4 * K);
    s.0.lock().snapshotted(K, K);
    assert_eq!(go(&s), vec![(0, K), (2 * K, 2 * K)], "B's range is left alone");
    // B is re-armed later and punched with its own entry.
    {
        let mut l = s.0.lock();
        l.noted(K, K);
        l.rearmed();
    }
    assert_eq!(go(&s), vec![(K, K)]);
}

#[test]
fn an_in_flight_twin_blocks_the_punch() {
    let s = setup();
    s.0.lock().snapshotted(0, 2 * K);
    s.0.lock().snapshotted(0, 2 * K);
    s.0.lock().noted(0, 2 * K); // first noted, second still in flight
    s.0.lock().rearmed();
    assert!(go(&s).is_empty(), "the in-flight twin covers it");
}

#[test]
fn a_backing_write_in_flight_skips_the_punch() {
    let s = setup();
    armed(&s, 0, K);
    let writer = s.1.read(); // DirectStorage is writing / has not told us yet
    assert!(go(&s).is_empty());
    assert!(s.0.lock().has_rearmed(), "kept for the next tick");
    drop(writer);
    assert_eq!(go(&s), vec![(0, K)]);
}

#[test]
fn a_busy_gate_or_a_demotion_punches_nothing() {
    let s = setup();
    armed(&s, 0, K);
    let g = s.2.lock(); // a snapshot / upload / demotion holds the gate
    assert!(go(&s).is_empty());
    drop(g);
    s.3.store(true, SeqCst); // demoted meanwhile: the readback owns the bytes
    assert!(go(&s).is_empty());
    s.3.store(false, SeqCst);
    assert_eq!(go(&s), vec![(0, K)]);
}

#[test]
fn partial_pages_are_never_punched() {
    let mut l = Ledger::default();
    l.snapshotted(100, 3 * PAGE);
    l.noted(100, 3 * PAGE);
    l.rearmed();
    assert_eq!(l.punchable(), vec![(PAGE, 2 * PAGE)]);
}

#[cfg(unix)]
#[test]
fn the_punch_frees_the_memfd_pages_and_keeps_the_rest() {
    // SAFETY: a fresh memfd of our own.
    let fd = unsafe { libc::memfd_create(c"punch-test".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    let data = vec![9u8; (4 * K) as usize];
    // SAFETY: writing into our own memfd.
    assert_eq!(unsafe { libc::pwrite(fd, data.as_ptr().cast(), data.len(), 0) }, data.len() as isize);
    assert!(crate::phys::os::punch(fd, K, 2 * K));
    let mut b = [1u8; 4];
    for (at, want) in [(0, 9u8), (K, 0), (3 * K - 4, 0), (3 * K, 9)] {
        // SAFETY: reading our own memfd.
        assert_eq!(unsafe { libc::pread(fd, b.as_mut_ptr().cast(), 4, at as i64) }, 4);
        assert_eq!(b, [want; 4], "at {at:#x}");
    }
    // SAFETY: our descriptor.
    unsafe { libc::close(fd) };
}
