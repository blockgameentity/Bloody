//! `fence.rs`'s tests.

use super::*;
    use crate::object::slot;


    /// A null event blocks until the value is reached, however long that
    /// takes, by a signal from another thread or by a write at the fence's
    /// address; it neither fails nor gives up.
    #[test]
    fn a_null_event_blocks_until_the_value_is_reached() {
        let _serial = crate::test_serial::lock();
        type Wait = extern "win64" fn(This, u64, *mut c_void) -> HRESULT;
        type Signal = extern "win64" fn(This, u64) -> HRESULT;
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let wait = slot::<Wait>(f, 0x48);
        let address = f as usize;
        let late = std::time::Duration::from_millis(400);

        let signaller = std::thread::spawn(move || {
            std::thread::sleep(late);
            let f = address as This;
            slot::<Signal>(f, 0x50)(f, 3)
        });
        let start = std::time::Instant::now();
        assert_eq!(wait(f, 3, std::ptr::null_mut()), S_OK);
        assert!(start.elapsed() >= late, "returned before the signal");
        assert_eq!(completed(f), 3);
        assert_eq!(signaller.join().unwrap(), S_OK);

        // A list's bottom-of-pipe write at the fence's GPU address.
        let at = slot::<extern "win64" fn(This) -> u64>(f, 0x60)(f) as usize;
        let writer = std::thread::spawn(move || {
            std::thread::sleep(late);
            crate::queue::Written::Value(7).write(at as *mut u8, 8);
        });
        let start = std::time::Instant::now();
        assert_eq!(wait(f, 7, std::ptr::null_mut()), S_OK);
        assert!(start.elapsed() >= late, "returned before the write");
        assert_eq!(completed(f), 7);
        writer.join().unwrap();
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        let _serial = crate::test_serial::lock();
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "win64" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "win64" fn(This) -> u32;
        type Release = extern "win64" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }


#[test]
fn a_blocking_fence_wait_wakes_in_microseconds_and_not_in_a_poll_tick() {
    let _serial = crate::test_serial::lock();
    use std::time::{Duration, Instant};
    // SAFETY: nextest runs each test in its own process; set before the switch is first read.
    unsafe { std::env::set_var("VICTORY_WAIT_WAKE", "1") };
    let mut f = std::ptr::null();
    assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
    let addr = f as usize;
    // What a wake costs here: a plain condvar, measured in the same rounds. On a loaded machine the
    // scheduler alone takes hundreds of microseconds; a poll tick comes on top of that.
    static PLAIN: (parking_lot::Mutex<u64>, parking_lot::Condvar) = (parking_lot::Mutex::new(0), parking_lot::Condvar::new());
    let wake = |wait: Box<dyn FnOnce() + Send>, signal: &dyn Fn()| {
        let waiter = std::thread::spawn(move || {
            wait();
            Instant::now()
        });
        std::thread::sleep(Duration::from_micros(300));
        let at = Instant::now();
        signal();
        waiter.join().unwrap().saturating_duration_since(at)
    };
    let (mut lat, mut plain) = (Vec::new(), Vec::new());
    for round in 1..=500u64 {
        lat.push(wake(
            Box::new(move || {
                let f = addr as This;
                let wait = slot::<extern "win64" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
                wait(f, round, std::ptr::null_mut());
            }),
            &|| set(f, round),
        ));
        plain.push(wake(
            Box::new(move || {
                let mut value = PLAIN.0.lock();
                while *value < round {
                    PLAIN.1.wait(&mut value);
                }
            }),
            &|| {
                *PLAIN.0.lock() = round;
                PLAIN.1.notify_all();
            },
        ));
    }
    // The fastest tenth: a poll tick delays every wake, a busy scheduler only some of them.
    let low = |mut v: Vec<Duration>| {
        v.sort();
        v[v.len() / 10]
    };
    let (fence, plain) = (low(lat), low(plain));
    assert!(fence < plain + Duration::from_micros(150), "10th percentile wake {fence:?}, a plain condvar's {plain:?}");
}

/// `SetEventOnCompletion` counts the events it must wait for (value not reached) apart from the
/// ones it can set at once, and the wait of the first is measured when the fence reaches them:
/// how a run tells whether the title waits on its own fences (`fence.*` in `counters-*.json`).
#[test]
fn title_event_waits_are_counted_and_timed() {
    let _serial = crate::test_serial::lock();
    let get = |name: &str| counts().iter().find(|(n, _)| *n == name).map(|(_, v)| *v).unwrap();
    let names = ["event_ready", "event_pending", "event_told", "event_wait_us"];
    let before = names.map(get);
    let mut f = std::ptr::null();
    assert_eq!(create(std::ptr::null(), 2, 0, &FENCE_IIDS[0], &mut f), S_OK);
    let register = slot::<extern "win64" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
    // Already reached: set at once, nothing to wait for.
    assert_eq!(register(f, 2, 0x10 as *mut c_void), S_OK);
    // Not reached: parked until the fence moves.
    assert_eq!(register(f, 5, 0x20 as *mut c_void), S_OK);
    assert_eq!(register(f, 7, 0x30 as *mut c_void), S_OK);
    std::thread::sleep(std::time::Duration::from_millis(5));
    set(f, 5);
    let after = names.map(get);
    assert_eq!(after[0] - before[0], 1);
    assert_eq!(after[1] - before[1], 2);
    assert_eq!(after[2] - before[2], 1, "only the value-5 waiter was reached");
    assert!(after[3] - before[3] >= 5_000, "its wait is timed from the registration");
    assert!(get("event_wait_max_us") >= 5_000);
}

#[test]
fn value_if_live_and_set_if_live_track_liveness_via_value_addr() {
    let _serial = crate::test_serial::lock();
    let mut f = std::ptr::null();
    assert_eq!(create(std::ptr::null(), 4, 0, &FENCE_IIDS[0], &mut f), S_OK);
    let ptr = f as usize;
    assert_eq!(value_if_live(ptr), Some(4));
    assert!(set_if_live(ptr, 2), "never moves value backwards");
    assert_eq!(value_if_live(ptr), Some(4));
    assert!(set_if_live(ptr, 9));
    assert_eq!(value_if_live(ptr), Some(9));
    assert_eq!(slot::<extern "win64" fn(This) -> u32>(f, 0x10)(f), 0);
    assert_eq!(value_if_live(ptr), None);
    assert!(!set_if_live(ptr, 12));
}

#[test]
fn concurrent_event_registration_and_set_never_lose_a_wakeup() {
    let _serial = crate::test_serial::lock();
    static FIRED: AtomicU64 = AtomicU64::new(0);
    static SEEN_SUM: AtomicU64 = AtomicU64::new(0);
    fn record_event(ev: usize) {
        FIRED.fetch_add(1, Ordering::Relaxed);
        SEEN_SUM.fetch_add(ev as u64, Ordering::Relaxed);
    }
    // `EVENT_SETTER` is process-global; tests in this crate run in separate nextest processes.
    use_event_setter(record_event);
    FIRED.store(0, Ordering::Relaxed);
    SEEN_SUM.store(0, Ordering::Relaxed);

    let mut f = std::ptr::null();
    assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
    let f_addr = f as usize;
    let total = 200u64;
    let expected_sum: u64 = (1..=total).sum();
    let register = std::thread::spawn(move || {
        let f = f_addr as This;
        let reg = slot::<extern "win64" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        for v in 1..=total {
            assert_eq!(reg(f, v, v as *mut c_void), S_OK);
        }
    });
    let signaller = std::thread::spawn(move || {
        let f = f_addr as This;
        for v in 1..=total {
            set(f, v);
        }
    });
    register.join().unwrap();
    signaller.join().unwrap();
    set(f, total);
    assert_eq!(FIRED.load(Ordering::Relaxed), total);
    assert_eq!(SEEN_SUM.load(Ordering::Relaxed), expected_sum);
    assert_eq!(fence(f).waiter_count.load(Ordering::Relaxed), 0);
    assert_eq!(slot::<extern "win64" fn(This) -> u32>(f, 0x10)(f), 0);
}

#[test]
fn concurrent_written_and_blocking_null_event_never_miss_a_wakeup() {
    let _serial = crate::test_serial::lock();
    let mut f = std::ptr::null();
    assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
    let f_addr = f as usize;
    let at = slot::<extern "win64" fn(This) -> u64>(f, 0x60)(f) as usize;
    for round in 1..=50u64 {
        let waiter = std::thread::spawn(move || {
            let f = f_addr as This;
            let wait = slot::<extern "win64" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
            assert_eq!(wait(f, round, std::ptr::null_mut()), S_OK);
        });
        std::thread::yield_now();
        crate::queue::Written::Value(round).write(at as *mut u8, 8);
        waiter.join().unwrap();
        assert!(completed(f) >= round);
    }
    assert_eq!(slot::<extern "win64" fn(This) -> u32>(f, 0x10)(f), 0);
}
