//! `VICTORY_CRIT_PATH` through the real wait and signal hooks: a blocked wait names its waker.

use std::time::Duration;

use victory_core::critpath::event::{Kind, NO_THREAD, wait_flags};

use super::*;

fn trace_of(path: &std::path::Path) -> victory_core::critpath::file::Trace {
    victory_core::critpath::flush();
    let trace = victory_core::critpath::file::parse(&std::fs::read(path).expect("trace written")).expect("a critpath file");
    let _ = std::fs::remove_file(path);
    trace
}

#[test]
fn a_blocked_wait_records_the_thread_that_woke_it_and_a_fence_publication_is_marked() {
    let path = std::env::temp_dir().join(format!("critpath-hle-{}.bin", std::process::id()));
    // SAFETY: nextest runs each test in its own process; set before the recorder first decides.
    unsafe { std::env::set_var("VICTORY_CRIT_PATH", &path) };
    assert!(victory_core::critpath::on());
    let signaller = victory_core::critpath::thread_id();
    let (plain, fenced, quiet) = (make(Waitable::event(false, false)), make(Waitable::event(false, false)), make(Waitable::event(false, false)));
    let waiter = std::thread::Builder::new()
        .name("crit-waiter".into())
        .spawn(move || {
            assert_eq!(WaitForSingleObject(plain, INFINITE), WAIT_OBJECT_0);
            assert_eq!(WaitForSingleObject(fenced, INFINITE), WAIT_OBJECT_0);
            assert_eq!(WaitForSingleObject(quiet, 5), WAIT_TIMEOUT);
            let both = [quiet, plain];
            // `plain` is signalled again below, so the any-wait takes it.
            assert_eq!(WaitForMultipleObjects(2, both.as_ptr(), 0, 2000), WAIT_OBJECT_0 + 1);
            crate::linux::w32_base::Sleep(3);
        })
        .unwrap();
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(SetEvent(plain), 1);
    std::thread::sleep(Duration::from_millis(30));
    victory_core::critpath::fence_publication(|| SetEvent(fenced));
    std::thread::sleep(Duration::from_millis(60));
    assert_eq!(SetEvent(plain), 1);
    waiter.join().unwrap();
    let trace = trace_of(&path);
    let events = &trace.threads.iter().find(|t| t.name == "crit-waiter").expect("the waiter's ring").events;
    let waits: Vec<_> = events.iter().filter(|e| e.kind() == Some(Kind::Wait)).collect();
    assert_eq!(waits.len(), 4, "{events:?}");
    // 1: woken by this thread, not a fence.
    assert_eq!((waits[0].x, waits[0].flags & wait_flags::FENCE), (signaller, 0));
    assert!(waits[0].c >= waits[0].a && waits[0].c <= waits[0].t, "the signal falls inside the wait");
    assert!(waits[0].t - waits[0].a >= 25_000_000, "it blocked about 30 ms");
    // 2: woken by a fence publication.
    assert_eq!((waits[1].x, waits[1].flags & wait_flags::FENCE), (signaller, wait_flags::FENCE));
    // 3: a timeout names nobody.
    assert_eq!((waits[2].x, waits[2].c, waits[2].flags & wait_flags::TIMEOUT), (NO_THREAD, 0, wait_flags::TIMEOUT));
    assert_eq!(waits[2].e, u64::from(WAIT_TIMEOUT));
    // 4: the any-wait took `plain` and knows who signalled it.
    assert_eq!((waits[3].x, waits[3].flags & wait_flags::MULTI), (signaller, wait_flags::MULTI));
    assert_eq!(events.iter().filter(|e| e.kind() == Some(Kind::Sleep)).count(), 1);
}
