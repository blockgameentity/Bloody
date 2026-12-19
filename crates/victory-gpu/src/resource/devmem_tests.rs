//! The service thread must never wait for a lock the faulting thread holds.

use super::*;

#[test]
fn a_retract_asked_not_to_wait_is_deferred_behind_a_reader_and_applied_on_its_release() {
    let _serial = crate::test_serial::lock();
    // An address no other test uses.
    let (va, len) = (0x7a00_0000_0000u64, 1u64 << 16);
    devmem_publish(va, len, 1, 0x1000_0000, 0);
    assert!(IMPORTS.read().get_key_value(&va).is_some());

    // The faulting thread: inside our own code with the table read-locked.
    let reader = IMPORTS.read();
    assert!(crate::held::any());
    let service = std::thread::spawn(move || {
        // `may_wait == false`: returns at once although a reader holds the lock.
        devmem_retract(va, len, false);
    });
    service.join().unwrap(); // a waiting service would hang here: the test is the join
    assert_eq!(devmem_deferred(), 1);
    assert!(reader.get_key_value(&va).is_some(), "the reader still sees the window it started with");
    drop(reader); // the last release applies the change
    assert_eq!(devmem_deferred(), 0);
    assert!(IMPORTS.read().get_key_value(&va).is_none());
}

#[test]
fn a_retract_that_may_wait_applies_at_once() {
    let _serial = crate::test_serial::lock();
    let (va, len) = (0x7a10_0000_0000u64, 1u64 << 16);
    devmem_publish(va, len, 1, 0x2000_0000, 0);
    devmem_retract(va, len, true);
    assert!(IMPORTS.read().get_key_value(&va).is_none());
}

/// A shadow's demotion holds its gate while it retracts the window. A reader of the table that is parked
/// on that gate (a faulting thread holding the table) never leaves, and a plain `write()` would wait for it
/// for good (and hold every new reader back meanwhile): the bounded retract gives up, defers, and the
/// reader's release applies it.
#[test]
fn a_retract_with_a_limit_defers_behind_a_reader_that_never_leaves_and_the_release_applies_it() {
    let _serial = crate::test_serial::lock();
    let (va, len) = (0x7a20_0000_0000u64, 1u64 << 16);
    devmem_publish(va, len, 1, 0x3000_0000, 0);
    let reader = IMPORTS.read();
    let began = std::time::Instant::now();
    let done = std::thread::spawn(move || devmem_retract_for(va, len, std::time::Duration::from_millis(30))).join().unwrap();
    assert!(!done, "the reader holds the table: the retract is deferred");
    assert!(began.elapsed() < std::time::Duration::from_secs(5));
    assert_eq!(devmem_deferred(), 1);
    drop(reader);
    assert_eq!(devmem_deferred(), 0);
    assert!(IMPORTS.read().get_key_value(&va).is_none());
}

#[test]
fn a_retract_with_a_limit_applies_at_once_when_the_table_is_free() {
    let _serial = crate::test_serial::lock();
    let (va, len) = (0x7a30_0000_0000u64, 1u64 << 16);
    devmem_publish(va, len, 1, 0x4000_0000, 0);
    assert!(devmem_retract_for(va, len, std::time::Duration::from_millis(30)));
    assert!(IMPORTS.read().get_key_value(&va).is_none());
}
