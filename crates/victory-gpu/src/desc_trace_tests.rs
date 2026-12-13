//! `desc_trace` (what wrote a slot), and a model of the b16 question: a slot stamped for one view
//! and then re-created or overwritten as another must never be answered from the first one's memo.

use super::*;
use crate::descriptor::View;

struct Slots(Vec<[u64; 4]>);

impl Slots {
    fn new(n: usize) -> Self {
        Slots(vec![[0u64; 4]; n + 1])
    }
    fn at(&self, i: usize) -> u64 {
        ((self.0.as_ptr() as u64 + 31) & !31) + i as u64 * 32
    }
}

fn copy(from: u64, to: u64) {
    // SAFETY: two 32-byte slots.
    unsafe { std::ptr::copy(from as *const u8, to as *mut u8, 32) };
}

struct Trace;
impl Trace {
    fn on() -> Self {
        TEST_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        *SLOTS.lock() = None;
        Trace
    }
}
impl Drop for Trace {
    fn drop(&mut self) {
        TEST_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        *SLOTS.lock() = None;
    }
}

#[test]
fn a_slot_keeps_its_last_writes_and_the_copy_source() {
    let _serial = crate::test_serial::lock();
    let _t = Trace::on();
    let s = Slots::new(3);
    note_create(s.at(0), "srv", [7, 1]);
    note_copy(s.at(1), s.at(0), 1, 32);
    let evs = events(s.at(1));
    assert_eq!(evs.len(), 1);
    assert_eq!(evs[0].what, What::Copy(s.at(0)));
    // Only the newest KEEP writes, and one stamp entry.
    for n in 0..10u32 {
        note_create(s.at(2), "srv", [n, 1]);
    }
    note_stamp(s.at(2), "full");
    note_stamp(s.at(2), "memo");
    let evs = events(s.at(2));
    assert_eq!(evs.len(), KEEP);
    assert_eq!(evs.iter().filter(|e| matches!(e.what, What::Stamp(..))).count(), 1);
    assert!(matches!(evs.last().expect("an event").what, What::Stamp("memo", ..)));
}

#[test]
fn describe_names_the_record_and_the_history() {
    let _serial = crate::test_serial::lock();
    let _t = Trace::on();
    let s = Slots::new(2);
    crate::descriptor::test_record(s.at(0), View::Shader(0x7777_0000, None));
    note_create(s.at(0), "srv", [1, 1]);
    copy(s.at(0), s.at(1));
    note_copy(s.at(1), s.at(0), 1, 32);
    let text = describe(s.at(1));
    assert!(text.contains("record entry"), "{text}");
    assert!(text.contains("history: f"), "{text}");
    assert!(text.contains("copy from"), "{text}");
    assert!(text.contains(&format!("src {:#x}: ", s.at(0))), "{text}");
    crate::descriptor::forget(0x7777_0000);
}
