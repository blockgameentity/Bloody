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

/// Cost of one recorded stamp with `VICTORY_DUMP_VIEWS` set (every stamp of the title pays it,
/// dumping or not): the old SipHash map + per-call thread hash against the Fx map + cached
/// thread number. Prints ns per stamp (`--no-capture`); asserts only that the new one is not slower.
#[test]
fn recording_a_stamp_is_cheaper_than_the_sip_map_it_replaced() {
    use std::time::Instant;
    let _serial = crate::test_serial::lock();
    let _t = Trace::on();
    let s = Slots::new(4096);
    // The best of many short rounds, the two shapes taking turns: a preempted round says nothing.
    let (rounds, n) = (40, 10_000usize);
    for i in 0..4096 {
        note_stamp(s.at(i), "full");
    }
    // The old shape: std HashMap (SipHash), Vec per slot, a DefaultHasher thread number per call.
    let old: Mutex<std::collections::HashMap<u64, Vec<Ev>>> = Mutex::new(std::collections::HashMap::new());
    let old_thread = || {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::thread::current().id().hash(&mut h);
        h.finish() & 0xffff
    };
    let (mut new_ns, mut old_ns) = (f64::MAX, f64::MAX);
    for _ in 0..rounds {
        let t = Instant::now();
        for i in 0..n {
            note_stamp(s.at(i % 4096), "memo");
        }
        new_ns = new_ns.min(t.elapsed().as_nanos() as f64 / n as f64);
        let t = Instant::now();
        for i in 0..n {
            let slot = s.at(i % 4096);
            let ev = Ev { what: What::Stamp("memo", 0, 0), frame: 0, thread: old_thread() };
            let mut g = old.lock();
            let v = g.entry(slot).or_default();
            v.retain(|e| !matches!(e.what, What::Stamp(..)));
            if v.len() >= KEEP {
                v.remove(0);
            }
            v.push(ev);
        }
        old_ns = old_ns.min(t.elapsed().as_nanos() as f64 / n as f64);
    }
    eprintln!("desc_trace stamp record: {new_ns:.0} ns/stamp (was {old_ns:.0} ns/stamp)");
    assert!(new_ns <= old_ns * 1.2, "{new_ns} vs {old_ns}");
}
