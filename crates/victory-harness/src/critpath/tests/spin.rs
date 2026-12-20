//! The title's `Sleep(0)` value waits (`Kind::Spin`) and the writes of ours they wait for (`Kind::ValueWrite`).

use victory_core::critpath::event::{Event, Kind, value_flags};

use super::super::spins::{SpinWho, reached};
use super::{B, MS, charged, total};
use crate::critpath::walk::Cat;

const SITE: u32 = 0x04fb_0c27;
const ADDR: u64 = 0x7f00_1000;

impl B {
    /// A `Sleep(0)` run of `tid` over `[begin, end]` ns on the counter `addr`, waiting for `target`.
    fn spin_ns(mut self, tid: u16, begin: u64, end: u64, addr: u64, target: u64, calls: u64) -> B {
        let mut e = Event::new(Kind::Spin, end);
        (e.a, e.b, e.c, e.d, e.x) = (begin, addr, target, calls, SITE);
        self.push(tid, e);
        self
    }

    fn spin(self, tid: u16, begin: u64, end: u64, target: u64, calls: u64) -> B {
        self.spin_ns(tid, begin * MS, end * MS, ADDR, target, calls)
    }

    /// A write of ours to `addr` at `at` ms: `gpu` = from a fence publication.
    fn write(mut self, tid: u16, at: u64, value: u64, gpu: bool) -> B {
        let mut e = Event::new(Kind::ValueWrite, at * MS);
        (e.a, e.b, e.c) = (ADDR, value, 8);
        e.flags = value_flags::FENCE | if gpu { value_flags::GPU } else { 0 };
        self.push(tid, e);
        self
    }
}

#[test]
fn the_title_test_is_bit_55_of_counter_minus_target() {
    assert!(reached(5, 5) && reached(6, 5) && !reached(4, 5));
    // A counter that wrapped past the target still reaches it (the test is on the difference).
    assert!(reached(3, u64::MAX - 2));
    assert!(!reached(u64::MAX - 2, 3));
}

#[test]
fn a_spin_ended_by_a_fence_publication_is_a_wait_for_the_gpu_and_the_path_stays_on_the_spinning_thread() {
    let a = B::new()
        .thread(1, "title-main")
        .thread(9, "fence-async")
        .present(1, 0, 1)
        .spin(1, 40, 90, 5, 20_000)
        .write(9, 88, 5, true)
        .present(1, 100, 2)
        .walk(vec![]);
    assert_eq!(total(&a), 100 * MS, "conserved");
    // [90, 100] title, wake 88..90, the GPU 40..88, and the thread's own code before the spin.
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Wake), 2 * MS);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::GpuWait), 48 * MS);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Title), 50 * MS);
    assert_eq!(a.frames[0].jumps, 0);
    let (&(th, site, who), row) = a.frames[0].spins.iter().next().unwrap();
    assert_eq!((a.model.threads[th].name.as_str(), site, who), ("title-main", u64::from(SITE), SpinWho::Gpu));
    assert_eq!(row[0], 50.0 * MS as f64, "the whole wait is on the path");
    assert_eq!(row[1], 20_000.0);
    let text = a.lines(5).join("\n");
    assert!(text.contains("Sleep(0) value waits") && text.contains("+0x4fb0c27") && text.contains("ended by a GPU completion"), "{text}");
    assert!(text.contains("1 runs, 20000 Sleep(0) calls, 1 matched to a write of ours (1 value writes recorded)"), "{text}");
}

#[test]
fn a_spin_ended_by_another_threads_write_jumps_to_that_thread_at_the_write() {
    let a = B::new()
        .thread(1, "title-main")
        .thread(2, "guest-20")
        .present(1, 0, 1)
        .spin(1, 40, 90, 5, 1000)
        .write(2, 70, 5, false)
        .present(1, 100, 2)
        .walk(vec![]);
    assert_eq!(total(&a), 100 * MS, "conserved");
    assert_eq!(a.frames[0].jumps, 1);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Title), 10 * MS);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Wake), 20 * MS);
    assert_eq!(charged(&a, "guest-20", |c| c == Cat::Title), 70 * MS);
    let who = a.frames[0].spins.keys().next().unwrap().2;
    assert!(matches!(who, SpinWho::Thread(t) if a.model.threads[t].name == "guest-20"), "{who:?}");
}

#[test]
fn the_first_write_that_reaches_the_target_ends_it_not_a_lower_value_nor_a_later_one() {
    let a = B::new()
        .thread(1, "title-main")
        .thread(2, "guest-20")
        .thread(3, "guest-21")
        .present(1, 0, 1)
        .spin(1, 40, 90, 5, 1000)
        .write(2, 45, 4, false)
        .write(3, 60, 5, false)
        .write(2, 80, 6, false)
        .present(1, 100, 2)
        .walk(vec![]);
    assert_eq!(charged(&a, "guest-21", |c| c == Cat::Title), 60 * MS, "ended by the value-5 write of guest-21 at 60 ms");
    assert_eq!(charged(&a, "guest-20", |_| true), 0);
}

#[test]
fn a_spin_with_no_write_is_its_own_category_and_a_write_of_the_same_thread_does_not_count() {
    let a = B::new()
        .thread(1, "title-main")
        .present(1, 0, 1)
        .spin(1, 40, 90, 5, 1000)
        .write(1, 85, 5, false)
        .present(1, 100, 2)
        .walk(vec![]);
    assert_eq!(total(&a), 100 * MS);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Spin), 50 * MS);
    let text = a.lines(5).join("\n");
    assert!(text.contains("no write to the address seen"), "{text}");
    assert!(a.lines(10).iter().any(|l| l.contains("Sleep(0) spin at +0x4fb0c27")), "the top segments name it");
}

#[test]
fn a_write_to_another_address_never_ends_a_spin() {
    let mut b = B::new().thread(1, "title-main").thread(2, "guest-20").present(1, 0, 1).spin(1, 40, 90, 5, 1000).present(1, 100, 2);
    let mut e = Event::new(Kind::ValueWrite, 70 * MS);
    (e.a, e.b, e.c) = (ADDR + 8, 9, 8);
    b.push(2, e);
    let a = b.walk(vec![]);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Spin), 50 * MS);
}

#[test]
fn two_runs_of_one_loop_a_descheduled_thread_apart_are_one_wait() {
    let a = B::new()
        .thread(1, "title-main")
        .thread(2, "guest-20")
        .present(1, 0, 1)
        .spin_ns(1, 40 * MS, 60 * MS, ADDR, 5, 400)
        .spin_ns(1, 60 * MS + 300_000, 90 * MS, ADDR, 5, 600)
        .write(2, 89, 5, false)
        .present(1, 100, 2)
        .walk(vec![]);
    let waits = a.model.threads[0].spin_waits();
    assert_eq!(waits.len(), 1);
    assert_eq!((waits[0].begin, waits[0].end), (40 * MS, 90 * MS));
    assert_eq!(waits[0].spin.as_ref().unwrap().calls, 1000);
    assert_eq!(a.frames[0].jumps, 1);
}
