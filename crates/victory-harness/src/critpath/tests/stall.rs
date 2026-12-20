//! The long stretches of the path (`stall.rs`) and the raw event dump (`events.rs`).

use victory_core::critpath::event::{Event, Kind, span_flags, wait_flags};

use super::super::events;
use super::super::stall::{STALL_NS, find};
use super::{B, MS, total};

impl B {
    /// An exact span with the scheduler's split: `run` ms on CPU, `runnable` ms runnable, the rest blocked.
    fn span_sched(mut self, tid: u16, family: u64, begin: u64, end: u64, run: u64, runnable: u64) -> B {
        let mut e = Event::new(Kind::Span, end * MS);
        (e.a, e.b, e.c, e.d) = (begin * MS, family, 1, (end - begin) * MS);
        (e.e, e.f, e.flags) = (run * MS, runnable * MS, span_flags::CPU);
        self.push(tid, e);
        self
    }
}

impl B {
    /// A wchan sample run of the sampler thread `tid` for thread `target`, over `[begin, end]` ms, in kernel function `family`.
    fn block(mut self, tid: u16, target: u16, begin: u64, end: u64, family: u64) -> B {
        let mut e = Event::new(Kind::Block, end * MS);
        (e.a, e.b, e.c, e.d) = (begin * MS, u64::from(target), family, u64::from(b'S'));
        self.push(tid, e);
        self
    }
}

fn text(b: &B) -> String {
    b.walk(vec![]).lines(5).join("\n")
}

#[test]
fn a_long_hook_span_is_one_stall_that_names_the_family_and_how_the_scheduler_split_it() {
    let b = B::new().thread(1, "guest-20").present(1, 0, 1).span_sched(1, 1, 20, 90, 2, 1).present(1, 100, 2);
    let a = b.walk(vec![]);
    assert_eq!(total(&a), 100 * MS);
    assert_eq!(a.stalls.len(), 1, "{:?}", a.stalls);
    let s = &a.stalls[0];
    assert_eq!(s.ns, 70 * MS);
    assert_eq!(s.parts.first().map(|p| p.2), Some(70 * MS));
    let t = a.stall_text(s);
    assert!(t.contains("stall 70.0 ms"), "{t}");
    assert!(t.contains("run 2.0 + runnable 1.0 + blocked 67.0 ms"), "{t}");
    let all = text(&b);
    assert!(all.contains("stalls: 1 stretches of 50 ms or more in 1 frames"), "{all}");
    assert!(all.contains("1x    70.0 ms (max 70, worst frame 2") && all.contains("guest-20 hooks submit blocked"), "{all}");
}

#[test]
fn stretches_shorter_than_the_threshold_are_not_listed_and_say_so() {
    let b = B::new().thread(1, "guest-20").present(1, 0, 1).span(1, 1, 20, 60).present(1, 100, 2);
    let a = b.walk(vec![]);
    assert!(a.stalls.is_empty());
    assert!(a.lines(5).join("\n").contains("stalls: none over 50 ms"));
    // Touching segments of one class merge: two 30 ms spans back to back are a 60 ms stretch.
    let a = B::new().thread(1, "guest-20").present(1, 0, 1).span(1, 1, 20, 50).span(1, 1, 50, 80).present(1, 100, 2).walk(vec![]);
    assert_eq!(a.stalls.len(), 1);
    assert_eq!(a.stalls[0].ns, 60 * MS);
    // A gap of the thread's own code splits them.
    let a = B::new().thread(1, "guest-20").present(1, 0, 1).span(1, 1, 10, 40).span(1, 1, 50, 80).present(1, 100, 2).walk(vec![]);
    assert!(a.stalls.is_empty());
}

#[test]
fn a_blocked_title_stretch_names_the_wait_before_it_and_the_wait_it_ran_up_to() {
    // guest-23: a recorded wait 5..15 woken by guest-19, then 120 ms of title code with nothing recorded, then a wait.
    let b = B::new().thread(1, "title-main").thread(2, "guest-23").thread(3, "guest-19").present(1, 0, 1).wait(1, 10, 300, Some((2, 298)), 0).wait(2, 5, 15, Some((3, 14)), 0).wait(2, 200, 205, None, 0).burst(3, 2, 0, 14, 10).present(1, 310, 2);
    let a = b.walk(vec![]);
    let s = a.stalls.iter().find(|s| s.class == "title").expect("a title stall");
    assert!(s.ns >= STALL_NS);
    let t = a.stall_text(s);
    assert!(t.contains("after wait@"), "{t}");
    assert!(t.contains("woken by guest-19"), "{t}");
    assert!(t.contains("up to wait@"), "{t}");
}

#[test]
fn a_fault_stall_names_the_answer_and_the_service_span() {
    let mut b = B::new().thread(1, "title-main").thread(2, "guest-1").thread(3, "devmem-svc");
    b.trace.families.extend([(300, "fault.vram_tile.demote".into()), (301, "fault.svc.tile_ready".into())]);
    let a = b.present(1, 0, 1).fault(2, 30, 280, 300, Some((3, 279))).span(3, 301, 31, 278).wait(1, 10, 290, Some((2, 285)), 0).present(1, 300, 2).walk(vec![]);
    let s = a.stalls.iter().find(|s| s.class == "fault").expect("a fault stall");
    let t = a.stall_text(s);
    assert!(t.contains("fault.svc.tile_ready"), "{t}");
    assert!(t.contains("guest-1"), "{t}");
}

#[test]
fn the_frame_lines_carry_the_frame_s_stalls_and_other_frames_do_not() {
    let b = B::new().thread(1, "guest-20").present(1, 0, 1).span(1, 1, 20, 90).present(1, 100, 2).present(1, 140, 3);
    let a = b.walk(vec![]);
    let lines = a.frame_lines(5);
    assert!(lines[0].contains("frame 2"), "{lines:?}");
    assert!(lines[1].trim_start().starts_with("stall 70.0 ms"), "{lines:?}");
    assert!(lines.iter().skip(2).all(|l| !l.contains("stall ")), "{lines:?}");
    assert_eq!(find(&a.frames, 200 * MS).len(), 0, "a higher threshold finds none");
}

#[test]
fn the_path_is_conserved_with_segments_recorded_and_segments_never_exceed_their_frame() {
    let a = B::new().thread(1, "title-main").thread(2, "guest-23").present(1, 0, 1).wait(1, 10, 90, Some((2, 85)), 0).burst(2, 2, 0, 80, 60).present(1, 100, 2).walk(vec![]);
    let f = &a.frames[0];
    assert_eq!(f.total(), f.len);
    assert!(f.segs.iter().all(|g| g.a <= g.b && g.ns <= g.b - g.a + 1), "{:?}", f.segs);
    assert!(f.segs.iter().map(|g| g.ns).sum::<u64>() <= f.len);
}

#[test]
fn the_event_dump_reads_a_utc_window_and_decodes_waits_and_spans() {
    let mut b = B::new().thread(1, "guest-20").present(1, 0, 1).span(1, 1, 20, 90).wait(1, 95, 99, None, wait_flags::TIMEOUT).present(1, 100, 2);
    b.trace.origin_unix_us = 3_600_000_000 * 5 + 7_000_000; // 05:00:07 UTC
    assert_eq!(events::parse_clock("05:00:07.250"), Some(((5 * 3600 + 7) * 1000 + 250) * 1000));
    assert_eq!(events::parse_clock("nonsense"), None);
    let all = events::lines(&b.trace, "guest-20", "05:00:07.000", "05:00:08.000");
    assert!(all.iter().any(|l| l.contains("span submit") && l.contains("t=20.000ms +70.000ms")), "{all:?}");
    assert!(all.iter().any(|l| l.contains("wait flags=")), "{all:?}");
    // The window cuts: only events ending in [50, 98] ms after the origin.
    let cut = events::lines(&b.trace, "guest-20", "05:00:07.050", "05:00:07.098");
    assert_eq!(cut.len(), 1, "{cut:?}");
    assert!(cut[0].contains("span submit"));
    assert_eq!(events::lines(&b.trace, "nobody", "05:00:07.000", "05:00:08.000").len(), 0);
    assert!(events::lines(&b.trace, "guest", "x", "y")[0].starts_with("bad --from/--to"));
}

#[test]
fn a_stall_names_the_kernel_function_the_sampler_saw_the_thread_in() {
    let mut b = B::new().thread(1, "title-main").thread(2, "guest-23").thread(9, "critpath-wchan");
    b.trace.families.extend([(0xF000, "rwsem_down_read_slowpath".into()), (0xF001, "futex_do_wait".into())]);
    let a = b.present(1, 0, 1).wait(1, 10, 290, Some((2, 285)), 0).span(2, 1, 20, 280).block(9, 2, 20, 230, 0xF000).block(9, 2, 230, 280, 0xF001).present(1, 300, 2).walk(vec![]);
    let s = a.stalls.iter().find(|s| s.class == "hooks").expect("a hook stall");
    let t = a.stall_text(s);
    assert!(t.contains("kernel wait rwsem_down_read_slowpath 210, futex_do_wait 50"), "{t}");
    let table = a.lines(5).join("\n");
    assert!(table.contains("in rwsem_down_read_slowpath"), "{table}");
    // Samples of another thread do not leak in.
    assert!(a.model.kernel_waits(0, 0, 300 * MS).is_empty());
}
