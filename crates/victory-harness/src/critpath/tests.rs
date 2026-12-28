//! Synthetic event streams with a known critical path.

use victory_core::critpath::event::{Event, Kind, NO_THREAD, span_flags, wait_flags};
use victory_core::critpath::file::{ThreadTrace, Trace};

use super::walk::Cat;
use super::*;

const MS: u64 = 1_000_000;

#[derive(Default)]
struct B {
    trace: Trace,
}

impl B {
    fn new() -> B {
        let mut b = B::default();
        b.trace.families = vec![(1, "submit".into()), (2, "table_stamp".into()), (3, "fence_block".into()), (64, "list_record.draw".into())];
        b
    }

    fn thread(mut self, tid: u16, name: &str) -> B {
        self.trace.threads.push(ThreadTrace { tid, name: name.into(), ..ThreadTrace::default() });
        self
    }

    fn push(&mut self, tid: u16, mut e: Event) {
        e.tid = tid;
        self.trace.threads.iter_mut().find(|t| t.tid == tid).unwrap().events.push(e);
    }

    /// A wait of `tid` over `[begin, end]` ms woken at `signal` ms by thread `waker`.
    fn wait(mut self, tid: u16, begin: u64, end: u64, waker: Option<(u16, u64)>, flags: u8) -> B {
        let mut e = Event::new(Kind::Wait, end * MS);
        e.a = begin * MS;
        e.b = 0x1000;
        e.d = 0x1234;
        e.x = NO_THREAD;
        if let Some((w, s)) = waker {
            (e.x, e.c) = (u32::from(w), s * MS);
        }
        e.flags = flags;
        self.push(tid, e);
        self
    }

    fn sleep(mut self, tid: u16, begin: u64, end: u64) -> B {
        let mut e = Event::new(Kind::Sleep, end * MS);
        e.a = begin * MS;
        self.push(tid, e);
        self
    }

    fn span(mut self, tid: u16, family: u64, begin: u64, end: u64) -> B {
        let mut e = Event::new(Kind::Span, end * MS);
        (e.a, e.b, e.c, e.d) = (begin * MS, family, 1, (end - begin) * MS);
        self.push(tid, e);
        self
    }

    /// An apportioned burst: `busy` ms of hook time over `[begin, end]` ms.
    fn burst(mut self, tid: u16, family: u64, begin: u64, end: u64, busy: u64) -> B {
        let mut e = Event::new(Kind::Span, end * MS);
        (e.a, e.b, e.c, e.d, e.flags) = (begin * MS, family, 9, busy * MS, span_flags::APPORTION);
        self.push(tid, e);
        self
    }

    fn present(mut self, tid: u16, at: u64, frame: u64) -> B {
        let mut e = Event::new(Kind::Present, at * MS);
        e.a = frame;
        self.push(tid, e);
        self
    }

    fn walk(&self, gpu: Vec<(u64, u64)>) -> Analysis {
        let opts = Opts { window: Some((0, u64::MAX)), gpu_busy: gpu.into_iter().map(|(a, b)| (a * MS, b * MS)).collect(), ..Opts::default() };
        analyze(&self.trace, &opts).expect("two presents")
    }
}

/// Charged ns of a thread (by name) and a category predicate in the first frame.
fn charged(a: &Analysis, thread: &str, cat: impl Fn(Cat) -> bool) -> u64 {
    a.frames[0].by.iter().filter(|&(&(th, c), _)| a.model.threads[th].name == thread && cat(c)).map(|(_, v)| *v).sum()
}

fn total(a: &Analysis) -> u64 {
    a.frames[0].total()
}

/// main waits for render (signal at 88) from 40 to 90; render waits for the job (signal at 58) from 25 to 60.
fn chain() -> B {
    B::new()
        .thread(1, "title-main")
        .thread(2, "guest-19")
        .thread(3, "guest-23")
        .present(1, 0, 1)
        .wait(1, 40, 90, Some((2, 88)), 0)
        .span(2, 1, 70, 80)
        .wait(2, 25, 60, Some((3, 58)), 0)
        .burst(3, 2, 10, 40, 24)
        .present(1, 100, 2)
}

#[test]
fn a_three_thread_chain_gives_the_known_path() {
    let a = chain().walk(vec![]);
    assert_eq!(a.frames.len(), 1);
    let f = &a.frames[0];
    assert_eq!(f.len, 100 * MS);
    assert_eq!(total(&a), f.len, "the path is conserved");
    assert_eq!(f.jumps, 2);
    // main: [90, 100] title; wake 88 -> 90 and 58 -> 60 are charged to the waiters.
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Title), 10 * MS);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Wake), 2 * MS);
    // render: [60, 88]: 10 ms in the submit span, 18 ms of its own code; wake 2 ms.
    assert_eq!(charged(&a, "guest-19", |c| c == Cat::Hook(1)), 10 * MS);
    assert_eq!(charged(&a, "guest-19", |c| c == Cat::Title), 18 * MS);
    assert_eq!(charged(&a, "guest-19", |c| c == Cat::Wake), 2 * MS);
    // job: [0, 58]: table_stamp 24 of the 30 ms burst, the rest title.
    assert_eq!(charged(&a, "guest-23", |c| c == Cat::Hook(2)), 24 * MS);
    assert_eq!(charged(&a, "guest-23", |c| c == Cat::Title), 34 * MS);
    // The waits themselves (render 25..60 is on the job's time) are not charged twice.
    assert_eq!(charged(&a, "guest-19", |c| c == Cat::WaitUnknown), 0);
}

#[test]
fn a_wait_that_timed_out_and_a_sleep_are_charged_to_sleep() {
    let a = B::new()
        .thread(1, "title-main")
        .present(1, 0, 1)
        .wait(1, 20, 50, None, wait_flags::TIMEOUT)
        .sleep(1, 60, 70)
        .present(1, 100, 2)
        .walk(vec![]);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Sleep), 40 * MS);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Title), 60 * MS);
    assert_eq!(total(&a), 100 * MS);
    // A timed-out wait ignores a stale waker stamp.
    let b = B::new().thread(1, "m").thread(2, "o").present(1, 0, 1).wait(1, 20, 50, Some((2, 30)), wait_flags::TIMEOUT).present(1, 100, 2).walk(vec![]);
    assert_eq!(b.frames[0].jumps, 0);
}

#[test]
fn a_wait_woken_by_a_fence_publication_is_charged_to_the_gpu_and_split_by_the_gpu_timeline() {
    let b = B::new().thread(1, "guest-20").thread(2, "fence").present(1, 0, 1).wait(1, 30, 90, Some((2, 88)), wait_flags::FENCE).present(1, 100, 2);
    let plain = b.walk(vec![]);
    assert_eq!(charged(&plain, "guest-20", |c| c == Cat::GpuWait), 58 * MS);
    assert_eq!(charged(&plain, "guest-20", |c| c == Cat::Wake), 2 * MS);
    // The thread's own work before the wait stays on the path.
    assert_eq!(charged(&plain, "guest-20", |c| c == Cat::Title), 40 * MS);
    assert_eq!(total(&plain), 100 * MS);
    assert_eq!(plain.frames[0].jumps, 0);
    let split = b.walk(vec![(40, 80)]);
    assert_eq!(charged(&split, "guest-20", |c| c == Cat::GpuBusy), 40 * MS);
    assert_eq!(charged(&split, "guest-20", |c| c == Cat::GpuIdle), 18 * MS);
    assert!(split.lines(5)[0].contains("GPU-wait 58.0 (GPU busy 40.0, GPU idle 18.0)"), "{:?}", split.lines(5));
}

#[test]
fn a_blocking_fence_hook_is_a_gpu_wait_too() {
    let a = B::new().thread(1, "guest-20").present(1, 0, 1).span(1, 3, 20, 70).present(1, 100, 2).walk(vec![]);
    assert_eq!(charged(&a, "guest-20", |c| c == Cat::GpuWait), 50 * MS);
    assert_eq!(charged(&a, "guest-20", |c| matches!(c, Cat::Hook(_))), 0);
}

#[test]
fn a_wait_with_no_waker_stays_on_its_thread_and_the_path_is_still_whole() {
    let a = B::new().thread(1, "title-main").present(1, 0, 1).wait(1, 10, 60, None, 0).present(1, 100, 2).walk(vec![]);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::WaitUnknown), 50 * MS);
    assert_eq!(total(&a), 100 * MS);
    // A waker thread id that names no recorded thread is the same.
    let mut b = B::new().thread(1, "title-main").present(1, 0, 1).wait(1, 10, 60, Some((9, 55)), 0).present(1, 100, 2);
    b.trace.threads[0].events[1].x = 9;
    let a = b.walk(vec![]);
    assert_eq!(total(&a), 100 * MS);
}

#[test]
fn threads_that_wake_each_other_at_one_instant_do_not_loop() {
    let a = B::new().thread(1, "a").thread(2, "b").present(1, 0, 1).wait(1, 10, 60, Some((2, 60)), 0).wait(2, 10, 60, Some((1, 60)), 0).present(1, 100, 2).walk(vec![]);
    assert_eq!(total(&a), 100 * MS);
}

#[test]
fn roles_group_the_job_threads_and_name_the_submit_thread_and_the_lines_say_so() {
    let mut b = B::new().thread(1, "title-main").thread(2, "guest-20").thread(3, "guest-23").thread(4, "guest-24").present(1, 0, 1);
    for i in 0..4u64 {
        b = b.span(2, 1, 10 + i, 11 + i).burst(3, 64, 20 + i, 21 + i, 1).burst(4, 64, 30 + i, 31 + i, 1);
    }
    let a = b.present(1, 100, 2).walk(vec![]);
    let roles: Vec<&str> = a.model.threads.iter().map(|t| t.role.as_str()).collect();
    assert_eq!(roles, vec!["title-main", "submit", "job", "job"]);
    let lines = a.lines(3);
    assert!(lines.last().unwrap().contains("job = guest-23/guest-24"), "{lines:?}");
    assert!(lines[0].starts_with("perf crit     100.0 ms/frame critical path over 1 frames"), "{}", lines[0]);
}

#[test]
fn lost_events_are_reported_and_a_trace_with_one_present_has_no_analysis() {
    let mut b = chain();
    b.trace.threads[2].lost = 5;
    assert!(b.walk(vec![]).lines(3).iter().any(|l| l.contains("5 lost to ring wraps")));
    let one = B::new().thread(1, "m").present(1, 5, 1);
    assert!(analyze(&one.trace, &Opts::default()).is_none());
}

#[test]
fn only_frames_in_the_window_count_and_a_stall_is_left_out() {
    let b = B::new().thread(1, "m").present(1, 0, 1).present(1, 100, 2).present(1, 200, 3).present(1, 5_000, 4);
    let opts = Opts { window: Some((150 * MS, 10_000 * MS)), ..Opts::default() };
    let a = analyze(&b.trace, &opts).unwrap();
    let frames: Vec<u64> = a.frames.iter().map(|f| f.frame).collect();
    assert_eq!(frames, vec![3], "frame 4 is 4.8 s long: a stall, not a steady frame");
}

#[test]
fn asked_windows_replace_the_frames_and_read_seconds_from_the_first_world_frame() {
    let b = B::new().thread(1, "m").present(1, 0, 1).present(1, 1_100, 2).present(1, 2_100, 3).present(1, 3_100, 4).present(1, 4_100, 5);
    let mut a = analyze(&b.trace, &Opts::default()).unwrap();
    let zero = 1_000 * MS as i64;
    let frames = |a: &Analysis| a.frames.iter().map(|f| f.frame).collect::<Vec<u64>>();
    a.rewindow(&parse_windows("1:2,3:3.5", zero).unwrap(), &[]);
    assert_eq!(frames(&a), vec![3, 5]);
    a.rewindow(&parse_windows("0:1", zero).unwrap(), &[]);
    assert_eq!(frames(&a), vec![2]);
    assert!(["5", "5:x", "7:6", ""].iter().all(|t| parse_windows(t, zero).is_none()));
    assert_eq!(scene_zero("x\nZ\t1798308610.5\tvia\n"), Some(1798308610.5));
    let ev = |kind, a, t| { let mut e = Event::new(kind, t); e.a = a; e };
    let s = |s: u64| s * 1_000_000_000;
    let holds = |e: Event| near(&[(s(100), s(110))], &e);
    assert!(holds(ev(Kind::Span, s(1), s(500))) && holds(ev(Kind::Wait, s(105), s(106))) && holds(ev(Kind::Present, 7, s(1))));
    assert!(!holds(ev(Kind::Wait, s(1), s(90))) && !holds(ev(Kind::Span, s(113), s(114))) && !holds(ev(Kind::ValueWrite, s(105), s(500))));
}

#[test]
fn a_real_file_written_by_the_recorder_format_walks() {
    let b = chain();
    let mut buf = Vec::new();
    victory_core::critpath::file::write_header(&mut buf, 42).unwrap();
    for t in &b.trace.threads {
        victory_core::critpath::file::write_thread(&mut buf, t.tid, &t.name).unwrap();
        victory_core::critpath::file::write_events(&mut buf, t.tid, &t.events).unwrap();
    }
    for (id, name) in &b.trace.families {
        victory_core::critpath::file::write_family(&mut buf, *id, name).unwrap();
    }
    let dir = std::env::temp_dir().join(format!("critpath-h-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("critpath-1-1.bin");
    std::fs::write(&path, &buf).unwrap();
    assert_eq!(newest_in(&dir).as_deref(), Some(path.as_path()));
    // The window is in Unix seconds, from the file's origin of 42 us: everything.
    let lines = perf_lines(&path, 0.0, 1.0, "");
    assert!(lines[0].contains("100.0 ms/frame"), "{lines:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `cargo nextest run -p victory-harness critpath::tests::example_output --no-capture` prints what a report shows.
#[test]
fn example_output() {
    let a = chain().walk(vec![(0, 50)]);
    for line in a.lines(10).iter().chain(&a.frame_lines(3)) {
        println!("{line}");
    }
}

impl B {
    /// An exact span that carries scheduler accounting: `cpu` and `runnable` ms of its own interval.
    fn span_cpu(mut self, tid: u16, family: u64, begin: u64, end: u64, cpu: u64, runnable: u64) -> B {
        let mut e = Event::new(Kind::Span, end * MS);
        (e.a, e.b, e.c, e.d, e.e, e.f, e.flags) = (begin * MS, family, 1, (end - begin) * MS, cpu * MS, runnable * MS, span_flags::CPU);
        self.push(tid, e);
        self
    }

    fn family(mut self, id: u16, name: &str) -> B {
        self.trace.families.push((id, name.into()));
        self
    }
}

/// A submit thread: `submit` [0, 100] ran 30 ms of CPU and sat runnable 10 ms, with a lock wait nested in
/// [20, 60] (no CPU: blocked) and `streams` [70, 90] (15 ms of CPU) inside it.
fn submit_thread() -> B {
    B::new()
        .family(300, "lock.submitting")
        .family(301, "submit.streams")
        .thread(1, "guest-20")
        .present(1, 0, 1)
        .span_cpu(1, 1, 0, 100, 45, 10)
        .span_cpu(1, 300, 20, 60, 0, 0)
        .span_cpu(1, 301, 70, 90, 15, 0)
        .present(1, 100, 2)
}

#[test]
fn a_span_splits_into_running_runnable_and_blocked_with_nested_spans_taken_out() {
    let a = submit_thread().walk(vec![]);
    let f = &a.frames[0];
    assert_eq!(total(&a), f.len);
    let th = 0;
    let row = |fam: u16| f.sched[&(th, fam)];
    // The lock wait: 40 ms, all blocked.
    assert_eq!(row(300), [40 * MS, 40 * MS, 0, 0]);
    // `streams`: 20 ms, 15 of them running.
    assert_eq!(row(301), [20 * MS, 20 * MS, 15 * MS, 0]);
    // `submit` itself: 100 - 40 - 20 = 40 ms of its own, with 45 - 0 - 15 = 30 ms of CPU and 10 ms runnable.
    assert_eq!(row(1), [40 * MS, 40 * MS, 30 * MS, 10 * MS]);
}

#[test]
fn a_recorded_wait_inside_a_span_does_not_count_as_blocked_time_of_the_span() {
    // 100 ms span, a 50 ms recorded wait inside it; the other 50 ms ran 25 ms on a core.
    let b = B::new()
        .thread(1, "guest-20")
        .present(1, 0, 1)
        .span_cpu(1, 1, 0, 100, 25, 0)
        .wait(1, 20, 70, None, 0)
        .present(1, 100, 2);
    let a = b.walk(vec![]);
    let f = &a.frames[0];
    // The walk charges the wait elsewhere; the running stretches [0, 20) and [70, 100) are the span's: 50 ms.
    let row = f.sched[&(0, 1)];
    assert_eq!(row[0], 50 * MS);
    assert_eq!((row[2], row[3]), (25 * MS, 0), "half of the running stretch ran, the rest was blocked");
}

#[test]
fn the_report_names_the_split_of_the_submit_thread_and_its_lock_waits() {
    let a = submit_thread().walk(vec![]);
    let text = a.lines(5).join("\n");
    assert!(text.contains("lock.submitting 40.00 (run 0.00 + runnable 0.00 + blocked 40.00)"), "{text}");
    assert!(text.contains("lock and lane-turn waits on the path"), "{text}");
    assert!(text.contains("submit.streams 20.00 (run 15.00 + runnable 0.00 + blocked 5.00)"), "{text}");
}

#[test]
fn a_span_without_accounting_says_so() {
    let a = chain().walk(vec![]);
    let text = a.sched_lines(1).join("\n");
    assert!(text.contains("(no CPU data)"), "{text}");
}

impl B {
    /// The checkpoint pair of a wait or sleep over `[begin, end]` ms: cumulative `(cpu, runnable)` ms at both ends.
    fn checkpoints(mut self, tid: u16, begin: u64, end: u64, from: (u64, u64), to: (u64, u64)) -> B {
        let mut e = Event::new(Kind::Sched, end * MS);
        (e.a, e.b, e.c, e.d, e.e) = (begin * MS, from.0 * MS, from.1 * MS, to.0 * MS, to.1 * MS);
        self.push(tid, e);
        self
    }

    /// An exact span with cumulative readings: `begin_cum` at its begin, then it ran `cpu` and sat runnable `runnable` ms.
    #[allow(clippy::too_many_arguments)]
    fn span_cum(mut self, tid: u16, family: u64, begin: u64, end: u64, begin_cum: (u64, u64), cpu: u64, runnable: u64) -> B {
        let mut e = Event::new(Kind::Span, end * MS);
        (e.a, e.b, e.c, e.d, e.e, e.f) = (begin * MS, family, begin_cum.0 * MS, begin_cum.1 * MS, cpu * MS, runnable * MS);
        e.flags = span_flags::CPU | span_flags::CUM;
        self.push(tid, e);
        self
    }

    /// An apportioned run of `calls` calls to an import from title site `x`: `busy` ms inside them over `[begin, end]` ms.
    #[allow(clippy::too_many_arguments)]
    fn hle_run(mut self, tid: u16, family: u64, begin: u64, end: u64, busy: u64, calls: u64, x: u32) -> B {
        let mut e = Event::new(Kind::Span, end * MS);
        (e.a, e.b, e.c, e.d, e.x, e.flags) = (begin * MS, family, calls, busy * MS, x, span_flags::APPORTION | span_flags::HLE);
        self.push(tid, e);
        self
    }
}

const HEAP: u64 = 700;
const READ: u64 = 701;

fn with_hle(b: B) -> B {
    b.family(HEAP as u16, "hle.kernel32.dll!HeapAlloc").family(READ as u16, "hle.kernel32.dll!ReadFile")
}

/// One thread, frame [10, 110]: title [10, 60] ran 30 ms and sat runnable 5, a `submit` span [60, 70], title [70, 110] ran
/// 25 and sat runnable 5. Checkpoints: a wait before the frame, the span's two ends, a wait after it.
fn title_thread() -> B {
    B::new()
        .thread(1, "guest-23")
        .present(1, 10, 1)
        .checkpoints(1, 0, 10, (0, 0), (0, 0))
        .wait(1, 0, 10, None, wait_flags::TIMEOUT)
        .span_cum(1, 1, 60, 70, (30, 5), 8, 1)
        .checkpoints(1, 110, 120, (63, 11), (63, 11))
        .wait(1, 110, 120, None, wait_flags::TIMEOUT)
        .present(1, 110, 2)
}

#[test]
fn the_title_stretches_split_into_running_runnable_and_blocked_by_the_threads_checkpoints() {
    let a = title_thread().walk(vec![]);
    let f = &a.frames[0];
    assert_eq!(total(&a), f.len);
    let t = f.title[&(0, 0)];
    // Two stretches: [10, 60] and [70, 110].
    assert_eq!(t[0], 90 * MS);
    assert_eq!(t[1], 90 * MS, "every stretch lies between checkpoints");
    assert_eq!((t[2], t[3]), (55 * MS, 10 * MS), "30 + 25 ms ran, 5 + 5 ms runnable; 25 ms were neither");
    let text = a.lines(3).join("\n");
    assert!(text.contains("title (the title's own code) on the path, ms/frame: title 90.00 (run 55.00 + runnable 10.00 + blocked 25.00)"), "{text}");
}

#[test]
fn a_title_stretch_outside_every_checkpoint_says_it_has_no_cpu_data() {
    // The older trace shape: no `Sched` events, no cumulative spans.
    let a = chain().walk(vec![]);
    let text = a.lines(3).join("\n");
    assert!(text.contains("title (the title's own code) on the path, ms/frame: title") && text.contains("(no CPU data)"), "{text}");
    assert!(a.frames[0].title.values().all(|r| r[1] == 0));
}

#[test]
fn a_stretch_between_two_checkpoints_is_read_off_linearly() {
    let a = title_thread().walk(vec![]);
    let th = &a.model.threads[0];
    // [10, 60] ran 30 ms of its 50: a window of a fifth of it ran a fifth of that.
    let (cpu, delay) = th.sched_between(10 * MS, 30 * MS).unwrap();
    assert!((cpu - 12.0 * MS as f64).abs() < 1.0 && (delay - 2.0 * MS as f64).abs() < 1.0, "{cpu} {delay}");
    assert!(th.sched_between(5 * MS, 12 * MS).is_some(), "the wait before the frame reaches back");
    assert!(th.sched_between(10 * MS, 200 * MS).is_none(), "past the last checkpoint there is nothing to read");
}

#[test]
fn hle_runs_and_exact_calls_are_named_by_import_with_calls_callers_and_the_split() {
    let site = victory_core::critpath::event::pack_site(0, 0x1234);
    let b = with_hle(title_thread())
        // 4000 `HeapAlloc` calls, 20 ms inside them, over [20, 60]: half of that stretch.
        .hle_run(1, HEAP, 20, 60, 20, 4000, site)
        // One `ReadFile` call [70, 90] that ran 4 ms and sat runnable 2.
        .span_cum(1, READ, 70, 90, (38, 6), 4, 2);
    let a = b.walk(vec![]);
    let f = &a.frames[0];
    assert_eq!(total(&a), f.len, "the path is conserved");
    let hle = |name: &str| -> u64 { f.by.iter().filter(|&(&(_, c), _)| matches!(c, Cat::Hle(id) if a.symbol(id) == name)).map(|(_, v)| *v).sum() };
    assert_eq!(hle("HeapAlloc"), 20 * MS);
    assert_eq!(hle("ReadFile"), 20 * MS);
    let text = a.lines(20).join("\n");
    assert!(text.contains("hle imports on the path, ms/frame, 40.00 in all"), "{text}");
    assert!(text.contains("HeapAlloc 20.00 (4000 calls/frame, 5.00 us each; from +0x1234 20.00)"), "{text}");
    assert!(text.contains("ReadFile 20.00 (1 calls/frame, 20000.00 us each; from unknown site 20.00; single calls: run 4.00 + runnable 2.00 + blocked 14.00)"), "{text}");
    // The title row is what the import calls leave: [10, 20] + [20, 60] half + [60, 70] is the span + [70, 90] the call + [90, 110].
    assert_eq!(f.title[&(0, 0)][0], 50 * MS, "10 + 20 (half of the run's stretch) + 20 after the call");
    assert!(text.contains("job hle") || text.contains("guest-23 hle HeapAlloc"), "{text}");
}

#[test]
fn a_caller_in_another_image_is_named_with_the_image() {
    let mut b = with_hle(title_thread()).hle_run(1, HEAP, 20, 40, 10, 10, victory_core::critpath::event::pack_site(1, 0x40));
    b.trace.images = vec![
        victory_core::critpath::file::Image { name: "game.exe".into(), ..Default::default() },
        victory_core::critpath::file::Image { name: "libx.dll".into(), ..Default::default() },
    ];
    let text = b.walk(vec![]).lines(5).join("\n");
    assert!(text.contains("from libx.dll+0x40 10.00"), "{text}");
}

#[test]
fn hle_spans_stay_out_of_the_hook_span_lines_and_get_their_own_segments_in_the_top_list() {
    let b = with_hle(title_thread()).span_cum(1, READ, 70, 90, (38, 6), 4, 2);
    let a = b.walk(vec![]);
    let spans = a.sched_lines(1).join("\n");
    assert!(!spans.contains("ReadFile"), "{spans}");
    let top = a.lines(10).join("\n");
    assert!(top.contains("guest-23 hle ReadFile"), "{top}");
}

// ---- fault waits (`wait_flags::FAULT`) ----

impl B {
    /// A fault wait of `tid` over `[begin, end]` ms for an answer of family `fam` that the service thread `svc` stamped at
    /// `signal` ms.
    fn fault(mut self, tid: u16, begin: u64, end: u64, fam: u64, svc: Option<(u16, u64)>) -> B {
        let mut e = Event::new(Kind::Wait, end * MS);
        (e.a, e.b, e.d, e.x, e.flags) = (begin * MS, fam, 0x77, NO_THREAD, wait_flags::FAULT);
        if let Some((w, s)) = svc {
            (e.x, e.c) = (u32::from(w), s * MS);
        }
        self.push(tid, e);
        self
    }
}

fn fault_trace() -> B {
    let mut b = B::new().thread(1, "title-main").thread(2, "guest-23").thread(3, "devmem-svc");
    b.trace.families.extend([(300, "fault.vram_tile.demote".into()), (301, "fault.svc.gpu_wait".into()), (302, "fault.svc.readback".into())]);
    b.present(1, 0, 1)
        // The job thread parks 30..50 ms; the service thread waits for the GPU 32..44 and reads back 44..47 and stamps at 48.
        .fault(2, 30, 50, 300, Some((3, 48)))
        .span(3, 301, 32, 44)
        .span(3, 302, 44, 47)
        .wait(1, 10, 90, Some((2, 60)), 0)
        .present(1, 100, 2)
}

#[test]
fn a_fault_wait_is_charged_to_the_service_spans_and_the_answer_and_the_path_stays_whole() {
    let a = fault_trace().walk(vec![]);
    let f = &a.frames[0];
    assert_eq!(total(&a), f.len, "the path is conserved");
    let fault = |fam: u16| charged(&a, "guest-23", move |c| c == Cat::Fault(fam));
    assert_eq!(fault(301), 12 * MS, "the service thread's GPU wait inside the park");
    assert_eq!(fault(302), 3 * MS, "its readback");
    assert_eq!(fault(300), (48 - 30 - 15) * MS, "the rest up to its stamp is the answer's own family");
    assert_eq!(charged(&a, "guest-23", |c| c == Cat::Wake), 2 * MS, "the stamp at 48 to the wake at 50");
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Wake), 30 * MS);
    assert_eq!(charged(&a, "guest-23", |c| c == Cat::Title), 40 * MS, "10 ms after the park, 30 before it");
    assert_eq!(f.faults.values().sum::<u64>(), 1);
}

#[test]
fn a_fault_wait_with_no_service_stamp_is_all_the_answers_family() {
    let mut b = B::new().thread(1, "title-main");
    b.trace.families.push((300, "fault.vram_tile.passed".into()));
    let a = b.present(1, 0, 1).fault(1, 20, 35, 300, None).present(1, 100, 2).walk(vec![]);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Fault(300)), 15 * MS);
    assert_eq!(charged(&a, "title-main", |c| c == Cat::Title), 85 * MS);
    assert_eq!(total(&a), 100 * MS);
}

#[test]
fn the_report_names_faults_by_answer_service_span_and_instruction() {
    let a = fault_trace().walk(vec![]);
    let text = a.lines(10).join("\n");
    assert!(text.contains("guest-23 fault 18.0"), "{text}");
    assert!(text.contains("fault.vram_tile.demote 3.00"), "{text}");
    assert!(text.contains("fault.svc.gpu_wait 12.00"), "{text}");
    assert!(text.contains("fault.svc.readback 3.00"), "{text}");
    assert!(text.contains("faults on the path, ms/frame, 18.00 in all"), "{text}");
    assert!(text.contains("1.0 waits/frame"), "{text}");
}
mod spin;
mod stall;

/// One 70 ms hook stall of `guest-20` (20..90 ms of a 100 ms frame) that the kernel-wait sampler saw in `wchan`.
pub(super) fn stall_analysis(wchan: &str) -> Analysis {
    let mut b = B::new().thread(1, "guest-20").thread(9, "critpath-wchan");
    b.trace.families.push((0xF000, wchan.into()));
    let mut e = Event::new(Kind::Block, 90 * MS);
    (e.a, e.b, e.c, e.d) = (20 * MS, 1, 0xF000, u64::from(b'D'));
    b.push(9, e);
    b.present(1, 0, 1).span(1, 1, 20, 90).present(1, 100, 2).walk(vec![])
}

/// One job thread's frame: `bursts` of `(family, begin, end, busy)`, and two presents.
fn hooks_frame(bursts: &[(u64, u64, u64, u64)]) -> Vec<String> {
    let mut b = B::new().thread(1, "guest-23").present(1, 0, 1);
    b.trace.families.extend([
        (67, "list_record.set_pipeline".to_owned()),
        (81, "list_record.set_pipeline.roots".to_owned()),
        (68, "list_record.other".to_owned()),
        (71, "list_record.other.index_buffer".to_owned()),
        (72, "list_record.other.root_constants".to_owned()),
    ]);
    for &(family, begin, end, busy) in bursts {
        b = b.burst(1, family, begin, end, busy);
    }
    b.present(1, 100, 2).walk(vec![]).lines(20)
}

#[test]
fn hooks_and_their_parts_each_get_a_row_and_the_headline_keeps_the_hook() {
    let lines = hooks_frame(&[(67, 10, 50, 4), (81, 10, 50, 6), (72, 50, 90, 8), (71, 50, 90, 2)]);
    assert!(lines[0].contains("list_record.other 10.0") && lines[0].contains("list_record.set_pipeline 10.0"), "{}", lines[0]);
    let row = |what: &str| {
        let head = format!("hook {what} ");
        lines.iter().find(|l| l.starts_with("perf crit     ") && l.contains(&head)).cloned().unwrap_or_else(|| panic!("no row {what}: {lines:#?}"))
    };
    // 9 calls a burst (the builder's count): the hook's own family counts its calls, `other` its methods'.
    assert!(row("list_record.set_pipeline").ends_with("10.00 (9 calls, 1111.11 us each)"), "{}", row("list_record.set_pipeline"));
    assert!(row("  list_record.set_pipeline.roots").contains("6.00 (9 calls"), "{lines:#?}");
    assert!(row("  list_record.set_pipeline (rest)").ends_with("4.00"), "{lines:#?}");
    assert!(row("list_record.other").contains("10.00 (18 calls"), "{lines:#?}");
    assert!(row("  list_record.other.root_constants").contains("8.00 (9 calls"), "{lines:#?}");
    assert!(row("  list_record.other.index_buffer").contains("2.00"), "{lines:#?}");
}

#[test]
fn a_recording_without_parts_still_gives_a_row_per_hook() {
    let lines = hooks_frame(&[(68, 10, 50, 10), (67, 50, 70, 3), (67, 70, 90, 2)]);
    assert!(lines.iter().any(|l| l.contains("job hook list_record.other 10.00 (9 calls")), "{lines:#?}");
    assert!(lines.iter().any(|l| l.contains("job hook list_record.set_pipeline 5.00")), "{lines:#?}");
    assert!(!lines.iter().any(|l| l.contains(" hook   ")), "{lines:#?}");
}

#[test]
fn splits_cover_the_frames_outside_the_steady_window_but_no_stall() {
    let b = B::new().thread(1, "m").present(1, 0, 1).present(1, 100, 2).present(1, 200, 3).present(1, 5_000, 4);
    let a = analyze(&b.trace, &Opts { window: Some((150 * MS, 10_000 * MS)), ..Opts::default() }).unwrap();
    let splits = a.splits(&[], 0);
    assert_eq!((splits.len(), splits[&2], splits[&3]), (2, [100.0, 0.0, 0.0, 0.0], [100.0, 0.0, 0.0, 0.0]));
    assert_eq!(a.splits(&[], 100 * MS).len(), 1, "frame 2 was presented at the start, not after it");
}
