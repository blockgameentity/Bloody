//! `VICTORY_TAINT_DROP_FAST`: every part leaves the book, the summary and the counters as the old path does.

use std::sync::atomic::Ordering::Relaxed;

use super::book::{Book, Bound, Extra};
use super::drop_fast::{self, BATCH, FORCE, MEMO, MERGE, QUICK};
use super::hook_bench::{BOUND, SHAPE, fill};
use super::quick::Quick;
use super::*;

pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// What the book and its summary say of a grid of spans in `frame`.
pub(super) fn probe(frame: u64, spans: &[(u64, u64)]) -> Vec<String> {
    let mut out = Vec::new();
    let q = quick_summary();
    out.push(format!("no_draws={} any_for_draws={}", q.no_draws(frame), book_lock().any_for_draws(frame)));
    for &(s, l) in spans {
        let mut b = book_lock();
        out.push(format!(
            "{s:#x}+{l:#x} hit={:?} extra={:?} policy={:?} nothing={}",
            b.hit(frame, &[(s, l)]).map(|h| (h.producer, h.start, h.end)),
            b.extra_hit(frame, &[(s, l)]),
            b.policy_hit(frame, &[(s, l)]).map(|h| (h.producer, h.start, h.end)),
            q.nothing(frame, 2, &[(s, l)]),
        ));
    }
    out
}

pub(super) fn counters() -> [u64; 3] {
    drop_fast::flush_local();
    [DROPPED.load(Relaxed), POLICY_DROPPED.load(Relaxed), RANGES.load(Relaxed)]
}

pub(super) fn drops() -> std::collections::BTreeMap<String, u64> {
    book_lock().top_drops(1000).into_iter().collect()
}

/// Runs a scripted sequence of dispatch hooks over lists bound as policy skips, pending compiles and ready programs, across
/// frames, with the parts `parts` on. Returns what the book said after each frame, the counter deltas and the drop-count deltas.
fn run(parts: u32, first_frame_advances: u64) -> (Vec<Vec<String>>, [u64; 3], Vec<(String, u64)>) {
    FORCE.store(0x100 | u64::from(parts), Relaxed);
    BOUND.store(0, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    for _ in 0..first_frame_advances {
        crate::frame::test_advance();
    }
    // The same buffers in every run: the probes print addresses.
    static BUFFERS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    let buffers = BUFFERS.get_or_init(|| (0..8).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect());
    let spans: Vec<(u64, u64)> = buffers.iter().filter_map(|&b| buffer_of(b)).collect();
    let lists: Vec<usize> = (0..6).map(|i| 0x7a_0000 + i * 0x10).collect();
    for (i, &list) in lists.iter().enumerate() {
        fill(list, SHAPE, i as u64, &buffers[i % 3..]);
        let (hash, bound) = match i {
            0 | 1 => ("2506e7c55e535e91", Bound::Policy("binary shaders off")),
            2 => ("8961485a51d21f55", Bound::Pending),
            3 => ("cc155dd9f54e09fe", Bound::Policy("ray tracing off")),
            _ => ("3ae8718a13806677", Bound::Ready),
        };
        book_lock().set_pipeline(list, hash, bound);
    }
    let (c0, d0) = (counters(), drops());
    let mut seen = Vec::new();
    let mut rng = Rng(0x5eed_0001);
    for _frame in 0..4 {
        for _ in 0..300 {
            on_dispatch(lists[rng.below(lists.len() as u64) as usize]);
        }
        seen.push(probe(crate::frame::current(), &spans));
        crate::frame::test_advance();
    }
    let c1 = counters();
    let d1 = drops();
    let delta = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]];
    let dd: Vec<(String, u64)> = d1.into_iter().map(|(k, v)| (k.clone(), v - d0.get(&k).copied().unwrap_or(0))).filter(|(_, v)| *v != 0).collect();
    for &list in &lists {
        crate::list::roots::clear_list(list as crate::object::This);
    }
    FORCE.store(0, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
    (seen, delta, dd)
}

#[test]
fn every_part_of_the_drop_path_leaves_the_book_the_old_path_leaves() {
    let _serial = crate::test_serial::lock();
    let old = run(0, 10);
    let all = [MERGE | MEMO | BATCH | QUICK, MERGE, MEMO, BATCH, QUICK, MERGE | MEMO];
    assert!(old.1[0] > 0 && old.1[1] > 0 && old.1[2] > 0, "the script drops dispatches: {:?}", old.1);
    assert!(old.0.iter().flatten().any(|l| l.contains("extra=Some(Policy)")), "policy writes are noted");
    let hits0 = drop_fast::HIT.load(Relaxed);
    for parts in all {
        let new = run(parts, 10);
        assert_eq!(old.0, new.0, "book and summary, parts {parts:#b}");
        assert_eq!(old.1, new.1, "counters, parts {parts:#b}");
        assert_eq!(old.2, new.2, "drop counts, parts {parts:#b}");
    }
    assert!(drop_fast::HIT.load(Relaxed) > hits0, "the memo answered some drops");
    BOUND.store(0, Relaxed);
}

#[test]
fn the_memo_answers_only_for_the_same_ranges_frame_and_epoch() {
    let r = [(0x1000u64, 0x100u64), (0x9000, 0x40)];
    let inputs = [(0x5000u64, 0x10u64)];
    assert!(!drop_fast::seen(7, 3, &r, &inputs));
    drop_fast::remember(7, 3, &r, &inputs);
    assert!(drop_fast::seen(7, 3, &r, &inputs));
    assert!(!drop_fast::seen(8, 3, &r, &inputs), "another frame");
    assert!(!drop_fast::seen(7, 4, &r, &inputs), "the book was reset");
    assert!(!drop_fast::seen(7, 3, &r[..1], &inputs), "other ranges");
    assert!(!drop_fast::seen(7, 3, &r, &[]), "other inputs");
    let long: Vec<(u64, u64)> = (0..100).map(|i| (0x10_0000 + i * 0x100, 0x10)).collect();
    drop_fast::remember(7, 3, &long, &[]);
    assert!(!drop_fast::seen(7, 3, &long, &[]), "a long list is not remembered");
}

/// A thread that lags a frame rolls the book back to its older frame, which clears the extras: the memo of the
/// frame it left must not skip the notes again.
#[test]
fn a_book_reset_under_a_memo_makes_the_next_drop_note_again() {
    let _serial = crate::test_serial::lock();
    FORCE.store(0x100 | u64::from(MERGE | MEMO | QUICK), Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    crate::frame::test_advance();
    let frame = crate::frame::current();
    let buffers: Vec<usize> = (0..4).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
    let list = 0x7b_0000;
    fill(list, SHAPE, 99, &buffers);
    book_lock().set_pipeline(list, "2506e7c55e535e91", Bound::Policy("binary shaders off"));
    let span = buffer_of(buffers[0]).unwrap();
    for _ in 0..3 {
        on_dispatch(list);
    }
    assert!(book_lock().extra_hit(frame, &[span]) == Some(Extra::Policy) || book_lock().extra_hit(frame, &[span]).is_some());
    // Another frame's call moves the book on, an older one moves it back: the extras are gone.
    book_lock().any(frame + 5);
    book_lock().any(frame);
    assert!(book_lock().extra_hit(frame, &[span]).is_none(), "the roll cleared the notes");
    on_dispatch(list);
    assert!(book_lock().extra_hit(frame, &[span]).is_some(), "noted again after the reset");
    assert!(!quick_summary().nothing(frame, 2, &[span]), "and the summary holds them again");
    crate::list::roots::clear_list(list as crate::object::This);
    FORCE.store(0, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}

#[test]
fn counters_batched_in_the_thread_add_up_to_the_unbatched_ones() {
    let _serial = crate::test_serial::lock();
    for parts in [0, BATCH] {
        FORCE.store(0x100 | u64::from(parts), Relaxed);
        let before = counters();
        for _ in 0..1000 {
            drop_fast::bump(drop_fast::Tally::Dropped, 1);
            drop_fast::bump(drop_fast::Tally::Policy, 1);
            drop_fast::bump(drop_fast::Tally::Ranges, 3);
        }
        let after = counters();
        assert_eq!([after[0] - before[0], after[1] - before[1], after[2] - before[2]], [1000, 1000, 3000], "parts {parts}");
    }
    FORCE.store(0, Relaxed);
}

/// The summary's bits and its "held" flag come out the same when a bit already set is not written again.
#[test]
fn the_summary_is_the_same_when_set_bits_are_not_written_again() {
    let _serial = crate::test_serial::lock();
    let mut r = Rng(0xc0ff_ee11);
    let sets: Vec<Vec<(u64, u64)>> = (0..40)
        .map(|_| (0..r.below(6) + 1).map(|_| (r.below(1 << 30) & !0xfff, 1 << r.below(26))).collect())
        .collect();
    let probes: Vec<(u64, u64)> = (0..3000).map(|_| (r.below(1 << 30) & !0xfff, 1 << r.below(20))).collect();
    let mut answers = Vec::new();
    for parts in [0, QUICK] {
        FORCE.store(0x100 | u64::from(parts), Relaxed);
        let q = Quick::new();
        q.reset(5);
        for s in &sets {
            q.note(s, s.len() % 2 == 0);
            q.note(s, false); // twice: the second leaves every bit as it was
        }
        let a: Vec<bool> = probes.iter().map(|&p| q.nothing(5, 2, &[p])).collect();
        answers.push((a, q.no_draws(5)));
        q.reset(6);
        answers.push((probes.iter().map(|&p| q.nothing(6, 2, &[p])).collect(), q.no_draws(6)));
        q.reset(5);
        answers.push((probes.iter().map(|&p| q.nothing(5, 2, &[p])).collect(), q.no_draws(5)));
    }
    FORCE.store(0, Relaxed);
    assert_eq!(answers[..3], answers[3..]);
    assert!(answers[0].0.iter().any(|n| !n) && answers[0].0.iter().any(|n| *n), "the probes both hit and miss");
    assert!(answers[2].0.iter().all(|n| *n), "a reset forgets every range");
}

#[test]
fn the_lean_lookup_is_the_lookup_and_the_count() {
    let _serial = crate::test_serial::lock();
    let (mut old, mut new) = (Book::with_fast(true), Book::with_fast(true));
    let hashes = ["2506e7c55e535e91", "8961485a51d21f55", "cc155dd9f54e09fe", "3ae8718a13806677", "22a5ce2b2a57dd88"];
    let mut r = Rng(0xdead_0007);
    for step in 0..3000u32 {
        let list = r.below(8) as usize;
        let h = hashes[r.below(5) as usize];
        let bound = match r.below(4) {
            0 => Bound::Ready,
            1 => Bound::Pending,
            2 => Bound::Policy("binary shaders off"),
            _ => Bound::Policy("ray tracing off"),
        };
        old.set_pipeline(list, h, bound);
        new.set_pipeline(list, h, bound);
        let a = old.dropped_info(list);
        if let Some(a) = &a {
            old.count_dropped(a);
        }
        let b = new.drop_facts(list).expect("an indexed book");
        assert_eq!(a.as_ref().map(|a| (a.args_producer, a.policy)), b.map(|b| (b.args_producer, b.policy)), "step {step}");
        assert_eq!(a.as_ref().map(|a| a.label.clone()), b.and(new.label_of(list)), "step {step}");
    }
    assert_eq!(old.top_drops(100), new.top_drops(100));
    assert!(Book::with_fast(false).drop_facts(1).is_none(), "the linear book asks the old two calls");
}

#[test]
fn policy_drop_flush_leaves_no_skew_without_manual_flush() {
    let _serial = crate::test_serial::lock();
    FORCE.store(0x100 | u64::from(BATCH), Relaxed);
    drop_fast::flush_local();
    let d0 = DROPPED.load(Relaxed);
    let p0 = POLICY_DROPPED.load(Relaxed);
    for _ in 0..256 {
        drop_fast::bump(drop_fast::Tally::Policy, 1);
        drop_fast::bump(drop_fast::Tally::Dropped, 1);
    }
    // Read shared atomics directly (as counters-1-1.json does, without flush_local()).
    assert_eq!(DROPPED.load(Relaxed) - d0, 256);
    assert_eq!(POLICY_DROPPED.load(Relaxed) - p0, 256);
    FORCE.store(0, Relaxed);
}

#[test]
fn non_policy_drop_is_counted_immediately_without_batch_flush() {
    let _serial = crate::test_serial::lock();
    FORCE.store(0x100 | u64::from(MERGE | MEMO | BATCH | QUICK), Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    crate::frame::test_advance();
    let list = 0x7c_0000usize;
    let buffers: Vec<usize> = (0..2).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
    fill(list, SHAPE, 1, &buffers);
    book_lock().set_pipeline(list, "deadbeef00001234", Bound::Pending);
    let before_np = NON_POLICY_DROPPED.load(Relaxed);
    let before_p = {
        drop_fast::flush_local();
        POLICY_DROPPED.load(Relaxed)
    };
    on_dispatch(list);
    assert_eq!(NON_POLICY_DROPPED.load(Relaxed) - before_np, 1, "counted immediately, unbatched");
    drop_fast::flush_local();
    assert_eq!(POLICY_DROPPED.load(Relaxed) - before_p, 0, "pending drop is not a policy drop");
    // No slot is made by asking; a process that made no pipeline yet has no map at all.
    assert!(matches!(crate::pipeline::compute::slot_state("deadbeef00001234"), "missing" | "no_map"));
    crate::list::roots::clear_list(list as crate::object::This);
    FORCE.store(0, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}
