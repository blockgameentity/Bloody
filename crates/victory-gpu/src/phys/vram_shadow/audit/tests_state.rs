//! What the audit remembers: the log caps, the frame roll, the watched views and their consumers.

use super::state::{
    AUDIT_ALL_LOG_LIMIT, AllState, CLASS_CHANGES_PER_VIEW, CONSUMERS_PER_VIEW_LIMIT, Consumer, LineBudget, LogDecision, MAX_SUPPRESSED_KEYS,
    MAX_WATCHED_PER_FRAME, Rec, SUMMARY_VIEWS,
};
use super::{Class, is_cpu_read_kernel};

const CULL: &str = "5c2aea34de44d827";
const CULL_LABEL: &str = "5c2aea34de44d827(Cull:CS)";
const READBACK: &str = "4af2ea470b24d1b9";
const READBACK_LABEL: &str = "4af2ea470b24d1b9(grass_batch:CS_BatchReadback)";

fn rec(host: u64, len: u64) -> Rec {
    Rec { root: 0, slot: 185, host, len, class: Class::Host, written: true, cpu_read: false }
}

fn see(st: &mut AllState, frame: u64, r: Rec) -> LogDecision {
    st.record_view(frame, CULL, CULL_LABEL, r).0
}

fn dispatch<'a>(hash: &'a str, label: &'a str) -> Consumer<'a> {
    Consumer { kind: 1, by: "dispatch", hash, label }
}

fn draw(label: &str) -> Consumer<'_> {
    Consumer { kind: 2, by: "draw", hash: "", label }
}

/// How many consumer lines `who` reading `reads` gives.
fn lines(st: &mut AllState, frame: u64, who: Consumer, reads: &[(u64, u64)]) -> usize {
    st.match_consumer(frame, who, reads, &[]).0.len()
}

#[test]
fn a_line_budget_is_for_the_whole_run() {
    let b = LineBudget::new("test", 3);
    assert_eq!((0..10).filter(|_| b.take()).count(), 3);
    assert_eq!(b.dropped(), 7);
}

#[test]
fn views_are_logged_up_to_the_limit_per_kernel_then_counted() {
    let mut st = AllState::new();
    let limit = AUDIT_ALL_LOG_LIMIT as u64;
    for i in 0..limit {
        let d = see(&mut st, 10, rec(0x4000_0000 + i * 64, 64));
        assert_eq!(d, LogDecision::Log { addrs_this_frame: i as usize + 1, changed: false });
    }
    for i in 0..36 {
        let d = see(&mut st, 10, rec(0x4000_0000 + (limit + i) * 64, 64));
        assert_eq!(d, LogDecision::Suppress { first_bound: i == 0, suppressed_views: i + 1, suppressed_hits: i + 1 });
    }
    // A suppressed view seen again is a hit, not another view.
    let again = see(&mut st, 10, rec(0x4000_0000 + 80 * 64, 64));
    assert_eq!(again, LogDecision::Suppress { first_bound: false, suppressed_views: 36, suppressed_hits: 37 });
    assert_eq!(see(&mut st, 10, rec(0x4000_0000, 64)), LogDecision::Repeat);

    // Another kernel has its own limit.
    let (other, _) = st.record_view(10, "e72257eabafce4b8", "e72257eabafce4b8(Other:CS)", rec(0x5000_0000, 32));
    assert_eq!(other, LogDecision::Log { addrs_this_frame: 1, changed: false });

    // The next frame counts addresses anew and keeps the limit.
    let (next, sums) = st.record_view(11, CULL, CULL_LABEL, rec(0x6000_0000, 64));
    assert!(sums.iter().any(|s| s.contains("shadow-audit-frame|5c2aea34de44d827") && s.contains("0:185=100")), "{sums:?}");
    assert_eq!(next, LogDecision::Suppress { first_bound: false, suppressed_views: 37, suppressed_hits: 38 });
    assert_eq!(st.kernels[CULL].frame_addrs[&(0, 185)].addrs.len(), 1);
}

#[test]
fn suppressed_views_are_not_counted_twice_once_the_keys_are_full() {
    let mut st = AllState::new();
    let all = (AUDIT_ALL_LOG_LIMIT + MAX_SUPPRESSED_KEYS) as u64;
    for i in 0..all {
        see(&mut st, 1, rec(0x4000_0000 + i * 64, 64));
    }
    let most = MAX_SUPPRESSED_KEYS as u64;
    for n in 1..=5 {
        let d = see(&mut st, 1, rec(0x4000_0000 + all * 64, 64));
        assert_eq!(d, LogDecision::Suppress { first_bound: false, suppressed_views: most, suppressed_hits: most + n });
    }
    let sums = st.roll_frame(2).expect("a later frame");
    assert!(sums.iter().any(|s| s.contains("suppressed_views>=4096|")), "{sums:?}");
}

#[test]
fn class_changes_are_logged_up_to_a_limit_per_view() {
    let mut st = AllState::new();
    let mut logged = 0;
    let mut capped = 0;
    for i in 0..100 {
        let class = if i % 2 == 0 { Class::Host } else { Class::Tile };
        match see(&mut st, i, Rec { class, ..rec(0x4000_0000, 64) }) {
            LogDecision::Log { changed: true, .. } => logged += 1,
            LogDecision::ChangeCapped => capped += 1,
            LogDecision::Log { changed: false, .. } => assert_eq!(i, 0),
            d => panic!("{d:?}"),
        }
    }
    assert_eq!((logged, capped), (CLASS_CHANGES_PER_VIEW, 99 - CLASS_CHANGES_PER_VIEW));
}

#[test]
fn a_late_thread_does_not_roll_the_frame_back() {
    let mut st = AllState::new();
    see(&mut st, 8, rec(0x7000_1000, 128));
    assert!(st.roll_frame(7).is_none());
    assert_eq!(see(&mut st, 7, rec(0x7000_9000, 128)), LogDecision::Late);
    assert_eq!(lines(&mut st, 7, draw("late"), &[(0x7000_1000, 128)]), 0);
    // The watches of frame 8 are still there, and only those.
    assert_eq!((st.frame, st.watched.len()), (8, 1));
    assert_eq!(lines(&mut st, 8, draw("in time"), &[(0x7000_1000, 128)]), 1);
}

#[test]
fn the_next_frame_forgets_the_watched_views() {
    let mut st = AllState::new();
    see(&mut st, 7, rec(0x7000_1000, 128));
    assert_eq!(lines(&mut st, 7, draw("d"), &[(0x7000_1000, 128)]), 1);
    let (hits, sums) = st.match_consumer(8, draw("other"), &[(0x7000_1000, 128)], &[]);
    assert!(hits.is_empty());
    assert!(sums.iter().any(|s| s.contains("shadow-audit-frame-view|5c2aea34de44d827") && s.contains("consumers=1|")), "{sums:?}");
}

#[test]
fn an_address_past_the_log_limit_is_still_watched() {
    let mut st = AllState::new();
    // A new address every frame: the 64 logged views are used up long before.
    for i in 0..200 {
        see(&mut st, i, rec(0x4000_0000 + i * 4096, 4096));
    }
    assert_eq!(lines(&mut st, 199, draw("d"), &[(0x4000_0000 + 199 * 4096, 16)]), 1);
}

#[test]
fn a_full_watch_replaces_the_oldest_view() {
    let mut st = AllState::new();
    let n = MAX_WATCHED_PER_FRAME as u64;
    for i in 0..n + 2 {
        see(&mut st, 1, rec(0x4000_0000 + i * 4096, 4096));
    }
    assert_eq!(st.watched.len(), MAX_WATCHED_PER_FRAME);
    let read = |st: &mut AllState, i: u64| {
        let who = format!("draw {i}");
        lines(st, 1, draw(&who), &[(0x4000_0000 + i * 4096, 4096)])
    };
    assert_eq!([0, 1, 2, n, n + 1].map(|i| read(&mut st, i)), [0, 0, 1, 1, 1]);
}

#[test]
fn consumers_are_logged_once_a_run_whatever_the_frame_or_the_address() {
    let mut st = AllState::new();
    let mut logged = 0;
    for frame in 0..50 {
        let host = 0x7000_0000 + frame * 4096;
        see(&mut st, frame, rec(host, 128));
        for i in 0..2 * CONSUMERS_PER_VIEW_LIMIT {
            logged += lines(&mut st, frame, draw(&format!("consumer {i}")), &[(host, 16)]);
        }
        assert_eq!(st.watched[0].consumers.len(), CONSUMERS_PER_VIEW_LIMIT);
        assert_eq!(st.watched[0].suppressed_consumers, CONSUMERS_PER_VIEW_LIMIT as u64);
    }
    assert_eq!(logged, CONSUMERS_PER_VIEW_LIMIT);
}

#[test]
fn a_summary_names_a_limited_number_of_views() {
    let mut st = AllState::new();
    for i in 0..100 {
        see(&mut st, 1, Rec { cpu_read: true, ..rec(0x4000_0000 + i * 4096, 4096) });
    }
    let sums = st.roll_frame(2).expect("a later frame");
    assert_eq!(sums.iter().filter(|s| s.starts_with("shadow-audit-frame-view|")).count(), SUMMARY_VIEWS);
}

#[test]
fn a_kernel_is_not_a_consumer_of_its_own_inputs_or_rewrites() {
    let mut st = AllState::new();
    // An input bound again by the next dispatch of the kernel: nothing was produced, nothing is watched.
    see(&mut st, 1, Rec { slot: 2, written: false, ..rec(0x7000_0000, 256) });
    assert!(st.watched.is_empty());
    assert_eq!(lines(&mut st, 1, dispatch(CULL, CULL_LABEL), &[(0x7000_0000, 256)]), 0);

    // A readback kernel that writes its own output again is no reader of it; another one's write is told.
    st.record_view(1, READBACK, READBACK_LABEL, Rec { cpu_read: true, ..rec(0x7100_0000, 256) });
    let own = st.match_consumer(1, dispatch(READBACK, READBACK_LABEL), &[], &[(0x7100_0000, 256)]).0;
    assert!(own.is_empty());
    let other = st.match_consumer(1, dispatch("9de9cd3400000000", "other"), &[], &[(0x7100_0000, 256)]).0;
    assert_eq!((other.len(), other[0].access, other[0].same_kernel), (1, "write_cpu_read", false));

    // A later dispatch of the kernel that reads what an earlier one wrote is a real consumer, and says whose.
    see(&mut st, 1, rec(0x7200_0000, 256));
    let chained = st.match_consumer(1, dispatch(CULL, CULL_LABEL), &[(0x7200_0000, 64)], &[]).0;
    assert_eq!((chained.len(), chained[0].same_kernel), (1, true));
}

#[test]
fn readers_are_matched_by_overlap_and_a_readback_kernel_marks_the_view() {
    let mut st = AllState::new();
    see(&mut st, 7, rec(0x7000_1000, 128));
    assert_eq!(lines(&mut st, 7, draw("beside"), &[(0x7000_2000, 64)]), 0);

    let args = Consumer { kind: 3, by: "indirect_dispatch_args", hash: "", label: "cs:next" };
    let (hits, _) = st.match_consumer(7, args, &[(0x7000_1040, 12)], &[]);
    assert_eq!(hits.len(), 1);
    assert_eq!((hits[0].root, hits[0].slot, hits[0].range, hits[0].access, hits[0].cpu_read), (0, 185, (0x7000_1040, 12), "read", false));
    assert_eq!(lines(&mut st, 7, args, &[(0x7000_1040, 12)]), 0, "said once");

    assert!(is_cpu_read_kernel(READBACK, "4af2ea470b24d1b9(other)"));
    assert!(is_cpu_read_kernel("0000000000000000", "0000000000000000(grass_batch:CS_BatchReadback)"));
    assert!(!is_cpu_read_kernel(CULL, CULL_LABEL));
    let (hits, _) = st.match_consumer(7, dispatch(READBACK, READBACK_LABEL), &[(0x7000_1000, 128)], &[]);
    assert_eq!((hits.len(), hits[0].cpu_read), (1, true));
}
