use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use parking_lot::Mutex;

use super::super::async_queue::Queue;
use super::super::hot_pipelines::Entry;
use super::*;

#[test]
fn a_lane_is_stuck_only_when_every_worker_is_in_a_job_past_the_threshold() {
    assert_eq!(
        all_stuck([], 5_000, 1_000),
        None,
        "a lane with no workers is never stuck"
    );
    assert_eq!(
        all_stuck([1_000, 0], 5_000, 1_000),
        None,
        "an idle worker can take the job itself"
    );
    assert_eq!(
        all_stuck([1_000, 4_500], 5_000, 1_000),
        None,
        "one worker started 500 ms ago"
    );
    assert_eq!(
        all_stuck([1_000, 3_500], 5_000, 1_000),
        Some(1_500),
        "the least-busy worker's time"
    );
    assert_eq!(
        all_stuck([4_000], 5_000, 1_000),
        Some(1_000),
        "the threshold itself counts"
    );
}

#[test]
fn borrowers_are_foreground_lanes_without_permits_and_never_their_own_donor() {
    for lane in [
        Lane::FastGraphics,
        Lane::Lighting,
        Lane::Graphics,
        Lane::GiantGraphics,
        Lane::Compute,
        Lane::BigCompute,
    ] {
        assert!(is_borrower(lane), "{lane:?}");
        assert!(
            donors_for(lane).all(|d| d != lane),
            "{lane:?} borrows from itself"
        );
    }
    for lane in [Lane::GiantCompute, Lane::Background, Lane::Warm] {
        assert!(!is_borrower(lane), "{lane:?}");
    }
    assert_eq!(
        donors_for(Lane::Graphics).next(),
        Some(Lane::Lighting),
        "lighting is looked at first"
    );
    assert!(donors_for(Lane::Compute).all(|d| matches!(
        d,
        Lane::Lighting | Lane::FastGraphics | Lane::Graphics | Lane::GiantGraphics
    )));
}

#[test]
fn a_backlog_wakes_the_idle_borrowers_of_the_other_lanes_only() {
    assert!(!should_nudge(backlog_threshold() - 1), "below the backlog nobody is woken");
    assert!(should_nudge(backlog_threshold()), "at the backlog the other lanes look now");
    for donor in DONORS {
        let woken: Vec<Lane> = nudge_targets(donor).collect();
        assert!(!woken.contains(&donor), "{donor:?} is not woken by its own backlog");
        assert!(woken.iter().all(|&l| is_borrower(l)), "{woken:?}");
        assert!(woken.contains(&Lane::Compute) && woken.contains(&Lane::BigCompute), "compute lanes borrow too");
    }
    assert!(!nudge_targets(Lane::Graphics).any(|l| l == Lane::Link), "the link lane never takes imports");
    assert!(!is_borrower(Lane::Link));
}

#[test]
fn the_poll_is_short_by_default() {
    assert_eq!(poll(), Duration::from_millis(50), "was 200 ms before w208");
}

#[test]
fn a_busy_mark_is_set_while_a_job_runs_and_cleared_after() {
    let _serial = crate::test_serial::lock();
    board(Lane::Lighting, 2);
    let row = || {
        BOARD[Lane::Lighting.index()]
            .get()
            .expect("row")
            .iter()
            .map(|w| w.load(Relaxed))
            .collect::<Vec<_>>()
    };
    assert_eq!(row(), [0, 0]);
    {
        let _a = Busy::enter(Lane::Lighting, 0);
        let _b = Busy::enter(Lane::Lighting, 1);
        assert!(row().iter().all(|&at| at > 0));
        let now = now_ms() + 2_000;
        assert!(
            all_stuck(row(), now, 1_000).is_some(),
            "both in a job for 2 s"
        );
        assert_eq!(
            stuck_for(Lane::Lighting, now_ms()),
            None,
            "not yet past the default 1 s"
        );
    }
    assert_eq!(row(), [0, 0], "dropped: idle again");
    let _outside = Busy::enter(Lane::Lighting, 7);
}

fn tagged(order: &Arc<Mutex<Vec<&'static str>>>, tag: &'static str) -> Box<dyn FnOnce() + Send> {
    let order = Arc::clone(order);
    Box::new(move || order.lock().push(tag))
}

/// The borrowing worker takes the best-scored cheap job and leaves the rest
/// in the donor's own order.
#[test]
fn only_cheap_jobs_are_borrowed_best_first_and_the_rest_stay() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut q = Queue::default();
    q.push_graphics(900, None, false, tagged(&order, "cold-small"));
    q.push_graphics(5_000, None, true, tagged(&order, "cheap-big"));
    let wanted = Arc::new(AtomicU64::new(64));
    q.push_graphics(5_000, Some(wanted), true, tagged(&order, "cheap-wanted"));
    q.push_graphics(3_000, None, true, tagged(&order, "cheap-small"));
    q.pop_cheap().expect("a cheap job")();
    q.pop_cheap().expect("a cheap job")();
    q.pop_cheap().expect("a cheap job")();
    assert!(q.pop_cheap().is_none(), "a cold build is never borrowed");
    assert_eq!(q.len(), 1);
    q.pop().expect("the donor still has its own job")();
    assert_eq!(
        *order.lock(),
        ["cheap-wanted", "cheap-small", "cheap-big", "cold-small"]
    );
}

/// The whole decision on a model of b11: lighting's two workers stuck 3 s in
/// the driver, 159 cheap `TL_PS_*` builds queued; an idle worker of another
/// lane drains them while lighting stays stuck.
#[test]
fn an_idle_worker_drains_a_stuck_lanes_cheap_queue() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut lighting = Queue::default();
    for _ in 0..159 {
        lighting.push_graphics(1_000_000, None, true, tagged(&order, "tl_ps"));
    }
    lighting.push_graphics(1_000_000, None, false, tagged(&order, "cold"));
    let started = [1_000u64, 1_200];
    let now = 4_200;
    let mut borrowed = 0;
    while all_stuck(started, now, 1_000).is_some() {
        let Some(job) = lighting.pop_cheap() else {
            break;
        };
        job();
        borrowed += 1;
    }
    assert_eq!(borrowed, 159);
    assert_eq!(
        lighting.len(),
        1,
        "the cold build waits for lighting's own workers"
    );
    assert_eq!(
        all_stuck([1_000, 0], now, 1_000),
        None,
        "a lighting worker back: borrowing stops"
    );
}

#[test]
fn the_warm_book_gives_graphics_tokens_only() {
    let g = Entry::Graphics {
        color: vec![97],
        depth: None,
        topology: 3,
        elements: vec![],
        shaders: vec![
            ("vertex".into(), "5fdfc8d9993a7b3b".into()),
            ("pixel".into(), "a65d3d1c7388e353".into()),
        ],
        dual: false,
    };
    let c = Entry::Compute {
        hash: "0123456789abcdef".into(),
    };
    let text = format!("{}\n{}\nnot a token\n", g.format(), c.format());
    let set = super::super::known_hot::parse_tokens(&text);
    assert_eq!(set.len(), 1);
    assert!(set.contains(&g.format()));
}

/// `b15`: 106 cheap `TL_PS_*` hits on a lane whose two workers each took ~200 ms
/// (under the stuck threshold) were never borrowed. A deep cheap queue alone
/// makes the lane a donor; cold jobs and shallow queues do not.
#[test]
fn a_deep_cheap_queue_is_a_donor_without_stuck_workers() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut q = Queue::default();
    for _ in 0..5 {
        q.push_graphics(1_000, None, true, tagged(&order, "hit"));
    }
    for _ in 0..40 {
        q.push_graphics(1_000, None, false, tagged(&order, "cold"));
    }
    assert_eq!(q.cheap_len(), 5);
    assert!(!backlogged(q.cheap_len(), 6), "5 hits are served by the lane itself");
    q.push_graphics(1_000, None, true, tagged(&order, "hit"));
    assert!(backlogged(q.cheap_len(), 6));
    assert!(!backlogged(1_000, 0), "0 = only stuck lanes");
    assert_eq!(all_stuck([4_000u64, 4_000], 4_200, 250), None, "200 ms into a job: not stuck");
    while backlogged(q.cheap_len(), 3) {
        q.pop_cheap().expect("a hit")();
    }
    assert_eq!(q.cheap_len(), 2);
}
