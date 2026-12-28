use super::*;

const COMPUTE: u64 = 0xc;
const DETILE: u64 = 0xd;

#[derive(Default)]
struct Lanes {
    order: LaneOrder,
    sync: TransferSync,
}

impl Lanes {
    fn compute(&self, value: u64) -> Points {
        let mut waits = Points::new();
        self.order.compute(&self.sync, Some((COMPUTE, value)), |w| { waits = w.clone(); Ok(()) }).unwrap();
        waits
    }

    fn rewrite(&self, value: u64) -> Option<Point> {
        let mut wait = None;
        self.order.rewrite(&self.sync, (DETILE, value), |w| { wait = w; Ok(()) }).unwrap();
        wait
    }
}

#[test]
fn a_rewrite_waits_for_the_compute_work_before_it_and_compute_after_it_waits_for_the_rewrite() {
    let l = Lanes::default();
    assert_eq!(l.rewrite(1), None, "the compute queue was given nothing yet");
    assert_eq!(l.compute(1).as_slice(), [(DETILE, 1)]);
    assert!(l.compute(2).is_empty(), "waited for already");
    assert_eq!(l.rewrite(2), Some((COMPUTE, 2)), "the newest covers the earlier one");
    assert_eq!(l.rewrite(3), None, "the primary queue is behind it already");
    assert_eq!(l.compute(3).as_slice(), [(DETILE, 3)]);
    assert_eq!(l.rewrite(4), Some((COMPUTE, 3)));
}

#[test]
fn a_failed_submission_leaves_every_wait_owed_and_promises_nothing() {
    let l = Lanes::default();
    l.compute(1);
    assert!(l.order.rewrite(&l.sync, (DETILE, 1), |_| Err("lost".into())).is_err());
    assert!(l.sync.primary_pending().is_empty(), "no compute submission may wait for a value nobody signals");
    assert_eq!(l.rewrite(1), Some((COMPUTE, 1)), "the wait is still owed");
    assert!(l.order.compute(&l.sync, Some((COMPUTE, 2)), |_| Err("lost".into())).is_err());
    assert_eq!(l.rewrite(2), None, "and none waits for the failed compute value");
    assert_eq!(l.compute(2).as_slice(), [(DETILE, 2)]);
}

#[test]
fn compute_work_without_a_separate_queue_asks_nothing_of_a_rewrite() {
    let l = Lanes::default();
    l.order.compute(&l.sync, None, |_| Ok(())).unwrap();
    assert_eq!(l.rewrite(1), None);
}

/// Two threads submit on two queues as fast as they can. Whatever the interleaving, each pair of a compute
/// submission and a rewrite is ordered by a wait one way or the other, and every wait names submitted work.
#[test]
fn every_compute_submission_and_every_rewrite_are_ordered_under_a_race() {
    const N: u64 = 400;
    let l = Lanes::default();
    // `after[v - 1]`: the newest value of the other queue that submission `v` runs behind.
    let (mut compute_after, mut rewrite_after) = (Vec::new(), Vec::new());
    std::thread::scope(|s| {
        let c = s.spawn(|| {
            let mut seen = 0;
            (1..=N).map(|v| {
                for (semaphore, value) in l.compute(v) {
                    assert_eq!(semaphore, DETILE);
                    seen = seen.max(value);
                }
                if v % 7 == 0 { std::thread::yield_now(); }
                seen
            }).collect::<Vec<u64>>()
        });
        let r = s.spawn(|| {
            let mut seen = 0;
            (1..=N).map(|v| {
                if let Some((semaphore, value)) = l.rewrite(v) {
                    assert_eq!(semaphore, COMPUTE);
                    seen = seen.max(value);
                }
                if v % 5 == 0 { std::thread::yield_now(); }
                seen
            }).collect::<Vec<u64>>()
        });
        compute_after = c.join().unwrap();
        rewrite_after = r.join().unwrap();
    });
    for c in 1..=N {
        for r in 1..=N {
            let compute_first = rewrite_after[r as usize - 1] >= c;
            let rewrite_first = compute_after[c as usize - 1] >= r;
            assert!(compute_first != rewrite_first, "compute {c} and rewrite {r}: unordered, or a cycle");
        }
    }
}
