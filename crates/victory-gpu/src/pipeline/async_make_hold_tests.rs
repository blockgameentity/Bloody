//! Compute lanes held back, and giant jobs without a permit (split from `async_make_tests.rs`).

use std::sync::atomic::AtomicU64;

use super::*;

/// Compute workers pop nothing while a hold is up, graphics workers do, and
/// the queued compute job runs once the hold is dropped.
#[test]
fn a_compute_hold_keeps_the_compute_lanes_from_popping() {
    let _serial = crate::test_serial::lock();
    let hold = hold_compute();
    let (tx, rx) = std::sync::mpsc::channel();
    let tx2 = tx.clone();
    submit_to(Lane::Compute, Box::new(move || tx.send("compute").expect("receiver")));
    submit(Box::new(move || tx2.send("graphics").expect("receiver")));
    let wait = std::time::Duration::from_secs(10);
    assert_eq!(rx.recv_timeout(wait).expect("graphics runs"), "graphics");
    assert!(
        rx.recv_timeout(std::time::Duration::from_millis(300)).is_err(),
        "a held compute lane ran a job"
    );
    drop(hold);
    assert_eq!(rx.recv_timeout(wait).expect("compute runs after"), "compute");
}

/// With every giant permit taken, `GiantCompute` workers pass over the jobs
/// that need one (they used to pop them and sit in `giant_permit::acquire`, all
/// four of them) and a 0.5-1 MiB job queued behind them still runs.
#[test]
fn giant_permit_jobs_never_hold_a_worker_a_smaller_job_could_use() {
    use super::super::giant_permit;
    let _serial = crate::test_serial::lock();
    if !giant_permit::pop_reserving() {
        return;
    }
    giant_permit::set_max_parallel(1);
    // The only permit, held as a running 30-minute giant would.
    let Some(running) = giant_permit::try_acquire() else {
        giant_permit::set_max_parallel(0);
        return;
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let wanted = Arc::new(AtomicU64::new(1));
    let giants = Lane::GiantCompute.workers() + 2;
    for n in 0..giants {
        let tx = tx.clone();
        let job = Box::new(move || {
            let _permit = giant_permit::acquire();
            let _ = tx.send("giant");
        });
        submit_permit_job(Lane::GiantCompute, 1_500_000 + n, Arc::clone(&wanted), true, job);
    }
    let mid = Box::new(move || {
        let _ = tx.send("mid");
    });
    submit_permit_job(Lane::GiantCompute, 3_000_000, Arc::clone(&wanted), false, mid);
    let first = rx.recv_timeout(std::time::Duration::from_secs(5));
    drop(running);
    assert_eq!(first, Ok("mid"), "the smaller job ran while every permit was taken");
    for _ in 0..giants {
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(10)), Ok("giant"));
    }
    giant_permit::set_max_parallel(0);
}
