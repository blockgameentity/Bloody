//! w6: 64 tasks contend on one mutex around a tiny critical section. The guarded counter makes
//! the digest independent of which task wins each acquisition. Tokio tasks use Tokio's
//! task-parking mutex; the `std` flavor is 64 threads on `std::sync::Mutex`.

use crate::common::{mix, Region, Took};
use std::sync::Arc;

const TASKS: u64 = 64;
const ITERS: u64 = 20_000;

#[derive(Default)]
struct Counter {
    n: u64,
    acc: u64,
}

#[cfg(feature = "rt")]
fn tokio_run(threads: usize) -> (u64, u64, Took) {
    let shared = Arc::new(tokio::sync::Mutex::new(Counter::default()));
    let mut region = Region::begin();
    let rt = crate::common::tokio_runtime(threads);
    region.built();
    rt.block_on(async {
        let jobs: Vec<_> = (0..TASKS)
            .map(|_| {
                let shared = shared.clone();
                tokio::spawn(async move {
                    for _ in 0..ITERS {
                        let mut c = shared.lock().await;
                        c.n += 1;
                        c.acc ^= mix(c.n);
                    }
                })
            })
            .collect();
        for job in jobs {
            job.await.unwrap();
        }
    });
    let took = region.end();
    let c = shared.blocking_lock();
    (c.n, mix(c.acc ^ c.n), took)
}

#[cfg(not(feature = "rt"))]
fn tokio_run(_: usize) -> (u64, u64, Took) {
    unreachable!()
}

fn std_run() -> (u64, u64, Took) {
    let shared = Arc::new(std::sync::Mutex::new(Counter::default()));
    let region = Region::begin();
    let jobs: Vec<_> = (0..TASKS)
        .map(|_| {
            let shared = shared.clone();
            std::thread::spawn(move || {
                for _ in 0..ITERS {
                    let mut c = shared.lock().unwrap();
                    c.n += 1;
                    c.acc ^= mix(c.n);
                }
            })
        })
        .collect();
    for job in jobs {
        job.join().unwrap();
    }
    let took = region.end();
    let c = shared.lock().unwrap();
    (c.n, mix(c.acc ^ c.n), took)
}

pub fn run(rt: bool, threads: usize) -> String {
    let (ops, checksum, took) = if rt { tokio_run(threads) } else { std_run() };
    format!(
        "{} tasks={TASKS} ops={ops} checksum={checksum}",
        took.fields()
    )
}
