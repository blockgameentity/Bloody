//! w3: compute mixed with a real blocking system call. Every task alternates a short compute
//! burst with a 200 us blocking sleep; Tokio tasks hand the sleep to `spawn_blocking`.

use crate::common::{fold, spin, Region, Took};
use std::time::Duration;

const TASKS: u64 = 256;
const ROUNDS: u64 = 8;
const STEPS: u64 = 8192;
const SLEEP_NS: u64 = 200_000;

#[cfg(feature = "rt")]
fn tokio_run(threads: usize) -> (u64, Took) {
    let mut region = Region::begin();
    let rt = crate::common::tokio_runtime(threads);
    region.built();
    let acc = rt.block_on(async {
        let jobs: Vec<_> = (0..TASKS)
            .map(|t| {
                tokio::spawn(async move {
                    let mut x = t + 1;
                    for _ in 0..ROUNDS {
                        x = spin(x, STEPS);
                        tokio::task::spawn_blocking(|| {
                            std::thread::sleep(Duration::from_nanos(SLEEP_NS))
                        })
                        .await
                        .unwrap();
                    }
                    x
                })
            })
            .collect();
        let mut acc = 0;
        for job in jobs {
            acc = fold(acc, job.await.unwrap());
        }
        acc
    });
    (acc, region.end())
}

#[cfg(not(feature = "rt"))]
fn tokio_run(_: usize) -> (u64, Took) {
    unreachable!()
}

fn std_run() -> (u64, Took) {
    let region = Region::begin();
    let jobs: Vec<_> = (0..TASKS)
        .map(|t| {
            std::thread::spawn(move || {
                let mut x = t + 1;
                for _ in 0..ROUNDS {
                    x = spin(x, STEPS);
                    std::thread::sleep(Duration::from_nanos(SLEEP_NS));
                }
                x
            })
        })
        .collect();
    let acc = jobs
        .into_iter()
        .fold(0, |acc, job| fold(acc, job.join().unwrap()));
    (acc, region.end())
}

pub fn run(rt: bool, threads: usize) -> String {
    let (checksum, took) = if rt { tokio_run(threads) } else { std_run() };
    format!(
        "{} tasks={TASKS} blocked_ns={} checksum={checksum}",
        took.fields(),
        TASKS * ROUNDS * SLEEP_NS
    )
}
