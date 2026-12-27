//! w1: parallel compute scaling. One task per item, forked in index order; results are folded
//! in index order.

use crate::common::{fold, spin, Pool, Region, Took};

const ITEMS: u64 = 1024;
const SKEW_STEPS: u64 = 48;
/// The triangle's mean item, so both shapes total `ITEMS * BALANCED_STEPS` steps.
const BALANCED_STEPS: u64 = 24_552;

fn steps(skewed: bool, i: u64) -> u64 {
    if skewed {
        i * SKEW_STEPS
    } else {
        BALANCED_STEPS
    }
}

#[cfg(feature = "rt")]
fn rayon_run(threads: usize, skewed: bool) -> (u64, Took) {
    use std::sync::atomic::{AtomicU64, Ordering};
    let mut region = Region::begin();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    region.built();
    let out: Vec<AtomicU64> = (0..ITEMS).map(|_| AtomicU64::new(0)).collect();
    pool.scope(|s| {
        for i in 0..ITEMS {
            let out = &out;
            s.spawn(move |_| {
                out[i as usize].store(spin(i + 1, steps(skewed, i)), Ordering::Relaxed)
            });
        }
    });
    let acc = out
        .iter()
        .fold(0, |acc, v| fold(acc, v.load(Ordering::Relaxed)));
    (acc, region.end())
}

#[cfg(not(feature = "rt"))]
fn rayon_run(_: usize, _: bool) -> (u64, Took) {
    unreachable!()
}

fn std_run(threads: usize, skewed: bool) -> (u64, Took) {
    let mut region = Region::begin();
    let pool = Pool::start(threads);
    region.built();
    let slots: Vec<_> = (0..ITEMS)
        .map(|i| pool.fork(move || spin(i + 1, steps(skewed, i))))
        .collect();
    let acc = slots.iter().fold(0, |acc, slot| fold(acc, pool.join(slot)));
    let took = region.end();
    pool.stop();
    (acc, took)
}

pub fn run(rt: bool, threads: usize, skewed: bool) -> String {
    let (checksum, took) = if rt {
        rayon_run(threads, skewed)
    } else {
        std_run(threads, skewed)
    };
    format!(
        "{} tasks={ITEMS} steps={} checksum={checksum}",
        took.fields(),
        ITEMS * BALANCED_STEPS
    )
}
