//! w8: fork flood. Two bursts of 50,000 tiny tasks, spawned in index order and folded in index
//! order, with 200 ms of idle between them so the second burst meets a parked scheduler.

use crate::common::{fold, spin, Pool, Region, Took};
use std::time::Duration;

const TASKS: u64 = 50_000;
const STEPS: u64 = 32;
const IDLE_NS: u64 = 200_000_000;

struct Flood {
    checksum: u64,
    burst1: Took,
    burst2: Took,
    /// Process CPU time spent across the idle gap, when the scheduler has nothing to run.
    idle_cpu: u64,
}

/// Runs `burst` twice around the idle gap. The first burst's region starts before `build`.
fn flood<S>(
    build: impl FnOnce() -> S,
    burst: impl Fn(&S, u64) -> u64,
    stop: impl FnOnce(S),
) -> Flood {
    let mut region = Region::begin();
    let scheduler = build();
    region.built();
    let first = burst(&scheduler, 0);
    let burst1 = region.end();
    std::thread::sleep(Duration::from_nanos(IDLE_NS));
    let resumed = Region::begin();
    let second = burst(&scheduler, TASKS);
    let burst2 = resumed.end();
    stop(scheduler);
    Flood {
        checksum: fold(fold(0, first), second),
        idle_cpu: resumed.cpu - region.cpu - burst1.cpu,
        burst1,
        burst2,
    }
}

#[cfg(feature = "rt")]
fn tokio_run(threads: usize) -> Flood {
    async fn burst(base: u64) -> u64 {
        let jobs: Vec<_> = (0..TASKS)
            .map(|i| tokio::spawn(async move { spin(base + i + 1, STEPS) }))
            .collect();
        let mut acc = 0;
        for job in jobs {
            acc = fold(acc, job.await.unwrap());
        }
        acc
    }
    flood(
        || crate::common::tokio_runtime(threads),
        // Run the coordinator inside the worker pool so the caller thread stays parked and does not add a (T+1)th active CPU.
        |rt, base| rt.block_on(rt.spawn(burst(base))).unwrap(),
        drop,
    )
}

#[cfg(not(feature = "rt"))]
fn tokio_run(_: usize) -> Flood {
    unreachable!()
}

fn std_run(threads: usize) -> Flood {
    let burst = |pool: &std::sync::Arc<Pool>, base: u64| {
        let slots: Vec<_> = (0..TASKS)
            .map(|i| pool.fork(move || spin(base + i + 1, STEPS)))
            .collect();
        slots.iter().fold(0, |acc, slot| fold(acc, pool.join(slot)))
    };
    flood(|| Pool::start(threads), burst, |pool| pool.stop())
}

pub fn run(rt: bool, threads: usize) -> String {
    let f = if rt {
        tokio_run(threads)
    } else {
        std_run(threads)
    };
    format!(
        "setup_ns={} tasks={} elapsed_ns={} cpu_ns={} idle_cpu_ns={} burst1_ns={} burst2_ns={} checksum={}",
        f.burst1.setup,
        TASKS * 2,
        f.burst1.wall + f.burst2.wall,
        f.burst1.cpu + f.burst2.cpu,
        f.idle_cpu,
        f.burst1.wall,
        f.burst2.wall,
        f.checksum
    )
}
