//! w7: wake lag under CPU hogs. Sixteen probes each follow an absolute 1 ms schedule (sleep
//! until the next deadline, record how late the wake was, compute for about 50 us) while `hogs`
//! tasks each run one unbroken compute loop of about 50 ms.

use crate::common::{fold, now_ns, pct, spin, Region, Took};
use std::time::Duration;

const PROBES: u64 = 16;
const PROBE_ITERS: u64 = 50;
const PERIOD_NS: u64 = 1_000_000;
const PROBE_STEPS: u64 = 15_000;
const HOG_STEPS: u64 = 15_000_000;

fn hog(h: u64) -> (u64, u64) {
    let begin = now_ns();
    let value = spin(1000 + h, HOG_STEPS);
    (value, now_ns() - begin)
}

/// One probe period: how long to sleep before `due`, if at all.
fn until(due: u64) -> Option<Duration> {
    let now = now_ns();
    (now < due).then(|| Duration::from_nanos(due - now))
}

/// Folded checksum, total hog time, unsorted probe lags, and the region they ran in.
type Joined = (u64, u64, Vec<u64>, Took);

fn fold_joined(hog_out: Vec<(u64, u64)>, probe_out: Vec<(u64, Vec<u64>)>) -> (u64, u64, Vec<u64>) {
    let mut acc = 0;
    let mut hog_ns = 0;
    for (value, ns) in hog_out {
        acc = fold(acc, value);
        hog_ns += ns;
    }
    let mut lags = Vec::with_capacity((PROBES * PROBE_ITERS) as usize);
    for (value, probe_lags) in probe_out {
        acc = fold(acc, value);
        lags.extend(probe_lags);
    }
    (acc, hog_ns, lags)
}

#[cfg(feature = "rt")]
fn tokio_run(threads: usize, hogs: u64) -> Joined {
    let mut region = Region::begin();
    let rt = crate::common::tokio_runtime(threads);
    region.built();
    rt.block_on(async {
        // The probes' schedule starts once the runtime exists, immediately before submission.
        let epoch = now_ns();
        let hog_jobs: Vec<_> = (0..hogs)
            .map(|h| tokio::spawn(async move { hog(h) }))
            .collect();
        let probe_jobs: Vec<_> = (0..PROBES)
            .map(|p| {
                tokio::spawn(async move {
                    let mut lags = Vec::with_capacity(PROBE_ITERS as usize);
                    let mut x = p + 1;
                    for k in 0..PROBE_ITERS {
                        let due = epoch + (k + 1) * PERIOD_NS;
                        if let Some(wait) = until(due) {
                            tokio::time::sleep(wait).await;
                        }
                        lags.push(now_ns().saturating_sub(due));
                        x = spin(x, PROBE_STEPS);
                    }
                    (x, lags)
                })
            })
            .collect();
        let mut hog_out = Vec::new();
        for job in hog_jobs {
            hog_out.push(job.await.unwrap());
        }
        let mut probe_out = Vec::new();
        for job in probe_jobs {
            probe_out.push(job.await.unwrap());
        }
        let (acc, hog_ns, lags) = fold_joined(hog_out, probe_out);
        // The region ends here, inside the runtime: folding matches Blood/Go/C; teardown and sort are excluded.
        (acc, hog_ns, lags, region.end())
    })
}

#[cfg(not(feature = "rt"))]
fn tokio_run(_: usize, _: u64) -> Joined {
    unreachable!()
}

fn std_run(hogs: u64) -> Joined {
    let region = Region::begin();
    let epoch = region.wall;
    let hog_jobs: Vec<_> = (0..hogs)
        .map(|h| std::thread::spawn(move || hog(h)))
        .collect();
    let probe_jobs: Vec<_> = (0..PROBES)
        .map(|p| {
            std::thread::spawn(move || {
                let mut lags = Vec::with_capacity(PROBE_ITERS as usize);
                let mut x = p + 1;
                for k in 0..PROBE_ITERS {
                    let due = epoch + (k + 1) * PERIOD_NS;
                    if let Some(wait) = until(due) {
                        std::thread::sleep(wait);
                    }
                    lags.push(now_ns().saturating_sub(due));
                    x = spin(x, PROBE_STEPS);
                }
                (x, lags)
            })
        })
        .collect();
    let hog_out = hog_jobs.into_iter().map(|j| j.join().unwrap()).collect();
    let probe_out = probe_jobs.into_iter().map(|j| j.join().unwrap()).collect();
    let (acc, hog_ns, lags) = fold_joined(hog_out, probe_out);
    (acc, hog_ns, lags, region.end())
}

pub fn run(rt: bool, threads: usize) -> String {
    let hogs = threads as u64;
    let (acc, hog_ns, mut lags, took) = if rt {
        tokio_run(threads, hogs)
    } else {
        std_run(hogs)
    };
    lags.sort_unstable();
    format!(
        "{} hogs={hogs} probes={PROBES} samples={} hog_ns={} lag_p50_ns={} lag_p99_ns={} lag_max_ns={} checksum={acc}",
        took.fields(),
        lags.len(),
        hog_ns / hogs,
        pct(&lags, 50),
        pct(&lags, 99),
        lags[lags.len() - 1]
    )
}
