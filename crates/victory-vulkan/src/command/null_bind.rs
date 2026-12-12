//! "a null host pipeline was bound" without a log line per bind.
//!
//! Every bind of a pipeline that is not made yet (async compiling, refused) reached the recorder as
//! a WARN: ~190 lines per frame on a world load (`b10`: 8,759 in ~10 s), each formatted twice (stderr
//! and `VICTORY_LOG_FILE`) and written with two syscalls on the thread that records the submission.
//! Now the line carries the running count of its bind point (`n=`) and is written for the first
//! [`FIRST`] binds of each point and then at most once per [`EVERY_MS`] ms per point, so a reader
//! that sums the `n=` deltas (the soak's `null_binds`, triage, milestones) gets the same totals and
//! one line per second keeps the per-window counts.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

/// Lines written per bind point before the rate limit starts.
pub const FIRST: u64 = 64;
/// At most one line per bind point in this many milliseconds after [`FIRST`].
pub const EVERY_MS: u64 = 1000;

/// `[graphics, compute, other]`: binds so far, and when the last line was written (ms since
/// [`epoch`], 0 = never).
static COUNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SAID_MS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn epoch() -> std::time::Instant {
    static E: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *E.get_or_init(std::time::Instant::now)
}

fn index(point: vk::PipelineBindPoint) -> usize {
    match point {
        vk::PipelineBindPoint::GRAPHICS => 0,
        vk::PipelineBindPoint::COMPUTE => 1,
        _ => 2,
    }
}

/// Whether bind number `n` (1-based) of a point whose last line was at `said_ms` (0 = never) is
/// written at `now_ms`: pure, for the tests.
pub(crate) fn due(n: u64, said_ms: u64, now_ms: u64) -> bool {
    n <= FIRST || said_ms == 0 || now_ms.saturating_sub(said_ms) >= EVERY_MS
}

/// One null bind at `point`: counted, and logged when [`due`].
pub(crate) fn bound(point: vk::PipelineBindPoint) {
    let i = index(point);
    let n = COUNT[i].fetch_add(1, Relaxed) + 1;
    // `+ 1`: 0 is "never" in `SAID_MS`.
    let now_ms = epoch().elapsed().as_millis() as u64 + 1;
    let said = SAID_MS[i].load(Relaxed);
    if !due(n, said, now_ms) {
        return;
    }
    // One writer per interval: a thread that loses the race leaves the line to the winner (its
    // bind is in the winner's `n` or the next line's).
    if n > FIRST && SAID_MS[i].compare_exchange(said, now_ms, Relaxed, Relaxed).is_err() {
        return;
    }
    if n <= FIRST {
        SAID_MS[i].store(now_ms, Relaxed);
    }
    tracing::warn!(bind_point = ?point, n, "a null host pipeline was bound: the bind is dropped");
}

/// Null binds so far, `[graphics, compute, other]`.
pub fn counts() -> [u64; 3] {
    [COUNT[0].load(Relaxed), COUNT[1].load(Relaxed), COUNT[2].load(Relaxed)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_binds_each_say_so_then_one_line_per_interval() {
        assert!((1..=FIRST).all(|n| due(n, 5, 6)));
        assert!(!due(FIRST + 1, 5, 6));
        assert!(!due(FIRST + 1, 5, 5 + EVERY_MS - 1));
        assert!(due(FIRST + 1, 5, 5 + EVERY_MS));
        assert!(due(FIRST + 9, 0, 1), "never said: say it");
    }

    #[test]
    fn counts_keep_every_bind_whether_logged_or_not() {
        let before = counts();
        for _ in 0..500 {
            bound(vk::PipelineBindPoint::COMPUTE);
        }
        bound(vk::PipelineBindPoint::GRAPHICS);
        let after = counts();
        assert!(after[1] - before[1] >= 500);
        assert!(after[0] - before[0] >= 1);
    }

    /// ns per null bind with the logging a run has (`victory_core::logging`: one fmt layer to
    /// stderr, one to `VICTORY_LOG_FILE`; both are files here), the old line per bind vs [`bound`].
    #[test]
    #[ignore = "timing: prints ns per null bind, old WARN per bind vs the rate-limited count"]
    fn bench_null_bind_logging() {
        use tracing_subscriber::layer::SubscriberExt;
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| std::fs::File::create(dir.path().join(name)).unwrap();
        let subscriber = tracing_subscriber::registry()
            .with(tracing_subscriber::fmt::layer().with_target(true).with_writer(std::sync::Mutex::new(file("stderr"))))
            .with(
                tracing_subscriber::fmt::layer()
                    .with_target(true)
                    .with_ansi(false)
                    .with_writer(std::sync::Mutex::new(file("log"))),
            );
        const N: u32 = 20_000;
        let (old, new) = tracing::subscriber::with_default(subscriber, || {
            let t = std::time::Instant::now();
            for _ in 0..N {
                let bind_point = vk::PipelineBindPoint::GRAPHICS;
                tracing::warn!(?bind_point, "a null host pipeline was bound: the bind is dropped");
            }
            let old = t.elapsed();
            let t = std::time::Instant::now();
            for _ in 0..N {
                bound(vk::PipelineBindPoint::GRAPHICS);
            }
            (old, t.elapsed())
        });
        println!(
            "null bind, one thread: line per bind {:.0} ns | counted {:.0} ns (per bind)",
            old.as_nanos() as f64 / f64::from(N),
            new.as_nanos() as f64 / f64::from(N)
        );
    }
}
