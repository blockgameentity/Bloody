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
/// Maximum lifetime of an unconsumed intentional movie-skip credit (ms).
/// Ensures a discarded command list can never swallow a later genuine WARN.
pub const MOVIE_SKIP_TTL_MS: u64 = 2000;

/// `[graphics, compute, other]`: unexpected null binds so far, and when the
/// last WARN line was written (ms since [`epoch`], 0 = never).
static COUNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SAID_MS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Intentional `VICTORY_SKIP_MOVIE=all` graphics unbinds queued by the stream
/// builder and observed by the recorder (tracked separately from real errors).
static MOVIE_SKIP_PENDING: AtomicU64 = AtomicU64::new(0);
static MOVIE_SKIP_AT_MS: AtomicU64 = AtomicU64::new(0);
static MOVIE_SKIP_COUNT: AtomicU64 = AtomicU64::new(0);
static MOVIE_SAID_MS: AtomicU64 = AtomicU64::new(0);

fn epoch() -> std::time::Instant {
    static E: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *E.get_or_init(std::time::Instant::now)
}

fn now_ms() -> u64 {
    // `+ 1`: 0 is "never" in `SAID_MS` / `MOVIE_SKIP_AT_MS`.
    epoch().elapsed().as_millis() as u64 + 1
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

/// Whether an intentional movie-skip credit is active and unexpired at `now_ms`.
pub(crate) fn movie_skip_valid(pending: u64, last_ms: u64, now_ms: u64) -> bool {
    pending > 0 && last_ms != 0 && now_ms.saturating_sub(last_ms) <= MOVIE_SKIP_TTL_MS
}

/// Whether an intentional movie-skip debug tally line is due at `now_ms`.
pub(crate) fn due_movie(count: u64, said_ms: u64, now_ms: u64) -> bool {
    count == 1 || said_ms == 0 || now_ms.saturating_sub(said_ms) >= EVERY_MS
}

/// Records that an intentional `DRAW_MOVIE` (`VICTORY_SKIP_MOVIE=all`) graphics
/// unbind is being emitted so the recorder logs it at `info`/`debug` instead of
/// spamming `WARN`.
pub fn note_movie_skip() {
    MOVIE_SKIP_AT_MS.store(now_ms(), Relaxed);
    MOVIE_SKIP_PENDING.fetch_add(1, Relaxed);
}

/// Total intentional movie-skip graphics null binds suppressed so far.
pub fn movie_skip_count() -> u64 {
    MOVIE_SKIP_COUNT.load(Relaxed)
}

fn consume_movie_skip(point: vk::PipelineBindPoint, now: u64) -> bool {
    if point != vk::PipelineBindPoint::GRAPHICS {
        return false;
    }
    let last_ms = MOVIE_SKIP_AT_MS.load(Relaxed);
    loop {
        let pending = MOVIE_SKIP_PENDING.load(Relaxed);
        if !movie_skip_valid(pending, last_ms, now) {
            if pending > 0 && last_ms != 0 {
                // Drop expired credits so stale skips from discarded lists never mask future WARNs.
                let _ = MOVIE_SKIP_PENDING.compare_exchange(pending, 0, Relaxed, Relaxed);
            }
            return false;
        }
        if MOVIE_SKIP_PENDING
            .compare_exchange_weak(pending, pending - 1, Relaxed, Relaxed)
            .is_ok()
        {
            return true;
        }
    }
}

/// One null bind at `point`: intentional movie skips are counted and logged at
/// `info`/`debug` (no `WARN`); all unexpected null binds are counted and logged
/// at `WARN` when [`due`].
pub(crate) fn bound(point: vk::PipelineBindPoint) {
    let now = now_ms();
    if consume_movie_skip(point, now) {
        let m = MOVIE_SKIP_COUNT.fetch_add(1, Relaxed) + 1;
        let said = MOVIE_SAID_MS.load(Relaxed);
        if due_movie(m, said, now)
            && (m == 1
                || MOVIE_SAID_MS
                    .compare_exchange(said, now, Relaxed, Relaxed)
                    .is_ok())
        {
            if m == 1 {
                MOVIE_SAID_MS.store(now, Relaxed);
                tracing::info!(
                    bind_point = ?point,
                    movie_skips = m,
                    "intentional movie-skip null bind suppressed (VICTORY_SKIP_MOVIE=all)"
                );
            } else {
                tracing::debug!(
                    bind_point = ?point,
                    movie_skips = m,
                    "intentional movie-skip null binds suppressed"
                );
            }
        }
        return;
    }
    let i = index(point);
    let n = COUNT[i].fetch_add(1, Relaxed) + 1;
    let said = SAID_MS[i].load(Relaxed);
    if !due(n, said, now) {
        return;
    }
    // One writer per interval: a thread that loses the race leaves the line to the winner (its
    // bind is in the winner's `n` or the next line's).
    if n > FIRST && SAID_MS[i].compare_exchange(said, now, Relaxed, Relaxed).is_err() {
        return;
    }
    if n <= FIRST {
        SAID_MS[i].store(now, Relaxed);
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

    #[test]
    fn movie_skip_suppresses_only_graphics_and_expires_safely() {
        assert!(!movie_skip_valid(0, 10, 11));
        assert!(!movie_skip_valid(1, 0, 11));
        assert!(movie_skip_valid(1, 10, 10 + MOVIE_SKIP_TTL_MS));
        assert!(!movie_skip_valid(1, 10, 10 + MOVIE_SKIP_TTL_MS + 1));

        assert!(due_movie(1, 0, 1));
        assert!(!due_movie(2, 10, 10 + EVERY_MS - 1));
        assert!(due_movie(2, 10, 10 + EVERY_MS));

        let g_before = counts()[0];
        let c_before = counts()[1];
        let m_before = movie_skip_count();

        note_movie_skip();
        // Compute null binds must NEVER consume a movie-skip credit.
        bound(vk::PipelineBindPoint::COMPUTE);
        assert!(counts()[1] > c_before, "compute null bind must still count as unexpected");
        assert_eq!(movie_skip_count(), m_before, "compute must not consume movie skip");

        // Graphics null bind consumes the intentional movie-skip credit without incrementing counts()[0].
        bound(vk::PipelineBindPoint::GRAPHICS);
        assert_eq!(movie_skip_count(), m_before + 1);
        assert_eq!(counts()[0], g_before, "movie skip must not inflate unexpected graphics count");

        // Subsequent graphics null bind with no credit still counts as unexpected.
        bound(vk::PipelineBindPoint::GRAPHICS);
        assert!(counts()[0] > g_before, "uncredited graphics null bind must still warn and count");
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
