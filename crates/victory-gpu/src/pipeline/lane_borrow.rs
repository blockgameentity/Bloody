//! Lane borrowing: an idle worker of one compile lane runs a cache-hit
//! graphics build queued on another lane whose workers are all stuck.
//!
//! `b11` (2026-12-12): both workers of the 2-worker `Lane::Lighting` sat in
//! driver creates that took seconds (refused with `VK_ERROR_UNKNOWN`, the last
//! two returning only when the device was lost) while 159 `TL_PS_*` builds
//! the warm had built waited behind them until the device was lost.
//!
//! Now each worker records when it took its job (`Busy`). A lane whose
//! every worker has been inside one job for `VICTORY_LANE_BORROW_MS`
//! (default 250, was 1000: `b14`'s 60 borrows came too late) is *stuck*; an idle worker of another foreground lane
//! ([`is_borrower`]: not `GiantCompute`, whose workers hold giant permits,
//! nor `Background`/`Warm`, which run at idle priority) looks every [`poll`]
//! and takes the best-scored *cheap* job of a stuck graphics lane
//! ([`donors_for`]) -- one whose pipeline is in the warm book
//! (`super::known_hot`), so it is a driver cache hit and costs milliseconds.
//! The job runs as it would on its own lane (same closure, same locks).
//! `VICTORY_LANE_BORROW=0` turns it off.
//!
//! Log: `lane borrow: an idle worker took a cheap job of a stuck lane`
//! (first 8, then powers of two); counters `lane_borrow.borrowed` and
//! `lane_borrow.<donor>` per donor lane.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use super::async_make::Lane;

/// How often an idle borrower looks at the other lanes: `VICTORY_LANE_BORROW_POLL_MS`
/// (default 50; it was a fixed 200). w208: the queue of imports that other lanes' idle workers
/// could have taken had a p90 of 252 ms, about one poll; a push that backs a lane up now
/// wakes them at once as well ([`should_nudge`]).
pub(super) fn poll() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_LANE_BORROW_POLL_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&ms| ms > 0)
            .unwrap_or(50)
    }))
}

/// `VICTORY_LANE_BORROW_NUDGE=0` turns the immediate wake of idle borrowers off (they wait
/// out their poll, as before).
fn nudge_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_LANE_BORROW_NUDGE").is_some_and(|v| v == "0"))
}

/// Whether a push that leaves `cheap_queued` cheap jobs on a lane should wake the idle workers
/// of the other lanes now: borrowing is on, nudging is on and the lane is backlogged.
pub(super) fn should_nudge(cheap_queued: usize) -> bool {
    enabled() && nudge_enabled() && backlogged(cheap_queued, backlog_threshold())
}

/// The lanes whose idle workers a backlog on `donor` wakes.
pub(super) fn nudge_targets(donor: Lane) -> impl Iterator<Item = Lane> {
    const LANES: [Lane; 6] = [
        Lane::FastGraphics,
        Lane::Lighting,
        Lane::Graphics,
        Lane::GiantGraphics,
        Lane::Compute,
        Lane::BigCompute,
    ];
    LANES.into_iter().filter(move |&l| l != donor && is_borrower(l))
}

/// The graphics lanes whose cheap jobs may be borrowed.
const DONORS: [Lane; 4] = [
    Lane::Lighting,
    Lane::FastGraphics,
    Lane::Graphics,
    Lane::GiantGraphics,
];

/// `VICTORY_LANE_BORROW=0` turns borrowing off (on by default).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_LANE_BORROW").is_some_and(|v| v == "0"))
}

/// How long every worker of a lane must have been in its job for the lane to be stuck.
fn stuck_after_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_LANE_BORROW_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(250)
    })
}

/// `VICTORY_LANE_BORROW_BACKLOG=<n>` (default 6, 0 = only stuck lanes): a lane
/// with at least `n` cheap jobs queued is a donor even when its workers are
/// not stuck. `b15`: 106 `TL_PS_*` hits queued on the 2-worker lighting lane
/// drained at ~10/s (each job under the 250 ms stuck threshold, so only 3
/// borrows from it) while ~20 cores idled; the queue emptied 12 s after the
/// storm ended.
pub(super) fn backlog_threshold() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_LANE_BORROW_BACKLOG")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(6)
    })
}

/// Whether a lane with `cheap` cheap jobs queued is a donor for its backlog alone.
pub(super) fn backlogged(cheap: usize, threshold: usize) -> bool {
    threshold > 0 && cheap >= threshold
}

/// Whether idle workers of `lane` borrow.
pub(super) fn is_borrower(lane: Lane) -> bool {
    matches!(
        lane,
        Lane::FastGraphics
            | Lane::Lighting
            | Lane::Graphics
            | Lane::GiantGraphics
            | Lane::Compute
            | Lane::BigCompute
    )
}

/// The lanes a worker of `lane` borrows from, most wanted first.
pub(super) fn donors_for(lane: Lane) -> impl Iterator<Item = Lane> {
    DONORS.into_iter().filter(move |&d| d != lane)
}

/// Milliseconds since the first call, plus one (0 = an idle worker).
pub(super) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1
}

/// Per lane, per worker: when its current job started ([`now_ms`]), 0 = idle.
static BOARD: [OnceLock<Box<[AtomicU64]>>; 10] = [const { OnceLock::new() }; 10];

/// Makes `lane`'s row of the board for `workers` workers.
pub(super) fn board(lane: Lane, workers: usize) {
    BOARD[lane.index()].get_or_init(|| (0..workers).map(|_| AtomicU64::new(0)).collect());
}

/// How long the least-busy worker of a lane has been in its job, when every
/// worker is in one for at least `threshold` ms: `None` = not stuck.
pub(super) fn all_stuck(
    started: impl IntoIterator<Item = u64>,
    now: u64,
    threshold: u64,
) -> Option<u64> {
    let mut least: Option<u64> = None;
    for at in started {
        if at == 0 {
            return None;
        }
        let busy = now.saturating_sub(at);
        least = Some(least.map_or(busy, |l| l.min(busy)));
    }
    least.filter(|&busy| busy >= threshold)
}

/// [`all_stuck`] for `lane` now.
pub(super) fn stuck_for(lane: Lane, now: u64) -> Option<u64> {
    let row = BOARD[lane.index()].get()?;
    all_stuck(row.iter().map(|w| w.load(Relaxed)), now, stuck_after_ms())
}

/// Marks worker `n` of `lane` busy until dropped.
pub(super) struct Busy(Option<&'static AtomicU64>);

impl Busy {
    pub(super) fn enter(lane: Lane, n: usize) -> Self {
        let cell = BOARD[lane.index()].get().and_then(|row| row.get(n));
        if let Some(cell) = cell {
            cell.store(now_ms(), Relaxed);
        }
        Busy(cell)
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        if let Some(cell) = self.0 {
            cell.store(0, Relaxed);
        }
    }
}

static BORROWED: AtomicU64 = AtomicU64::new(0);
static BY_DONOR: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("lane_borrow.borrowed".to_owned(), BORROWED.load(Relaxed)));
    for donor in DONORS {
        out.push((
            format!("lane_borrow.{}", donor.name()),
            BY_DONOR[donor.index()].load(Relaxed),
        ));
    }
}

/// Counts and logs a job of `donor` taken by an idle worker of `lane`.
pub(super) fn borrowed(lane: Lane, donor: Lane, stuck_ms: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    BY_DONOR[donor.index()].fetch_add(1, Relaxed);
    let n = BORROWED.fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        let queued = super::async_make::pending(donor);
        tracing::info!(
            borrowed = n,
            by = lane.name(),
            from = donor.name(),
            stuck_ms,
            queued,
            "lane borrow: an idle worker took a cheap job of a stuck lane"
        );
    }
}

#[cfg(test)]
#[path = "lane_borrow_tests.rs"]
mod tests;
