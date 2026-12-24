//! Pipelines a frame waited on: from the first bind that found its pipeline
//! not made yet (a dropped draw or dispatch, async compiling) to the moment the
//! worker made (or refused) it.
//!
//! `unbound` counts binds of no pipeline by reason; it cannot say how long a
//! pipeline kept the picture incomplete, nor which ones a run never got at all
//! (`target/loop/dl1`: 372 big computes still queued at 111 s, 43,385 binds had
//! waited on a worker). This keeps one record per pipeline slot and logs:
//!
//! - `pipeline-wait|<made|refused>|<waited ms>|<dropped binds>|<frames>|<queue ms>|<work ms>|<name>|<token>`
//!   once, when a pipeline some bind waited for is done. `<work ms>` is the time
//!   workers spent on it (translation, cache probe, compile; every lane hop
//!   summed, `worked`), `<queue ms>` the rest of the wait (in a lane queue).
//!   The compile's own `ms=` line is not that split: its clock starts before
//!   the giant probe and permit (`compute::make`).
//! - every [`OPEN_EVERY`] a batch of the ones still not made:
//!   `pipeline-wait-open-batch|open=<n>|dropped=<sum>` then up to [`OPEN_TOP`]
//!   `pipeline-wait-open|<age ms>|<dropped binds>|<frames>|<name>|<token>`,
//!   most dropped binds first.
//!
//! `<token>` is the pipeline's `hot-pipelines.txt` token, so the soak can write
//! the waited-on set in the form the next warm reads (`waited-pipelines.txt`).
//! `<name>` is the title's shader name (`-` before the names table loaded).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

/// How often the still-open waits are logged.
pub(crate) const OPEN_EVERY: Duration = Duration::from_secs(10);
/// Open waits per batch.
pub(crate) const OPEN_TOP: usize = 40;

/// One pipeline some bind waited for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Wait {
    /// When the first bind found it not made.
    pub(crate) since: Instant,
    /// Frame counter at that bind.
    pub(crate) frame: u64,
    /// Binds that found it not made (each one a dropped draw/dispatch).
    pub(crate) dropped: u64,
    /// Time workers spent on it since the wait began.
    pub(crate) work: Duration,
    /// `hot-pipeline|...` token.
    pub(crate) token: String,
    /// Shader hashes the name is looked up from (pixel/mesh/compute first).
    pub(crate) hashes: Vec<String>,
}

#[derive(Default)]
pub(crate) struct Book {
    open: FxHashMap<usize, Wait>,
    last_batch: Option<Instant>,
}

impl Book {
    /// A bind of pipeline `id` found it not made at `now`, frame `frame`.
    /// Returns whether this is the first such bind.
    pub(crate) fn blocked(
        &mut self,
        id: usize,
        now: Instant,
        frame: u64,
        make: impl FnOnce() -> (String, Vec<String>),
    ) -> bool {
        if let Some(w) = self.open.get_mut(&id) {
            w.dropped += 1;
            return false;
        }
        let (token, hashes) = make();
        self.open.insert(id, Wait { since: now, frame, dropped: 1, work: Duration::ZERO, token, hashes });
        true
    }

    /// A worker spent `took` on pipeline `id`, ending at `now` (only the part
    /// after the wait began counts).
    pub(crate) fn worked(&mut self, id: usize, took: Duration, now: Instant) {
        if let Some(w) = self.open.get_mut(&id) {
            w.work += took.min(now.saturating_duration_since(w.since));
        }
    }

    /// Pipeline `id` is done; the wait it ended, if a bind waited for it.
    pub(crate) fn finished(&mut self, id: usize) -> Option<Wait> {
        self.open.remove(&id)
    }

    /// The open waits for a batch, when one is due at `now`: most dropped first.
    pub(crate) fn due_batch(&mut self, now: Instant) -> Option<Vec<Wait>> {
        if self.last_batch.is_some_and(|at| now.duration_since(at) < OPEN_EVERY) {
            return None;
        }
        self.last_batch = Some(now);
        let mut open: Vec<Wait> = self.open.values().cloned().collect();
        open.sort_by(|a, b| b.dropped.cmp(&a.dropped).then(a.since.cmp(&b.since)).then(a.token.cmp(&b.token)));
        Some(open)
    }
}

static BOOK: Mutex<Option<Book>> = Mutex::new(None);
/// Number of currently open waits in `BOOK` so `worked`/`finished` skip locking when empty.
static OPEN_COUNT: AtomicUsize = AtomicUsize::new(0);

/// The title's name for the first of `hashes` that has one, `-` otherwise.
fn name_of(hashes: &[String]) -> String {
    hashes
        .iter()
        .find_map(|h| victory_shaders::names::name_of(h))
        .map_or_else(|| "-".to_owned(), |n| n.replace('|', "/"))
}

/// The line logged when a waited-for pipeline is done.
pub(crate) fn done_line(w: &Wait, made: bool, now: Instant, frame: u64, name: &str) -> String {
    let total = now.saturating_duration_since(w.since);
    let work = w.work.min(total);
    format!(
        "pipeline-wait|{}|{}|{}|{}|{}|{}|{name}|{}",
        if made { "made" } else { "refused" },
        total.as_millis(),
        w.dropped,
        frame.saturating_sub(w.frame),
        (total - work).as_millis(),
        work.as_millis(),
        w.token
    )
}

/// One line of an open batch.
pub(crate) fn open_line(w: &Wait, now: Instant, frame: u64, name: &str) -> String {
    format!(
        "pipeline-wait-open|{}|{}|{}|{name}|{}",
        now.duration_since(w.since).as_millis(),
        w.dropped,
        frame.saturating_sub(w.frame),
        w.token
    )
}

fn log_batch(open: &[Wait], now: Instant, frame: u64) {
    let dropped: u64 = open.iter().map(|w| w.dropped).sum();
    tracing::info!("pipeline-wait-open-batch|open={}|dropped={dropped}", open.len());
    for w in open.iter().take(OPEN_TOP) {
        tracing::info!("{}", open_line(w, now, frame, &name_of(&w.hashes)));
    }
}

/// A bind of the pipeline in slot `id` (the slot's address) found it not made.
/// `make` gives its token and shader hashes; it runs on the first such bind only.
/// Returns whether this was its first such bind.
pub(crate) fn blocked(id: usize, make: impl FnOnce() -> (String, Vec<String>)) -> bool {
    let now = Instant::now();
    let frame = crate::queue::frame_count();
    let (first, batch) = {
        let mut guard = BOOK.lock();
        let book = guard.get_or_insert_with(Book::default);
        let first = book.blocked(id, now, frame, make);
        if first {
            OPEN_COUNT.fetch_add(1, Ordering::Release);
        }
        (first, book.due_batch(now))
    };
    if let Some(open) = batch {
        log_batch(&open, now, frame);
    }
    first
}

/// The pipeline in slot `id` was made (`made`) or refused.
pub(crate) fn finished(id: usize, made: bool) {
    if OPEN_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(w) = BOOK.lock().as_mut().and_then(|b| {
        let w = b.finished(id)?;
        OPEN_COUNT.fetch_sub(1, Ordering::Release);
        Some(w)
    }) else {
        return;
    };
    let now = Instant::now();
    tracing::info!("{}", done_line(&w, made, now, crate::queue::frame_count(), &name_of(&w.hashes)));
}

/// A worker spent `took` (just ended) on the pipeline in slot `id`.
pub(crate) fn worked(id: usize, took: Duration) {
    if OPEN_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(b) = BOOK.lock().as_mut() {
        b.worked(id, took, Instant::now());
    }
}

/// The id [`blocked`] / [`finished`] key a slot by.
pub(crate) fn id_of<T>(slot: &std::sync::Arc<T>) -> usize {
    std::sync::Arc::as_ptr(slot) as *const () as usize
}

/// Hashes with the stage a name is most telling for first (pixel, mesh, compute).
pub(crate) fn name_order(shaders: &[std::sync::Arc<super::Shader>]) -> Vec<String> {
    let rank = |stage: &str| match stage {
        "pixel" => 0,
        "mesh" | "compute" => 1,
        _ => 2,
    };
    let mut v: Vec<(u8, String)> = shaders.iter().map(|s| (rank(s.stage), s.hash().to_string())).collect();
    v.sort_by_key(|(r, _)| *r);
    v.into_iter().map(|(_, h)| h).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(n: u32) -> impl FnOnce() -> (String, Vec<String>) {
        move || (format!("hot-pipeline|c|{n:016x}"), vec![format!("{n:016x}")])
    }

    #[test]
    fn a_wait_runs_from_the_first_blocked_bind_to_made_and_counts_drops() {
        let _serial = crate::test_serial::lock();
        let mut book = Book::default();
        let t0 = Instant::now();
        assert!(book.blocked(1, t0, 100, tok(1)));
        assert!(!book.blocked(1, t0 + Duration::from_millis(5), 101, || unreachable!("token made once")));
        assert!(!book.blocked(1, t0 + Duration::from_millis(9), 102, || unreachable!()));
        // A job that began before the wait counts only from the wait on;
        // two lane hops add up.
        book.worked(1, Duration::from_millis(400), t0 + Duration::from_millis(200));
        book.worked(1, Duration::from_millis(300), t0 + Duration::from_millis(1400));
        let w = book.finished(1).expect("waited");
        assert_eq!((w.dropped, w.frame), (3, 100));
        let line = done_line(&w, true, t0 + Duration::from_millis(1500), 130, "CS_Foo");
        assert_eq!(line, "pipeline-wait|made|1500|3|30|1000|500|CS_Foo|hot-pipeline|c|0000000000000001");
        // A pipeline nobody waited for logs nothing.
        assert!(book.finished(1).is_none());
        assert!(book.finished(2).is_none());
    }

    #[test]
    fn open_batches_come_every_ten_seconds_most_dropped_first() {
        let _serial = crate::test_serial::lock();
        let mut book = Book::default();
        let t0 = Instant::now();
        book.blocked(1, t0, 0, tok(1));
        book.blocked(2, t0, 0, tok(2));
        book.blocked(2, t0, 0, || unreachable!());
        let first = book.due_batch(t0).expect("the first batch is due at once");
        assert_eq!(first.iter().map(|w| w.dropped).collect::<Vec<_>>(), [2, 1]);
        assert!(book.due_batch(t0 + Duration::from_secs(9)).is_none());
        book.finished(2);
        let next = book.due_batch(t0 + OPEN_EVERY).expect("due again");
        assert_eq!(next.len(), 1);
        let line = open_line(&next[0], t0 + Duration::from_millis(20_000), 7, "-");
        assert_eq!(line, "pipeline-wait-open|20000|1|7|-|hot-pipeline|c|0000000000000001");
    }
}
