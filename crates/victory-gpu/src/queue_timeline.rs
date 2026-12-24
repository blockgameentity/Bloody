//! The queue's per-submission timeline, for the soak's `perf queue` line.
//!
//! `perf frame` says how long the submitting thread waited in total; it cannot
//! say whether the GPU was idle *because* of that wait (one submission in
//! flight: the card finishes, the CPU wakes, records the next, the card waits
//! for it) or because the CPU was elsewhere (the title's own work, a capture
//! on the present thread) and simply had nothing to hand over. This file holds
//! what tells them apart, one line per event:
//!
//! - `S <lane> <value> <enter_us> <wait_us> <exec_us> <lists> <behind> [<prep_us> <between_us>]`: a
//!   submission, at its `ExecuteCommandLists` (`enter_us`, Unix us), how long
//!   it waited for a free ring slot, how long recording and `vkQueueSubmit`
//!   took, how many lists, and how many earlier values were still unfinished
//!   on the GPU when it was handed over (`0` = the queue had run dry); `prep_us` is
//!   our own work from the call to the slot wait (root publish, streams, injection),
//!   `between_us` the title's time since the previous call returned; the two fields after them, when
//!   present: `head_us` (call to the start of its lane-turn wait: the call's own work, any time in a
//!   backlog, injection) and `turn_us` (waiting for its lane's turn, inside `prep_us`); then
//!   `plan_us` (call to the submission being planned: lists cut at their waits, ticket made) and
//!   `entry_us` (call to `queue_issue::issue` being entered), so `entry_us - plan_us` is the time
//!   in a hold, a backlog or the release worker's wake, and `head_us - entry_us` the issue
//!   prologue (frame dump, capture, table watch, arguments snapshot);
//! - `C <enter_us> <call_us>`: one title call of `ExecuteCommandLists`, from entry to return: the
//!   time the title's own thread was inside us (a submission issued inline blocks it in the slot
//!   wait; one in a backlog returns at once);
//! - `G <lane> <value> <slot> <first_ns> <last_ns> <timed_us>`: one command
//!   buffer of a submission on the GPU's clock (`VICTORY_GPU_TIMESTAMPS=1`):
//!   its first and last mark, and the sum of its timed intervals;
//! - `W <lane> <value> <graphics> <compute>`: the timeline values a submission
//!   waited for on the lanes (`crate::record::xqueue`; only when non-zero);
//! - `H <enter_us> <streams_us> <publish_us> <inject_us> <plan_us>`: how the call-side half of one
//!   `ExecuteCommandLists` (joined to its `C`/`S` line by `enter_us`) spent its time on the title's
//!   thread before queueing: list-to-stream copy, root-table publish, per-list pipeline state, lane
//!   choice and value-wait planning (`HeadClock`);
//! - `P <unix_us> <frame>`: a present.
//!
//! GPU ticks are only compared with GPU ticks (the gap between one
//! submission's last mark and the next one's first is the queue's idle time);
//! a `G` line is joined to its `S` line by lane and value, so no clock
//! calibration is needed.
//!
//! The file is `queue-timeline-<suffix>.txt` beside `VICTORY_COUNTERS`
//! (`counters-<suffix>.json`), or `VICTORY_QUEUE_TIMELINE=<file>`;
//! `VICTORY_QUEUE_TIMELINE=0` turns it off. Lines are kept in memory and
//! appended once a second by a thread of their own; a submission costs one
//! short lock and a `write!` into a `Vec` (~120 submissions/s on a world
//! load, ~20 KB/s). The file stops growing at 256 MiB.

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;

/// Bytes written at most.
const MAX_BYTES: u64 = 256 << 20;

static BUF: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static WRITTEN: AtomicU64 = AtomicU64::new(0);

/// The file for a `VICTORY_COUNTERS` path: `counters-1-1.json` ->
/// `queue-timeline-1-1.txt` in the same directory.
pub fn beside_counters(counters: &std::path::Path) -> PathBuf {
    let name = counters.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.strip_suffix(".json").unwrap_or(name);
    let suffix = stem.strip_prefix("counters").unwrap_or("");
    counters.with_file_name(format!("queue-timeline{suffix}.txt"))
}

/// Where the lines go, or `None` when off; starts the writer once.
fn target() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = match std::env::var_os("VICTORY_QUEUE_TIMELINE") {
            Some(v) if v == "0" || v.is_empty() => return None,
            Some(v) => PathBuf::from(v),
            None => beside_counters(&PathBuf::from(std::env::var_os("VICTORY_COUNTERS")?)),
        };
        let file = std::fs::File::create(&path).ok()?;
        let spawned = std::thread::Builder::new().name("queue-timeline".into()).spawn(move || writer(file));
        spawned.ok().map(|_| path)
    })
    .as_ref()
}

fn writer(mut file: std::fs::File) {
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let chunk = std::mem::take(&mut *BUF.lock());
        if chunk.is_empty() {
            continue;
        }
        let total = WRITTEN.fetch_add(chunk.len() as u64, Relaxed) + chunk.len() as u64;
        if total > MAX_BYTES {
            return;
        }
        let _ = file.write_all(&chunk);
    }
}

/// Unix time now in us.
pub fn unix_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64)
}

/// Whether lines are being kept (one load once the path is known).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| target().is_some())
}

fn push(line: std::fmt::Arguments<'_>) {
    if WRITTEN.load(Relaxed) > MAX_BYTES {
        return;
    }
    let mut buf = BUF.lock();
    let _ = buf.write_fmt(line);
}

/// Unix us of the last `ExecuteCommandLists` return (0 = none yet).
static LAST_EXIT_US: AtomicU64 = AtomicU64::new(0);

/// Title time between the previous call's return and `enter_us` (0 for the first;
/// with several submitting threads this is the nearest return, not the thread's own).
pub fn between(enter_us: u64) -> u64 {
    match LAST_EXIT_US.load(Relaxed) {
        0 => 0,
        last => enter_us.saturating_sub(last),
    }
}

/// Marks the return of a call to `ExecuteCommandLists` when dropped (the call's entry time, when kept).
pub struct ExitMark(pub Option<u64>);

impl Drop for ExitMark {
    fn drop(&mut self) {
        if on() {
            let now = unix_us();
            LAST_EXIT_US.store(now, Relaxed);
            if let Some(enter) = self.0 {
                push(format_args!("C {enter} {}\n", now.saturating_sub(enter)));
            }
        }
    }
}

/// Laps of the call-side half of `ExecuteCommandLists` (the part that runs on the title's own thread
/// before the submission is queued or issued), written as `H <enter_us> <streams> <publish> <inject> <plan>`
/// (us) when dropped: `streams` the list-to-stream copy, `publish` the root-table publish, `inject`
/// the per-list pipeline state, `plan` lane choice + value waits + carried slices. What is left of the
/// call (`C`) after them is the queue hand-over and, inline, the issue itself.
pub struct HeadClock {
    enter_us: Option<u64>,
    last: Option<std::time::Instant>,
    laps: [u64; HEAD_STAGES],
}

/// Stages a [`HeadClock`] keeps.
pub const HEAD_STAGES: usize = 4;

impl HeadClock {
    /// A clock for a call that entered at `enter_us` (`None`: the timeline is off, nothing is kept).
    pub fn new(enter_us: Option<u64>) -> Self {
        let last = enter_us.map(|_| std::time::Instant::now());
        Self { enter_us, last, laps: [0; HEAD_STAGES] }
    }

    /// Charges the time since the previous lap (or the start) to `stage`.
    pub fn lap(&mut self, stage: usize) {
        let Some(last) = self.last else {
            return;
        };
        let now = std::time::Instant::now();
        if let Some(slot) = self.laps.get_mut(stage) {
            *slot += now.duration_since(last).as_micros() as u64;
        }
        self.last = Some(now);
    }
}

impl Drop for HeadClock {
    fn drop(&mut self) {
        if let Some(enter) = self.enter_us.filter(|_| on() && self.laps.iter().any(|&l| l > 0)) {
            let [a, b, c, d] = self.laps;
            push(format_args!("H {enter} {a} {b} {c} {d}\n"));
        }
    }
}

/// One submission (see the module doc for the fields).
#[allow(clippy::too_many_arguments)]
pub fn submitted(compute: bool, value: u64, enter_us: u64, wait_us: u64, exec_us: u64, lists: usize, behind: u64, prep_us: u64, between_us: u64, head_us: u64, turn_us: u64, plan_us: u64, entry_us: u64) {
    if !on() {
        return;
    }
    let lane = if compute { 'c' } else { 'g' };
    push(format_args!("S {lane} {value} {enter_us} {wait_us} {exec_us} {lists} {behind} {prep_us} {between_us} {head_us} {turn_us} {plan_us} {entry_us}\n"));
}

/// A submission's cross-lane waits (`crate::record::xqueue`), only when it
/// has one: `W <lane> <value> <graphics wait> <compute wait>`.
pub fn waited(compute: bool, value: u64, waits: [u64; 2]) {
    if !on() || waits == [0, 0] {
        return;
    }
    let lane = if compute { 'c' } else { 'g' };
    push(format_args!("W {lane} {value} {} {}\n", waits[0], waits[1]));
}

/// One command buffer's marks, on the GPU's clock.
pub fn gpu_span(compute: bool, value: u64, slot: usize, first_ns: u64, last_ns: u64, timed_us: u64) {
    if !on() {
        return;
    }
    let lane = if compute { 'c' } else { 'g' };
    push(format_args!("G {lane} {value} {slot} {first_ns} {last_ns} {timed_us}\n"));
}

/// A present.
pub fn presented(frame: u64) {
    victory_core::critpath::present(frame);
    if !on() {
        return;
    }
    push(format_args!("P {} {frame}\n", unix_us()));
}

#[cfg(test)]
mod tests {
    use super::beside_counters;
    use std::path::Path;
    use super::HeadClock;

    #[test]
    fn a_head_clock_keeps_nothing_without_a_timeline_and_charges_laps_to_their_stage_with_one() {
        let mut off = HeadClock::new(None);
        off.lap(0);
        assert_eq!(off.laps, [0; 4]);
        let mut on = HeadClock::new(Some(7));
        std::thread::sleep(std::time::Duration::from_millis(3));
        on.lap(2);
        on.lap(9); // past the stages: ignored, never a panic
        assert!(on.laps[2] >= 3_000 && on.laps[0] == 0 && on.laps[3] == 0, "{:?}", on.laps);
    }

    #[test]
    fn the_file_sits_beside_the_counters_with_their_suffix() {
        assert_eq!(beside_counters(Path::new("/o/counters-1-1.json")), Path::new("/o/queue-timeline-1-1.txt"));
        assert_eq!(beside_counters(Path::new("/o/c.json")), Path::new("/o/queue-timeline.txt"));
    }
}
