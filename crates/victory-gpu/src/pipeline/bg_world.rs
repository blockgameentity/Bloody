//! `VICTORY_BG_PRECOMPILE_WORLD_THREADS=<n>`: while the title draws world-sized
//! frames, only the first `n` background precompile workers run (`0` pauses
//! them all); the others park until the frames shrink again.
//!
//! lw4b (`target/loop/lw4b`, 282 s): three `bg-precompile` threads were at
//! 95 % of a core each for the whole run (14,000 of 26,503 archive containers
//! translated at 200 s, all of them speculative: the world's own pipelines were
//! warmed). They are `SCHED_IDLE` on E-cores, so a P-core steal is not proven;
//! what they do share with the title's threads is the allocator, the page-table
//! lock (every translation maps and unmaps) and the memory bus. Off by default;
//! an A/B decides.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// Work (draws + dispatches issued) per presented frame at which a frame is "the world".
const WORLD_WORK_PER_FRAME: u64 = 200;
/// How often the frame rate of work is re-sampled.
const SAMPLE_EVERY: Duration = Duration::from_millis(500);

/// The parsed switch: `None` = off.
fn cap() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| parse(std::env::var("VICTORY_BG_PRECOMPILE_WORLD_THREADS").ok().as_deref()))
}

fn parse(v: Option<&str>) -> Option<usize> {
    v?.trim().parse().ok()
}

/// Whether the work done per frame over a sampling window is a world's.
fn is_world(frames: u64, work: u64) -> bool {
    frames >= 1 && work / frames >= WORLD_WORK_PER_FRAME
}

struct Window {
    at: Instant,
    frames: u64,
    work: u64,
    world: bool,
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

/// Whether the last sampling window held world-sized frames (re-sampled at most every 500 ms).
pub(super) fn world_now() -> bool {
    let mut guard = WINDOW.lock();
    let frames = crate::queue::frame_count();
    let work = victory_vulkan::command::issued::draws().0 + victory_vulkan::command::issued::dispatches().0;
    let w = guard.get_or_insert(Window { at: Instant::now(), frames, work, world: false });
    if w.at.elapsed() >= SAMPLE_EVERY {
        w.world = is_world(frames.saturating_sub(w.frames), work.saturating_sub(w.work));
        *w = Window { at: Instant::now(), frames, work, world: w.world };
    }
    w.world
}

/// Parks worker `idx` while the title draws world frames and the cap excludes it.
/// Returns `false` when `stop` says to end.
pub(super) fn park_in_world(idx: usize, stop: &dyn Fn() -> bool) -> bool {
    let Some(n) = cap() else { return !stop() };
    while idx >= n && world_now() {
        if stop() {
            return false;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    !stop()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_parses_and_defaults_off() {
        let _serial = crate::test_serial::lock();
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("x")), None);
        assert_eq!(parse(Some(" 1 ")), Some(1));
        assert_eq!(parse(Some("0")), Some(0));
    }

    #[test]
    fn a_world_frame_is_a_frame_with_hundreds_of_commands() {
        let _serial = crate::test_serial::lock();
        assert!(!is_world(0, 10_000));
        assert!(!is_world(1000, 5_000), "a loading screen: few commands per frame");
        assert!(is_world(1, 4_000));
        assert!(is_world(10, 2_000));
    }
}
