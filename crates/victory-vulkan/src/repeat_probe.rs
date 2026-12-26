//! `VICTORY_REPEAT_PROBE=<n>` (off by default, a diagnostic; needs `VICTORY_GPU_TIMESTAMPS=1`): why does a kernel take as
//! long as it does? Every n-th dispatch of a pipeline whose program has no atomics is recorded four times, each part
//! between barriers and with a mark of its own:
//!
//! * [`COLD`]: the dispatch where the title put it; * [`WARM`]: the same dispatch again: what is shorter was code,
//!   descriptors, translations and data the first run had to fetch;
//! * [`TWICE`]: the same dispatch twice with no barrier between. About one `WARM` = the shader cores had room (the time is
//!   latency, work may overlap); about two = they were full.
//!
//! A program without atomics writes the same values again, so the picture stays (a read-modify-write without atomics would
//! be applied four times: judge no picture of such a run). `VICTORY_GPU_MARKS=1` writes the marks.
//! Depth-only mesh draws: [`draws`].

use std::collections::HashMap;
use std::sync::OnceLock;

use ash::vk;
use parking_lot::Mutex;

pub mod draws;

/// Set in a mark's label beside the pipeline handle (user-space pointers: under 2^47).
pub const COLD: u64 = 1 << 60;
pub const WARM: u64 = 2 << 60;
pub const TWICE: u64 = 3 << 60;
/// What follows a probed dispatch under the same bind.
pub const AFTER: u64 = 4 << 60;
const PART: u64 = 7 << 60;

/// `(part's name, pipeline)` of a mark's label; no name for an ordinary mark.
pub fn split(label: u64) -> (Option<&'static str>, u64) {
    let draw = label & draws::DRAW != 0;
    let part = match label & PART {
        COLD if draw => "draw cold",
        WARM if draw => "draw warm",
        TWICE if draw => "draw twice",
        AFTER if draw => "draw after",
        draws::MESH if draw => "draw mesh",
        draws::EMPTY if draw => "draw empty",
        COLD => "cold",
        WARM => "warm",
        TWICE => "twice",
        AFTER => "after",
        _ => return (None, label),
    };
    (Some(part), label & !(PART | draws::DRAW | draws::FEWER))
}

fn every() -> u32 {
    static EVERY: OnceLock<u32> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("VICTORY_REPEAT_PROBE").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Whether the probe runs.
pub fn enabled() -> bool {
    every() != 0
}

/// Dispatches seen by pipeline that may be repeated.
static SEEN: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);

/// `pipeline`'s program has no atomics: it may be repeated.
pub fn allow(pipeline: vk::Pipeline) {
    use vk::Handle;
    if enabled() && pipeline != vk::Pipeline::null() {
        SEEN.lock().get_or_insert_with(HashMap::new).entry(pipeline.as_raw()).or_insert(0);
    }
}

fn due(seen: &mut u32, every: u32) -> bool {
    *seen = seen.wrapping_add(1);
    every != 0 && seen.is_multiple_of(every)
}

/// Whether this dispatch of `pipeline` is to be probed.
pub(crate) fn wants(pipeline: vk::Pipeline) -> bool {
    use vk::Handle;
    enabled() && SEEN.lock().as_mut().and_then(|m| m.get_mut(&pipeline.as_raw())).is_some_and(|n| due(n, every()))
}

/// The parts of a probe in order: the mark, and how many dispatches run under it.
pub(crate) const STEPS: [(u64, u32); 4] = [(COLD, 1), (WARM, 1), (TWICE, 2), (AFTER, 0)];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_split_into_part_and_pipeline() {
        let p = 0x7f12_3456_789a_u64;
        assert_eq!(split(p), (None, p));
        assert_eq!(split(crate::timestamps::START).0, None);
        assert_eq!(split(crate::timestamps::GROUP).0, None);
        for ((label, _), name) in STEPS.iter().zip(["cold", "warm", "twice", "after"]) {
            assert_eq!(split(p | label), (Some(name), p));
        }
    }

    #[test]
    fn every_nth_dispatch_is_due_and_none_when_off() {
        let mut n = 0;
        let hits: Vec<bool> = (0..6).map(|_| due(&mut n, 3)).collect();
        assert_eq!(hits, [false, false, true, false, false, true]);
        assert!(!due(&mut n, 0));
    }
}
