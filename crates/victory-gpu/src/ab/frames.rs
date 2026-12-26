//! How long the graphics queue worked on the frames of each arm of a variant A/B, whatever pipelines they ran.
//!
//! The per-pipeline samples credit the time between two completions to one pipeline, so work that overlaps
//! moves between neighbours, and what a variant does to a pipeline nobody listed is not in them at all. The
//! union of the command buffers' spans has neither fault.

use std::collections::{BTreeMap, BTreeSet};

use parking_lot::Mutex;
use victory_core::ab::Schedule;

#[derive(Default)]
struct Sum {
    /// GPU nanoseconds `(first, last)`, a buffer each; joined where they touch by [`Frames::sums`].
    spans: Vec<(u64, u64)>,
    frames: BTreeSet<u64>,
    /// What `spans` came to, while no span was added since.
    ms: Option<f64>,
}

/// By `(cycle, arm)`.
#[derive(Default)]
pub(crate) struct Frames(Mutex<BTreeMap<(u64, usize), Sum>>);

impl Frames {
    /// A buffer submitted in `frame` ran from `first` to `last`. A list takes its arm from the frame of its first
    /// bind, and the title records a frame's first lists before the present of the one before: the first frame
    /// of another arm holds both arms' work and is left out.
    fn add(&self, schedule: Schedule, frame: u64, first: u64, last: u64) {
        let arm = schedule.arm(frame);
        if last <= first || frame == 0 || schedule.arm(frame - 1) != arm {
            return;
        }
        let mut all = self.0.lock();
        let sum = all.entry((schedule.cycle(frame), arm)).or_default();
        sum.spans.push((first, last));
        sum.frames.insert(frame);
        sum.ms = None;
    }

    /// `(ms, frames)` of each.
    pub(super) fn sums(&self) -> BTreeMap<(u64, usize), (f64, u64)> {
        let mut all = self.0.lock();
        all.iter_mut()
            .map(|(at, sum)| {
                let ms = *sum.ms.get_or_insert_with(|| {
                    let ns = crate::gpu_time::union_merged_ns(&mut sum.spans);
                    // Sorted now. Late buffers may still come, so the joined spans stay.
                    sum.spans.dedup_by(|next, kept| {
                        let touch = next.0 <= kept.1;
                        if touch {
                            kept.1 = kept.1.max(next.1);
                        }
                        touch
                    });
                    ns as f64 * 1e-6
                });
                (*at, (ms, sum.frames.len() as u64))
            })
            .collect()
    }
}

/// A buffer of the graphics queue, submitted in `frame`, ran from `first` to `last` (GPU nanoseconds).
pub(crate) fn span(frame: u64, first: u64, last: u64) {
    if let Some(p) = super::variants::plan() {
        p.frames.add(p.schedule, frame, first, last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    #[test]
    fn overlap_counts_once_late_buffers_join_and_the_first_frame_of_an_arm_is_left_out() {
        let schedule = Schedule::new(2, 2);
        let f = Frames::default();
        // Frames 0 1 | 2 3 4 5 | 6 7 are the arms A B B A.
        for frame in 0..8u64 {
            let at = frame * 10 * MS;
            f.add(schedule, frame, at + 4 * MS, at + 8 * MS);
            f.add(schedule, frame, at, at + 5 * MS);
        }
        let want = |a, b| BTreeMap::from([((0, 0), a), ((0, 1), b)]);
        assert_eq!(f.sums(), want((16.0, 2), (24.0, 3)), "frame 0 has none before it; 2 and 6 begin an arm");
        f.add(schedule, 3, 37 * MS, 39 * MS);
        f.add(schedule, 3, 39 * MS, 39 * MS);
        assert_eq!(f.sums(), want((16.0, 2), (25.0, 3)));
        assert_eq!(f.sums(), want((16.0, 2), (25.0, 3)), "asked again, nothing moves");
    }
}
