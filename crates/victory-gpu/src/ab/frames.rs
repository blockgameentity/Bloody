//! How long the graphics queue worked on the frames of each arm of a variant A/B, whatever pipelines they ran.
//!
//! The per-pipeline samples credit the time between two completions to one pipeline, so work that overlaps
//! moves between neighbours, and what a variant does to a pipeline nobody listed is not in them at all. The
//! union of the command buffers' spans has neither fault.

use std::collections::{BTreeMap, BTreeSet};

use parking_lot::Mutex;
use victory_core::ab::Schedule;

/// Between which presents the title made a call: a frame's submissions are the calls between two of them. Neither
/// `crate::frame::current` at the call nor at the recording says that. It ticks at the title's frame origin, in the
/// middle of the submissions of the frame before, and the release worker records one or two presents after the call
/// (w362: 70 % of the submissions), so the arms ran into each other and the cycles scattered three times as much.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Called {
    /// Presents the title had made (0: before its first).
    present: u64,
    /// `crate::frame::current` at the last of them, which the arms of lists go by.
    frame: u64,
}

static CALLED: Mutex<Called> = Mutex::new(Called { present: 0, frame: 0 });

/// The title presents, on its own thread.
pub(super) fn presented() {
    let mut called = CALLED.lock();
    *called = Called { present: called.present + 1, frame: crate::frame::current() };
}

/// For a call the title makes now.
pub(crate) fn called() -> Called {
    if super::variants::on() { *CALLED.lock() } else { Called::default() }
}

#[derive(Default)]
struct Sum {
    /// GPU nanoseconds `(first, last)`, a buffer each; joined where they touch by [`Frames::sums`].
    spans: Vec<(u64, u64)>,
    /// The present before each frame: two frames can begin under one frame number.
    presents: BTreeSet<u64>,
    /// What `spans` came to, while no span was added since.
    ms: Option<f64>,
}

/// By `(cycle, arm)`.
#[derive(Default)]
pub(crate) struct Frames(Mutex<BTreeMap<(u64, usize), Sum>>);

impl Frames {
    /// A buffer submitted by a call `at` ran from `first` to `last`. A list takes its arm from the frame of its first
    /// bind, and the title records a frame's first lists before the present of the one before: the first frame
    /// of another arm holds both arms' work and is left out.
    fn add(&self, schedule: Schedule, at: Called, first: u64, last: u64) {
        let Called { present, frame } = at;
        let arm = schedule.arm(frame);
        if last <= first || frame == 0 || schedule.arm(frame - 1) != arm {
            return;
        }
        let mut all = self.0.lock();
        let sum = all.entry((schedule.cycle(frame), arm)).or_default();
        sum.spans.push((first, last));
        sum.presents.insert(present);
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
                (*at, (ms, sum.presents.len() as u64))
            })
            .collect()
    }
}

/// A buffer of the graphics queue, submitted by a call `at`, ran from `first` to `last` (GPU nanoseconds).
pub(crate) fn span(at: Called, first: u64, last: u64) {
    if let Some(p) = super::variants::plan() {
        p.frames.add(p.schedule, at, first, last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    fn call(frame: u64) -> Called {
        Called { present: frame, frame }
    }

    /// 40 submissions of 4 buffers a frame, `(present, first, last)`: 20 ms of GPU time in the base's frames, 23 ms in
    /// the arm's. The arm of a frame's lists is that of the frame number at the present before it.
    fn submissions(schedule: Schedule, frames: u64) -> Vec<(u64, u64, u64)> {
        let mut now = 0;
        let mut out = Vec::new();
        for present in 0..frames {
            let own = if schedule.arm(present) == 0 { 20 * MS } else { 23 * MS } / 160;
            for _ in 0..160 {
                out.push((present, now, now + own));
                now += own;
            }
            now += MS;
        }
        out
    }

    #[test]
    fn a_frame_is_every_buffer_between_two_presents_however_late_it_was_recorded() {
        let schedule = Schedule::new(2, 4);
        let all = submissions(schedule, 16 * 20);
        let per_frame = |label: &dyn Fn(u64, usize) -> Called| {
            let f = Frames::default();
            for (i, &(present, first, last)) in all.iter().enumerate() {
                f.add(schedule, label(present, i), first, last);
            }
            // Whole cycles: the run's first frame has none before it, and late labels pass its last.
            let mut sums = f.sums();
            sums.retain(|(c, _), _| (1..20).contains(c));
            assert!(sums.len() == 38 && sums.values().all(|(_, n)| *n == 7), "{sums:?}");
            let of = |arm| {
                let (ms, n) = sums.iter().filter(|((_, a), _)| *a == arm).fold((0.0, 0), |s, (_, v)| (s.0 + v.0, s.1 + v.1));
                ms / n as f64
            };
            (of(0), of(1))
        };
        // By the call: the whole 160 buffers of each frame, and none of the other arm's.
        let (base, arm) = per_frame(&|present, _| call(present));
        assert!((base - 20.0).abs() < 1e-6 && (arm - 23.0).abs() < 1e-6, "{base} {arm}");
        // By the recording, up to two presents later: the arms hold each other's work.
        let (base, arm) = per_frame(&|present, i| call(present + (i as u64 % 160) / 60));
        assert!(arm - base < 2.9, "{base} {arm}");
    }

    /// Two presents under one frame number, then none under the next: still as many frames as presents.
    #[test]
    fn frames_are_counted_by_presents() {
        let schedule = Schedule::new(2, 4);
        let f = Frames::default();
        for (present, frame) in [(1, 1), (2, 2), (3, 2)] {
            f.add(schedule, Called { present, frame }, present * 10 * MS, present * 10 * MS + 4 * MS);
        }
        assert_eq!(f.sums(), BTreeMap::from([((0, 0), (12.0, 3))]));
    }

    /// `--ab-switches` alternates under the variants (w362: 3 arms of 20 presents, 2 of 4 frames). The frames counted
    /// for the two variant arms hold every switch arm equally often, at whatever frame the switches began.
    #[test]
    fn the_counted_frames_of_both_arms_hold_every_switch_arm_equally() {
        let (variants, switches) = (Schedule::new(2, 4), Schedule::new(3, 20));
        for began in 0..5 {
            let mut held = [[0; 3]; 2];
            for frame in 240..480u64 {
                let arm = variants.arm(frame);
                if variants.arm(frame - 1) == arm {
                    held[arm][switches.arm(frame - began)] += 1;
                }
            }
            assert_eq!(held, [[35; 3]; 2], "began {began}");
        }
    }

    #[test]
    fn overlap_counts_once_late_buffers_join_and_the_first_frame_of_an_arm_is_left_out() {
        let schedule = Schedule::new(2, 2);
        let f = Frames::default();
        // Frames 0 1 | 2 3 4 5 | 6 7 are the arms A B B A.
        for frame in 0..8u64 {
            let at = frame * 10 * MS;
            f.add(schedule, call(frame), at + 4 * MS, at + 8 * MS);
            f.add(schedule, call(frame), at, at + 5 * MS);
        }
        let want = |a, b| BTreeMap::from([((0, 0), a), ((0, 1), b)]);
        assert_eq!(f.sums(), want((16.0, 2), (24.0, 3)), "frame 0 has none before it; 2 and 6 begin an arm");
        f.add(schedule, call(3), 37 * MS, 39 * MS);
        f.add(schedule, call(3), 39 * MS, 39 * MS);
        assert_eq!(f.sums(), want((16.0, 2), (25.0, 3)));
        assert_eq!(f.sums(), want((16.0, 2), (25.0, 3)), "asked again, nothing moves");
    }
}
