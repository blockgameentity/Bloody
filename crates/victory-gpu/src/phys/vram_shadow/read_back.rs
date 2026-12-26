//! The ranges written by programs whose output the CPU reads (`steady::reads_back`): no wide shadow for them (`wide.rs`).
//!
//! **Why one sighting is no proof.** What a dispatch writes is read from its root tables, and the walk (`taint/walk.rs`) takes the first 16
//! descriptors of each whatever its length: a shorter table is followed by its neighbour in the title's arena, and the neighbour's views are
//! charged to this program too. In w304 and w305 meshlet culling "wrote" the particle counters that way, and four read-back programs the sprite
//! counters, once each in 117 sampled frames. A program that does write a range for the CPU does so every frame, or every third (its three
//! copies take turns).
//!
//! So with `VICTORY_VRAM_SHADOW_ATOMICS=1` a range is settled as read back once it was seen in [`NEEDED`] frames of [`WINDOW`]. Without the
//! switch the first sighting settles it, as before; so it does where the frame is not known. A settled range stays settled.

/// Frames with a sighting that settle a range, and the frames they must lie in: every third frame gives 4 in 10.
const NEEDED: u32 = 4;
const WINDOW: u64 = 16;
/// Ranges kept; with more settled ones no wide range is admitted at all.
const MOST: usize = 256;

#[derive(Clone, Copy, Debug)]
struct Sight {
    start: u64,
    end: u64,
    /// The frames of the last [`NEEDED`] sightings, oldest first (`None`: fewer).
    frames: [Option<u64>; NEEDED as usize],
    settled: bool,
}

impl Sight {
    fn seen(&mut self, frame: u64) {
        if self.frames.last().copied().flatten() != Some(frame) {
            self.frames.rotate_left(1);
            *self.frames.last_mut().expect("NEEDED > 0") = Some(frame);
        }
        self.settled |= self.frames[0].is_some_and(|f| frame.saturating_sub(f) < WINDOW);
    }

    fn old(&self, frame: u64) -> bool {
        !self.settled && self.frames.last().copied().flatten().is_none_or(|f| frame.saturating_sub(f) >= WINDOW)
    }
}

pub(super) struct Book {
    all: Vec<Sight>,
    /// More ranges than [`MOST`].
    full: bool,
}

impl Book {
    pub(super) const fn new() -> Book {
        Book { all: Vec::new(), full: false }
    }

    /// `[start, end)` was written by a read-back program in `frame` (`u64::MAX`: not known); `count`: one sighting is no proof. Whether later
    /// frames still matter.
    pub(super) fn note(&mut self, start: u64, end: u64, frame: u64, count: bool) -> bool {
        let at = match self.all.iter().position(|s| (s.start, s.end) == (start, end)) {
            Some(i) => i,
            None => {
                if self.all.len() >= MOST {
                    self.all.retain(|s| !s.old(frame));
                }
                if self.all.len() >= MOST {
                    self.full = true;
                    return false;
                }
                self.all.push(Sight { start, end, frames: [None; NEEDED as usize], settled: false });
                self.all.len() - 1
            }
        };
        let s = &mut self.all[at];
        if !count || frame == u64::MAX {
            s.settled = true;
        } else if !s.settled {
            s.seen(frame);
        }
        !s.settled
    }

    /// Whether the CPU reads bytes of `[start, end)`, or it cannot be said.
    pub(super) fn holds(&self, start: u64, end: u64) -> bool {
        self.full || self.all.iter().any(|s| s.settled && s.start < end && start < s.end)
    }

    /// Ranges settled and ranges only sighted.
    pub(super) fn counts(&self) -> (u64, u64) {
        let n = self.all.iter().filter(|s| s.settled).count();
        (n as u64, (self.all.len() - n) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: (u64, u64) = (0x1000, 0x1800);

    fn after(frames: impl IntoIterator<Item = u64>) -> bool {
        let mut b = Book::new();
        for f in frames {
            b.note(R.0, R.1, f, true);
        }
        b.holds(R.0, R.1)
    }

    #[test]
    fn a_ring_of_three_settles_in_ten_frames_and_stray_sightings_do_not() {
        assert!(after((0..10).step_by(3)));
        assert!(!after((0..9).step_by(3)));
        assert!(after(0..4));
        assert!(!after([7; 40]), "one frame counts once");
        assert!(!after((0..2000).step_by(16)));
        // Late, after strays: still found, and it stays.
        assert!(after([0, 100, 101, 400, 401, 402, 403, 9000]));
    }

    #[test]
    fn the_first_sighting_settles_without_the_count_or_the_frame() {
        for (frame, count) in [(5, false), (u64::MAX, true)] {
            let mut b = Book::new();
            assert!(!b.note(R.0, R.1, frame, count));
            assert!(b.holds(0x17ff, 0x2000) && !b.holds(0x1800, 0x2000) && !b.holds(0, 0x1000));
            assert_eq!(b.counts(), (1, 0));
        }
    }

    #[test]
    fn a_full_book_drops_old_strays_and_refuses_everything_once_all_are_settled() {
        let mut b = Book::new();
        for i in 0..MOST as u64 {
            b.note(i << 12, (i << 12) + 8, 0, true);
        }
        assert!(b.note(1 << 40, (1 << 40) + 8, 100, true));
        assert!(!b.holds(0, u64::MAX) && b.counts() == (0, 1));
        for i in 0..=MOST as u64 {
            b.note(i << 12, (i << 12) + 8, 100, false);
        }
        assert!(b.holds(1 << 50, (1 << 50) + 8));
    }
}
