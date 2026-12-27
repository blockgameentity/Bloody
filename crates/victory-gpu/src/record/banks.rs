//! `VICTORY_RING_DEPTH=<n>` (1..=16, default 16): banks of ring slots, so the
//! next submission records while the previous one still runs on the GPU.
//!
//! Every submission recorded its `n` lists into slots `0..n` and so waited,
//! before recording, for the submission before it to *finish on the GPU*
//! (slot 0 is in every submission): one submission in flight, and between two
//! of them the card idles while the CPU wakes, records and submits. On the
//! plain world load `rr1` that was 27 submissions and 85 ms of recording per
//! frame on the critical path (`perf frame ... execute 85.3`), the GPU 26 %
//! idle by its own timestamps.
//!
//! With `depth` banks the ring holds `depth * width` slots; submission `k`
//! uses bank `k % depth` (slots `bank * width .. bank * width + n`) and waits
//! only for the submission `depth` back. `depth = 1` is the old layout, slot
//! for slot. A submission wider than `width` widens every bank, which moves
//! the banks: with `depth > 1` it first waits for everything in flight.
//!
//! What else assumes one submission in flight was checked on the CPU side:
//! timestamp pools are per slot and only read once their submission is done
//! (`gpu_time::Slots`, never waits); the root-parameter ring waits on the
//! values that named its slices; the staging ring has its own waits; the
//! indirect clamp's 8 MiB landing ring wraps without a wait but takes ~30 KB/s
//! on a world load (a wrap needs minutes, a submission in flight milliseconds);
//! the mesh fallback's one scratch region is fenced by barriers, which order
//! across submissions on one queue.

use super::Recorder;

/// Banks wanted (`VICTORY_RING_DEPTH` / `VICTORY_QUEUE_OVERLAP`, `crate::overlap`), 1..=16.
pub(super) fn depth_from_env() -> usize {
    crate::overlap::policy().depth
}

/// Banks of the async compute ring (`VICTORY_ASYNC_COMPUTE=1`): those of graphics. It had one, so every compute
/// submission waited for the one before to finish on the GPU, on the release worker that issues *both* queues
/// (w266: 28.7 ms/frame of `slot_wait`). `VICTORY_ASYNC_COMPUTE_DEPTH=<n>` lowers it (`=1` = that); never deeper
/// than graphics, whose depth is what makes fences and writes honest (`crate::overlap`).
pub(super) fn compute_depth() -> usize {
    compute_depth_of(depth_from_env(), std::env::var("VICTORY_ASYNC_COMPUTE_DEPTH").ok().as_deref())
}

fn compute_depth_of(graphics: usize, wanted: Option<&str>) -> usize {
    wanted.and_then(|v| v.trim().parse::<usize>().ok()).map_or(graphics, |n| n.clamp(1, graphics.max(1)))
}

/// The first slot of `bank` for banks `width` wide.
pub(super) fn base_of(bank: usize, width: usize) -> usize {
    bank * width
}

/// The slots a submission of `lists` lists records into, in `bank` of banks
/// `width` wide (a widening starts over at bank 0).
fn range_of(width: usize, bank: usize, lists: usize) -> std::ops::Range<usize> {
    let base = if lists <= width { base_of(bank, width) } else { 0 };
    base..base + lists
}

/// The value such a submission waits for: the last one its slots ran
/// (`values`), or everything issued (`next`) before a widening of several banks.
fn wait_value(values: &[u64], width: usize, depth: usize, bank: usize, next: u64, lists: usize) -> u64 {
    if depth > 1 && lists > width {
        return next;
    }
    let r = range_of(width, bank, lists);
    let end = r.end.min(values.len());
    values.get(r.start.min(end)..end).map_or(0, |v| v.iter().copied().max().unwrap_or(0))
}

/// The banks in rotation: the ring's own `eff`, or what an arm of the in-run A/B says (`live`), of the `depth` that were
/// made. Every slot waits for the value it last carried, so the number may change after any submission: banks left out
/// rest until they come back, and after a shrink the older submissions are finished within one turn of the new rotation.
/// A ring of one bank stays so: its fences and writes are told early (`crate::overlap`).
fn rotation(eff: usize, depth: usize, live: Option<u8>) -> usize {
    match live {
        Some(n) if depth > 1 => usize::from(n).clamp(2, depth),
        _ => eff,
    }
}

impl Recorder {
    /// Before recording: counts what the GPU still holds (`ring.*`, [`super::inflight`]) and lets
    /// `VICTORY_QUEUE_OVERLAP=auto` ([`super::adapt`]) add a bank when the ring ran the GPU dry.
    pub(super) fn note_record_start(&mut self, is_compute: bool) {
        let blocked = std::mem::take(&mut self.blocked);
        if is_compute {
            return;
        }
        let completed = self.completed().unwrap_or(self.next);
        super::inflight::note(self.next, completed);
        let in_flight = self.next.saturating_sub(completed);
        if let Some(grown) = self.adapt.as_mut().and_then(|a| a.note(blocked, in_flight)) {
            self.eff = grown;
            super::inflight::set_eff(grown, true);
            tracing::info!(depth = grown, "queue overlap auto: the ring ran the GPU dry, one more bank");
        }
    }

    /// Whether the submission about to record waited for its ring slot ([`adapt`] reads it).
    pub(crate) fn note_blocked(&mut self, blocked: bool) {
        self.blocked = blocked;
    }

    /// The slots the next submission of `lists` lists records into.
    pub(super) fn next_range(&self, lists: usize) -> std::ops::Range<usize> {
        range_of(self.slots, self.bank, lists)
    }

    /// The timeline value the next submission of `lists` lists must see
    /// reached before it records (0 = none).
    pub(super) fn next_wait_value(&self, lists: usize) -> u64 {
        wait_value(&self.slot_values, self.slots, self.depth, self.bank, self.next, lists)
    }

    /// Makes every bank at least `needed` slots wide. With more than one bank
    /// the caller has waited for [`next_wait_value`](Self::next_wait_value),
    /// which for a widening is everything in flight, so the new layout starts
    /// with every slot free.
    pub(super) fn ensure_slots(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.slots {
            return Ok(());
        }
        let total = needed * self.depth;
        self.ring.ensure(total)?;
        if self.depth > 1 {
            self.slot_values.iter_mut().for_each(|v| *v = 0);
            self.bank = 0;
        }
        self.slot_values.resize(total, 0);
        self.slots_scratch = (0..total).collect();
        self.slots = needed;
        Ok(())
    }

    /// After a submission: its slots carry `value`, and the next bank is next.
    pub(super) fn mark_submitted(&mut self, range: std::ops::Range<usize>, value: u64) {
        for v in self.slot_values.iter_mut().take(range.end).skip(range.start) {
            *v = value;
        }
        self.timing.submitted(range, value);
        let live = victory_core::ab::live::number(victory_core::ab::live::Live::QueueOverlap);
        self.bank = (self.bank + 1) % rotation(self.eff, self.depth, live);
    }
}

#[cfg(test)]
mod tests {
    use super::{base_of, compute_depth_of, range_of, rotation, wait_value};

    #[test]
    fn the_compute_ring_is_as_deep_as_graphics_and_never_deeper() {
        assert_eq!(compute_depth_of(16, None), 16);
        assert_eq!(compute_depth_of(16, Some("1")), 1);
        assert_eq!(compute_depth_of(16, Some("4")), 4);
        assert_eq!(compute_depth_of(16, Some("0")), 1);
        assert_eq!(compute_depth_of(16, Some("x")), 16);
        // A rolled-back graphics ring keeps compute at one: fences are told early there.
        assert_eq!(compute_depth_of(1, None), 1);
        assert_eq!(compute_depth_of(1, Some("8")), 1);
        // w266: the lane's k-th submission waited for k-1. At depth it waits for none of the first 16.
        assert_eq!(waits(1, 64, &[1; 4]), vec![0, 1, 2, 3]);
        assert_eq!(waits(compute_depth_of(16, None), 64, &[1; 18])[15..], [0, 1, 2]);
    }

    /// Replays the bookkeeping of `subs` submissions (lists each) and returns
    /// the value each one waited for before recording.
    fn waits(depth: usize, width: usize, subs: &[usize]) -> Vec<u64> {
        let mut values = vec![0u64; width * depth];
        let (mut bank, mut next) = (0usize, 0u64);
        let mut out = Vec::new();
        for &n in subs {
            out.push(wait_value(&values, width, depth, bank, next, n));
            next += 1;
            for v in &mut values[range_of(width, bank, n)] {
                *v = next;
            }
            bank = (bank + 1) % depth;
        }
        out
    }

    #[test]
    fn one_bank_waits_for_the_submission_before_two_banks_for_the_one_before_that() {
        // The old layout: every submission waits for its predecessor.
        assert_eq!(waits(1, 4, &[1, 2, 1, 3]), vec![0, 1, 2, 3]);
        // Two banks: submission k waits for k - 2, so one is always in flight.
        assert_eq!(waits(2, 4, &[1, 2, 1, 3, 1]), vec![0, 0, 1, 2, 3]);
        // Three banks (default): submission k waits for k - 3, keeping 3 in flight.
        assert_eq!(waits(3, 4, &[1, 2, 1, 3, 1, 2, 4]), vec![0, 0, 0, 1, 2, 3, 4]);
        // A wider submission only waits for what its own slots last ran.
        assert_eq!(waits(2, 4, &[1, 1, 4]), vec![0, 0, 1]);
    }

    #[test]
    fn depth_three_cycles_three_disjoint_banks_and_drains_before_widening() {
        let width = 4;
        let depth = 3;
        let mut values = vec![0u64; width * depth];
        let (mut bank, mut next) = (0usize, 0u64);
        let expected_banks = [0usize, 1, 2, 0, 1, 2];
        for (step, &expected_bank) in expected_banks.iter().enumerate() {
            assert_eq!(bank, expected_bank);
            let wait = wait_value(&values, width, depth, bank, next, 3);
            let expected_wait = if step < depth { 0 } else { (step + 1 - depth) as u64 };
            assert_eq!(wait, expected_wait, "step {step} wait mismatch");
            let r = range_of(width, bank, 3);
            assert_eq!(r, (bank * width)..(bank * width + 3));
            next += 1;
            for v in &mut values[r] {
                *v = next;
            }
            bank = (bank + 1) % depth;
        }
        // Widening from width 4 -> 6 with depth 3 must wait for the newest issued submission (next = 6).
        assert_eq!(wait_value(&values, width, depth, bank, next, 6), 6);
    }

    #[test]
    fn a_widening_of_several_banks_waits_for_everything_issued() {
        let values = vec![3, 0, 4, 0];
        assert_eq!(wait_value(&values, 2, 2, 1, 4, 3), 4);
        // One bank keeps the old rule: the slots it covers.
        assert_eq!(wait_value(&[3, 2], 2, 1, 0, 9, 3), 3);
    }

    #[test]
    fn banks_are_disjoint_and_one_bank_is_the_old_layout() {
        assert_eq!(base_of(0, 64), 0);
        assert_eq!(base_of(1, 64), 64);
        // depth 1: bank is always 0, so slots 0..n as before.
        let r: Vec<_> = (0..3).map(|b| base_of(b, 8)..base_of(b, 8) + 8).collect();
        assert!(r.windows(2).all(|w| w[0].end <= w[1].start));
    }

    /// The bookkeeping of `Recorder` (`next_wait_value`, `ensure_slots`, `mark_submitted`) over
    /// an adversarial GPU that finishes only what a wait forces (so as many submissions as the
    /// ring allows stay in flight), for a deterministic pseudo-random run of list counts.
    /// The two promises `VICTORY_QUEUE_OVERLAP` rests on:
    /// 1. a submission never records into a slot whose last submission is not complete;
    /// 2. at most `depth` submissions are unfinished once one is issued.
    fn run(depth: usize, seed: u64, submissions: usize, max_lists: usize) {
        let mut rng = seed | 1;
        let mut next_rand = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut width, mut bank, mut next, mut completed) = (2usize, 0usize, 0u64, 0u64);
        let mut values = vec![0u64; width * depth];
        for _ in 0..submissions {
            let lists = 1 + (next_rand() as usize) % max_lists;
            let wait = wait_value(&values, width, depth, bank, next, lists);
            // The GPU runs only as far as the wait demands.
            completed = completed.max(wait);
            if lists > width {
                // `ensure_slots`: with banks the caller waited for everything in flight.
                if depth > 1 {
                    assert_eq!(completed, next, "a widening of {depth} banks starts with the queue drained");
                    values.iter_mut().for_each(|v| *v = 0);
                    bank = 0;
                }
                width = lists;
                values.resize(width * depth, 0);
            }
            let range = range_of(width, bank, lists);
            assert!(
                values[range.clone()].iter().all(|&v| v <= completed),
                "depth {depth}: slots {range:?} recorded while their last submission ({:?}) was in flight (completed {completed})",
                &values[range.clone()]
            );
            next += 1;
            for v in &mut values[range] {
                *v = next;
            }
            bank = (bank + 1) % depth;
            assert!(next - completed <= depth as u64, "depth {depth}: {} submissions unfinished", next - completed);
        }
    }

    /// [`run`] with the rotation growing from `start` to `max` banks, one bank every `every` submissions
    /// (`VICTORY_QUEUE_OVERLAP=auto`: all `max` are allocated, `Recorder::mark_submitted` rotates `eff`).
    fn run_growing(start: usize, max: usize, every: usize, seed: u64, submissions: usize, max_lists: usize) {
        let mut rng = seed | 1;
        let mut next_rand = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut width, mut bank, mut next, mut completed, mut eff) = (2usize, 0usize, 0u64, 0u64, start);
        let mut values = vec![0u64; width * max];
        for step in 0..submissions {
            if step > 0 && step % every == 0 && eff < max {
                eff += 1;
            }
            let lists = 1 + (next_rand() as usize) % max_lists;
            let wait = wait_value(&values, width, max, bank, next, lists);
            completed = completed.max(wait);
            if lists > width {
                assert_eq!(completed, next, "a widening starts with the queue drained");
                values.iter_mut().for_each(|v| *v = 0);
                bank = 0;
                width = lists;
                values.resize(width * max, 0);
            }
            let range = range_of(width, bank, lists);
            assert!(
                values[range.clone()].iter().all(|&v| v <= completed),
                "start {start} max {max}: slots {range:?} recorded while in flight (step {step}, eff {eff})"
            );
            next += 1;
            for v in &mut values[range] {
                *v = next;
            }
            bank = (bank + 1) % eff;
            assert!(next - completed <= eff as u64, "{} unfinished with {eff} banks in rotation", next - completed);
        }
    }

    #[test]
    fn a_growing_rotation_never_records_into_a_slot_in_flight_and_is_bounded_by_its_depth() {
        for seed in 1..=24u64 {
            for (start, every) in [(3, 7), (3, 50), (1, 5), (4, 1)] {
                run_growing(start, crate::overlap::MAX_DEPTH, every, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), 600, 9);
            }
        }
    }

    #[test]
    fn a_rotation_that_shrinks_and_grows_never_records_into_a_slot_in_flight() {
        let max = crate::overlap::MAX_DEPTH;
        for seed in 1..=24u64 {
            for (arms, block) in [([None, Some(4)], 40), ([Some(4), Some(8)], 23), ([Some(2), None], 7), ([Some(16), Some(3)], 5)] {
                let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                let mut lists_of = move || {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    1 + rng as usize % 9
                };
                let (mut width, mut bank, mut next, mut completed) = (2usize, 0usize, 0u64, 0u64);
                let mut values = vec![0u64; width * max];
                for step in 0..600 {
                    let eff = rotation(max, max, arms[step / block % 2]);
                    let lists = lists_of();
                    completed = completed.max(wait_value(&values, width, max, bank, next, lists));
                    if lists > width {
                        assert_eq!(completed, next, "a widening starts with the queue drained");
                        width = lists;
                        values = vec![0; width * max];
                        bank = 0;
                    }
                    let range = range_of(width, bank, lists);
                    assert!(values[range.clone()].iter().all(|&v| v <= completed), "{arms:?} step {step}: slots {range:?} in flight");
                    next += 1;
                    values[range].fill(next);
                    bank = (bank + 1) % eff;
                    assert!(next - completed <= max as u64);
                }
            }
        }
    }

    #[test]
    fn a_shrunk_rotation_is_as_shallow_as_asked_after_one_turn() {
        let (max, width) = (crate::overlap::MAX_DEPTH, 1);
        let mut values = vec![0u64; max];
        let (mut bank, mut next, mut completed) = (0usize, 0u64, 0u64);
        let mut in_flight = Vec::new();
        for step in 0..60 {
            let eff = rotation(max, max, (step >= 40).then_some(4));
            completed = completed.max(wait_value(&values, width, max, bank, next, 1));
            next += 1;
            values[bank] = next;
            bank = (bank + 1) % eff;
            in_flight.push(next - completed);
        }
        assert_eq!(in_flight[39], max as u64);
        assert!(in_flight[45..].iter().all(|&n| n <= 4), "{in_flight:?}");
    }

    #[test]
    fn an_arm_never_leaves_the_ring_that_was_made() {
        assert_eq!(rotation(16, 16, None), 16);
        assert_eq!(rotation(16, 16, Some(4)), 4);
        assert_eq!(rotation(8, 8, Some(16)), 8);
        assert_eq!(rotation(16, 16, Some(0)), 2);
        // One bank (and the async compute ring): fences are told early there.
        assert_eq!(rotation(1, 1, Some(4)), 1);
    }

    #[test]
    fn no_slot_is_recorded_while_in_flight_and_depth_bounds_the_unfinished() {
        for depth in 1..=crate::overlap::MAX_DEPTH {
            for seed in 1..=24u64 {
                run(depth, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), 400, 9);
            }
        }
    }

    #[test]
    fn the_other_rings_are_sized_for_the_deepest_overlap() {
        // `VICTORY_QUEUE_OVERLAP` and `VICTORY_RING_DEPTH` clamp at `overlap::MAX_DEPTH`.
        let deepest = crate::overlap::decide(Some(99), Some(99), None).depth;
        assert_eq!(deepest, crate::overlap::MAX_DEPTH);
        assert_eq!(deepest, 16);
        // The guard table's generations: one publish per submission at most, a slot comes back
        // only this many publishes later, far past any dispatch that read its pointer.
        assert!(victory_vulkan::sanitize_publish::GENERATIONS >= 8 * deepest);
        // A retired image or import outlives the submissions in flight and the lists recorded but
        // not yet issued (`remap::MARGIN`).
        assert!(crate::remap::MARGIN >= 32 * deepest as u64);
    }
}
