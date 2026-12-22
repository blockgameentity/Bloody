//! Runtime switches flipped in blocks of presents. A block's first `settle` presents are not measured: the
//! frames in flight and the caches still carry the arm before.

use victory_core::ab::{Schedule, file::Block, live};

/// What the driver reads of the world, so its bookkeeping is tested without one.
pub(crate) trait World {
    fn now_ns(&mut self) -> u64;
    fn timers(&mut self) -> Vec<(String, u64, u64)>;
    fn set(&mut self, s: live::Live, on: Option<bool>);
}

pub(crate) struct Now;

impl World for Now {
    fn now_ns(&mut self) -> u64 {
        victory_core::critpath::now_ns()
    }

    fn timers(&mut self) -> Vec<(String, u64, u64)> {
        crate::counters::stage_totals()
    }

    fn set(&mut self, s: live::Live, on: Option<bool>) {
        live::set(s, on);
    }
}

struct Measure {
    first: u64,
    began: u64,
    timers: Vec<(String, u64, u64)>,
}

pub(crate) struct Driver {
    arms: Vec<Vec<(live::Live, bool)>>,
    schedule: Schedule,
    settle: u64,
    block: Option<u64>,
    measure: Option<Measure>,
    origin: Option<u64>,
    pub(crate) blocks: Vec<Block>,
}

impl Driver {
    pub(crate) fn new(arms: Vec<Vec<(live::Live, bool)>>, schedule: Schedule, settle: u64) -> Self {
        Self { arms, schedule, settle, block: None, measure: None, origin: None, blocks: Vec::new() }
    }

    /// Present `number` ended a frame; the frames after it run under its block's arm.
    pub(crate) fn present(&mut self, number: u64, world: &mut impl World) {
        let block = self.schedule.block_of(number);
        if self.block != Some(block) {
            self.close(number, world);
            self.block = Some(block);
            self.apply(self.schedule.arm(number), world);
        }
        if number % self.schedule.block == self.settle {
            let began = world.now_ns();
            self.origin.get_or_insert(began);
            self.measure = Some(Measure { first: number, began, timers: world.timers() });
        }
    }

    /// Ends the measured part of the running block at present `number` (its last frame ran under its arm).
    fn close(&mut self, number: u64, world: &mut impl World) {
        let (Some(m), Some(block)) = (self.measure.take(), self.block) else {
            return;
        };
        if number <= m.first {
            return;
        }
        let now = world.now_ns();
        let timers = world
            .timers()
            .into_iter()
            .filter_map(|(name, ns, n)| {
                let (ns0, n0) = m.timers.iter().find(|t| t.0 == name).map_or((0, 0), |t| (t.1, t.2));
                let (ns, n) = (ns.saturating_sub(ns0), n.saturating_sub(n0));
                (n > 0).then_some((name, ns, n))
            })
            .collect();
        let frame = block * self.schedule.block;
        self.blocks.push(Block {
            cycle: self.schedule.cycle(frame),
            arm: self.schedule.arm(frame),
            first: m.first + 1,
            last: number,
            frames: number - m.first,
            wall_ns: now.saturating_sub(m.began),
            at_s: m.began.saturating_sub(self.origin.unwrap_or(m.began)) as f64 / 1e9,
            timers,
        });
    }

    /// Arm 0 gives every switch back to its own variable; arm `i` forces its list and gives back the others.
    fn apply(&self, arm: usize, world: &mut impl World) {
        for (_, s) in live::SWITCHES {
            let wanted = arm.checked_sub(1).and_then(|i| self.arms.get(i)).and_then(|a| a.iter().find(|(x, _)| x == s)).map(|x| x.1);
            if self.arms.iter().flatten().any(|(x, _)| x == s) {
                world.set(*s, wanted);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use live::Live;

    #[derive(Default)]
    struct Fake {
        t: u64,
        stamp: u64,
        on: Option<bool>,
        sets: u32,
    }

    impl World for Fake {
        fn now_ns(&mut self) -> u64 {
            self.t
        }
        fn timers(&mut self) -> Vec<(String, u64, u64)> {
            vec![("table_stamp".into(), self.stamp, self.t / 10)]
        }
        fn set(&mut self, _: Live, on: Option<bool>) {
            self.on = on;
            self.sets += 1;
        }
    }

    #[test]
    fn blocks_flip_abba_and_only_settled_frames_are_measured() {
        let (block, settle) = (10, 3);
        let mut d = Driver::new(vec![vec![(Live::BindFacts, false)]], Schedule::new(2, block), settle);
        let mut w = Fake::default();
        for n in 0..=80 {
            // The frame that ends here ran under the arm set before: slower with the switch off.
            let cost = if w.on == Some(false) { 20 } else { 10 };
            w.t += cost;
            w.stamp += cost / 2;
            d.present(n, &mut w);
        }
        assert_eq!(d.blocks.len(), 8);
        assert_eq!(d.blocks.iter().map(|b| b.arm).collect::<Vec<_>>(), [0, 1, 1, 0, 0, 1, 1, 0]);
        for b in &d.blocks {
            assert_eq!(b.frames, block - settle);
            assert_eq!(b.last - b.first + 1, b.frames);
            let per_frame = if b.arm == 0 { 10 } else { 20 };
            assert_eq!(b.wall_ns, per_frame * b.frames, "no frame of the other arm in {b:?}");
            assert_eq!(b.timers[0].1, per_frame / 2 * b.frames);
        }
    }
}
