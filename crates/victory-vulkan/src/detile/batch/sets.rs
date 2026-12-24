//! One worker's descriptor handles for one pool. Gens owns the lifetime
//! decision. On a completed generation rewind the cursor instead of resetting
//! the Vulkan pool. Every handle gets a fresh storage-image write before use.
use ash::vk;
use smallvec::SmallVec;

type Handles = SmallVec<[vk::DescriptorSet; 16]>;

#[derive(Default)]
pub(super) struct PoolSets {
    handles: Vec<vk::DescriptorSet>,
    next: usize,
}

impl PoolSets {
    /// Only after Gens has observed zero pending sets and timeline completion.
    pub(super) fn rewind(&mut self) {
        self.next = 0;
    }

    pub(super) fn take(
        &mut self,
        count: usize,
        out: &mut Handles,
        allocate: impl FnOnce(usize, &mut Handles) -> Result<(), String>,
    ) -> Result<(), String> {
        let end = self.next + count;
        debug_assert!(end <= super::SETS_PER_POOL as usize);
        if end > self.handles.len() {
            // Amortize driver calls over 64 sets, bounded by the existing pool.
            let goal = end.next_multiple_of(64).min(super::SETS_PER_POOL as usize);
            let mut fresh = Handles::new();
            allocate(goal - self.handles.len(), &mut fresh)?;
            self.handles.extend_from_slice(&fresh);
        }
        out.clear();
        out.extend_from_slice(&self.handles[self.next..end]);
        self.next = end;
        Ok(())
    }
}

/// One conservative completion snapshot per worker batch. A stale snapshot
/// can only delay reclamation. An empty batch always starts with a fresh poll.
#[derive(Default)]
pub(super) struct BatchProgress(u64);

impl BatchProgress {
    pub(super) fn sample(&mut self, first: bool, poll: impl FnOnce() -> u64) -> u64 {
        if first {
            self.0 = poll();
        }
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::super::SETS_PER_POOL;
    use crate::detile::gens::{Alloc, Gens};
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn completion_is_sampled_once_until_release() {
        let mut progress = BatchProgress::default();
        for done in [0, 3, 42] {
            assert_eq!(progress.sample(true, || done), done);
            for _ in 1..16 {
                assert_eq!(
                    progress.sample(false, || panic!("extra timeline poll")),
                    done
                );
            }
        }
    }

    #[test]
    fn disjoint_until_completed_then_reused_across_different_mip_counts() {
        let mut sets = PoolSets::default();
        let mut gens = Gens::new(SETS_PER_POOL, 1);
        gens.add(0);
        let mut out = Handles::new();
        let mut allocated = 0;
        let mut calls = 0;
        let mut allocate = |n: usize, fresh: &mut Handles| {
            calls += 1;
            for _ in 0..n {
                allocated += 1;
                fresh.push(vk::DescriptorSet::from_raw(allocated));
            }
            Ok(())
        };
        for (n, done, start) in [(7, 0, 1), (12, 0, 8), (51, 4, 20), (8, 5, 1)] {
            let Alloc::Use { idx: 0, resets } = gens.alloc(n, done) else {
                panic!()
            };
            for _ in resets {
                sets.rewind();
            }
            sets.take(n as usize, &mut out, &mut allocate).unwrap();
            assert_eq!(
                out.iter().map(|s| s.as_raw()).collect::<Vec<_>>(),
                (start..start + u64::from(n)).collect::<Vec<_>>()
            );
            gens.stamp(0, n, 5);
        }
        assert_eq!((calls, allocated), (2, 128));
    }

    #[test]
    fn failed_growth_preserves_cursor_and_does_not_publish_partial_handles() {
        let mut sets = PoolSets::default();
        let mut out = Handles::new();
        sets.take(63, &mut out, |n, fresh| {
            fresh.extend((1..=n).map(|i| vk::DescriptorSet::from_raw(i as u64)));
            Ok(())
        })
        .unwrap();
        assert!(
            sets.take(2, &mut out, |_, fresh| {
                fresh.push(vk::DescriptorSet::null());
                Err("failed".into())
            })
            .is_err()
        );
        sets.take(1, &mut out, |_, _| panic!()).unwrap();
        assert_eq!(out[0].as_raw(), 64);
        sets.take(SETS_PER_POOL as usize - 64, &mut out, |n, fresh| {
            assert_eq!(n, SETS_PER_POOL as usize - 64);
            fresh.resize(n, vk::DescriptorSet::from_raw(65));
            Ok(())
        })
        .unwrap();
    }
}
