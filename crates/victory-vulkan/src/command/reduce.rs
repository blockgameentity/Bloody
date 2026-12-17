//! Global dependencies in one vkCmdPipelineBarrier2 share a synchronization
//! point. Keep a single witness for each removed dependency. Combining masks
//! from different witnesses could lose a producer/consumer pair.

use ash::vk::MemoryBarrier2;

fn covers(a: &MemoryBarrier2<'_>, b: &MemoryBarrier2<'_>) -> bool {
    a.p_next.is_null()
        && b.p_next.is_null()
        && a.src_stage_mask.contains(b.src_stage_mask)
        && a.dst_stage_mask.contains(b.dst_stage_mask)
        && a.src_access_mask.contains(b.src_access_mask)
        && a.dst_access_mask.contains(b.dst_access_mask)
}

/// Only compare literal bits. Even aggregate stage flags need no expansion
/// for this sufficient (but deliberately incomplete) test.
pub(super) fn globals(memory: &mut smallvec::SmallVec<[MemoryBarrier2<'_>; 4]>) {
    // Bound the quadratic work for unusually large batches. The common
    // singleton and image-only cases need no comparisons or allocation.
    if !(2..=16).contains(&memory.len()) {
        return;
    }
    let mut i = 0;
    while i < memory.len() {
        if (0..memory.len()).any(|j| i != j && covers(&memory[j], &memory[i])) {
            // If the witness itself goes later, its replacement covers both
            // by transitivity. Equal entries therefore always leave one.
            let _ = memory.remove(i);
        } else {
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

    fn compute() -> MemoryBarrier2<'static> {
        MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .dst_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(A::SHADER_WRITE)
            .dst_access_mask(A::SHADER_READ)
    }

    #[test]
    fn duplicates_and_strict_subsets_leave_the_widest_in_either_order() {
        let base = compute();
        let wide = base.dst_stage_mask(S::COMPUTE_SHADER | S::FRAGMENT_SHADER);
        let widest = wide.dst_access_mask(A::SHADER_READ | A::SHADER_WRITE);
        for mut batch in [
            smallvec::smallvec![base, wide, widest, widest],
            smallvec::smallvec![widest, wide, base],
        ] {
            globals(&mut batch);
            assert_eq!(batch.len(), 1);
            assert!(covers(&batch[0], &widest));
        }
    }

    #[test]
    fn each_mask_must_be_covered_by_the_same_entry() {
        let b = compute();
        let mut batch = smallvec::smallvec![
            b,
            b.src_stage_mask(S::FRAGMENT_SHADER),
            b.dst_stage_mask(S::FRAGMENT_SHADER),
            b.src_access_mask(A::SHADER_READ),
            b.dst_access_mask(A::SHADER_WRITE),
        ];
        globals(&mut batch);
        assert_eq!(batch.len(), 5);
    }

    #[test]
    fn execution_only_dependencies_still_need_both_stages() {
        let b = compute()
            .src_access_mask(A::empty())
            .dst_access_mask(A::empty());
        let mut batch = smallvec::smallvec![b, b.dst_stage_mask(S::COPY), compute()];
        globals(&mut batch);
        assert_eq!(batch.len(), 2);
        assert!(batch.iter().any(|e| e.dst_stage_mask == S::COPY));
        assert!(batch.iter().any(|e| covers(e, &compute())));
    }

    #[test]
    fn reduction_keeps_the_same_dependencies_after_spilling() {
        let b = compute();
        let copy = b.dst_stage_mask(S::COPY);
        let wide = b.dst_stage_mask(S::COMPUTE_SHADER | S::FRAGMENT_SHADER);
        let mut batch = smallvec::smallvec![b, copy, wide, b, copy, wide];
        globals(&mut batch);
        assert!(batch.spilled());
        assert_eq!(batch.len(), 2);
        assert!(batch.iter().any(|e| covers(e, &copy)));
        assert!(batch.iter().any(|e| covers(e, &wide)));
    }

    #[test]
    fn large_batches_pass_through() {
        let mut batch = smallvec::smallvec![compute(); 17];
        globals(&mut batch);
        assert_eq!(batch.len(), 17);
    }
}
