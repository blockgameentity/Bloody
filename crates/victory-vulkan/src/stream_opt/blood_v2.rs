//! Bridge helpers connecting `stream_opt` to `victory_blood::stream_opt_v2`
//! (W10-04: Patch #13 `u8x32.movemask`, `u64x4`, and branchless GPR bitmasks).

use ash::vk;

use crate::command::Barrier;
use crate::stream::Command;

/// Fast path for [`super::last_conditional_index`] using compact 1-byte command
/// tags and Blood Patch #13 `u8x32.movemask` (O(1) when `!has_cond`, 40.58x when set).
#[inline]
pub(crate) fn last_conditional_index_with_tags(
    commands: &[Command],
    tags: Option<&[u8]>,
    has_cond: bool,
) -> Option<usize> {
    if let Some(t) = tags
        && t.len() == commands.len()
    {
        if !has_cond {
            return None;
        }
        if victory_blood::stream_opt_v2::enabled() {
            return victory_blood::stream_opt_v2::last_cond(t);
        }
        return t.iter().rposition(|&b| (b & 0x80) != 0);
    }
    super::last_conditional_index(commands)
}

/// Attempts batch AVX2 `u64x4` coalescing + subsumption for all-memory barrier
/// batches (`prev.len() + next.len() >= 8`, non-v3 mode; 3.27x faster on pinned core 0).
/// Returns `true` when handled in place.
pub(crate) fn try_coalesce_mem_batch(prev: &mut Vec<Barrier>, next: &[Barrier]) -> bool {
    let total = prev.len() + next.len();
    if total < 8
        || crate::command::barrier_narrow_v3::enabled()
        || !victory_blood::stream_opt_v2::enabled()
        || !prev.iter().chain(next).all(|b| !matches!(b, Barrier::Image { .. }))
    {
        return false;
    }
    use victory_blood::stream_opt_v2 as sov2;
    let mut kind = smallvec::SmallVec::<[u8; 32]>::with_capacity(total);
    let mut ss = smallvec::SmallVec::<[u64; 32]>::with_capacity(total);
    let mut ds = smallvec::SmallVec::<[u64; 32]>::with_capacity(total);
    let mut sa = smallvec::SmallVec::<[u64; 32]>::with_capacity(total);
    let mut da = smallvec::SmallVec::<[u64; 32]>::with_capacity(total);
    for &b in prev.iter().chain(next) {
        match b {
            Barrier::Memory { src_access, dst_access } => {
                kind.push(sov2::MEM_KIND_FULL);
                ss.push(vk::PipelineStageFlags2::ALL_COMMANDS.as_raw());
                ds.push(vk::PipelineStageFlags2::ALL_COMMANDS.as_raw());
                sa.push(src_access.as_raw());
                da.push(dst_access.as_raw());
            }
            Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                kind.push(sov2::MEM_KIND_SCOPED);
                ss.push(src_stage.as_raw());
                ds.push(dst_stage.as_raw());
                sa.push(src_access.as_raw());
                da.push(dst_access.as_raw());
            }
            Barrier::Image { .. } => unreachable!(),
        }
    }
    let mut scratch = smallvec::SmallVec::<[u64; 128]>::new();
    scratch.resize(total * 5, 0);
    let Some(n) = sov2::coalesce_mem_batch(
        &mut kind, &mut ss, &mut ds, &mut sa, &mut da, total, false, &mut scratch,
    ) else {
        return false;
    };
    prev.clear();
    for i in 0..n {
        prev.push(if kind[i] == sov2::MEM_KIND_FULL {
            Barrier::Memory {
                src_access: vk::AccessFlags2::from_raw(sa[i]),
                dst_access: vk::AccessFlags2::from_raw(da[i]),
            }
        } else {
            Barrier::MemoryScoped {
                src_stage: vk::PipelineStageFlags2::from_raw(ss[i]),
                dst_stage: vk::PipelineStageFlags2::from_raw(ds[i]),
                src_access: vk::AccessFlags2::from_raw(sa[i]),
                dst_access: vk::AccessFlags2::from_raw(da[i]),
            }
        });
    }
    true
}
