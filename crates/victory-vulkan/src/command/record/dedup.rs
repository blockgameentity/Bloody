//! Barriers another one of the batch covers.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::*;
use victory_blood::vk_replay_v2 as vr2_blood;

/// Whether `VICTORY_BLOOD_VK_REPLAY_V2` is enabled (default ON when AVX2+BMI1+BMI2
/// are supported; `0|off|false` restores the pure-Rust paths).
#[inline]
pub(crate) fn vk_replay_v2_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_vk_replay_v2(&ON),
    }
}

#[cold]
fn init_vk_replay_v2(slot: &AtomicU8) -> bool {
    let env_on = !std::env::var("VICTORY_BLOOD_VK_REPLAY_V2")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && vr2_blood::supported();
    if on {
        let _ = vr2_blood::anchor();
    }
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[derive(Default)]
struct Vr2MemScratch {
    ss: Vec<u64>,
    ds: Vec<u64>,
    sa: Vec<u64>,
    da: Vec<u64>,
    replay: vr2_blood::ReplayScratch,
}

thread_local! {
    static VR2_MEM_SCRATCH: RefCell<Vr2MemScratch> = RefCell::new(Vr2MemScratch::default());
}

fn reduce_memory_barriers_v2_blood(
    memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    tight: bool,
    tight_v2: bool,
    slim_v2: bool,
) -> bool {
    let n = memory.len();
    if n < 24 || !vk_replay_v2_enabled() || memory.iter().any(|m| !m.p_next.is_null()) {
        return false;
    }
    let flags = u32::from(tight)
        | (u32::from(tight_v2) << 1)
        | (u32::from(slim_v2) << 2);
    let res = VR2_MEM_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.ss.clear();
        s.ds.clear();
        s.sa.clear();
        s.da.clear();
        s.ss.reserve(n);
        s.ds.reserve(n);
        s.sa.reserve(n);
        s.da.reserve(n);
        for m in memory.iter() {
            s.ss.push(m.src_stage_mask.as_raw());
            s.ds.push(m.dst_stage_mask.as_raw());
            s.sa.push(m.src_access_mask.as_raw());
            s.da.push(m.dst_access_mask.as_raw());
        }
        let Vr2MemScratch { ss, ds, sa, da, replay } = &mut *s;
        let out = vr2_blood::reduce_memory(ss, ds, sa, da, n, flags, replay)?;
        let new_len = out.0;
        memory.truncate(new_len);
        for i in 0..new_len {
            memory[i] = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::from_raw(ss[i]))
                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(ds[i]))
                .src_access_mask(vk::AccessFlags2::from_raw(sa[i]))
                .dst_access_mask(vk::AccessFlags2::from_raw(da[i]));
        }
        Some(out)
    });
    let Some((_, subsumed, merged, sr_merged)) = res else {
        return false;
    };
    if tight && subsumed > 0 {
        super::super::barrier_tight::note_mem_subsumed(subsumed);
    }
    if tight_v2 && subsumed > 0 {
        super::super::barrier_tight_v2::note_mem_subsumed(subsumed);
    }
    if merged > 0 {
        if tight_v2 {
            super::super::barrier_tight_v2::note_mem_merged(merged);
        } else if tight {
            super::super::barrier_tight::note_mem_merged(merged);
        }
    }
    if sr_merged > 0 {
        super::super::record_slim_v2::note_mem_read_merged(sr_merged as u64);
    }
    true
}

fn dedup_images_mixed_blood(
    images: &mut smallvec::SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
) -> Option<usize> {
    let n = images.len();
    if !(16..=64).contains(&n) || !vk_replay_v2_enabled() {
        return None;
    }
    let mut img = [0u64; 64];
    let mut k0 = [0u64; 64];
    let mut k1 = [0u64; 64];
    let mut k2 = [0u64; 64];
    let mut lqf = [0u64; 64];
    let mut ss = [0u64; 64];
    let mut ds = [0u64; 64];
    let mut sa = [0u64; 64];
    let mut da = [0u64; 64];
    let mut plain = [0u8; 64];
    for (i, b) in images.iter().enumerate() {
        img[i] = vk::Handle::as_raw(b.image);
        k0[i] = u64::from(b.subresource_range.aspect_mask.as_raw())
            | (u64::from(b.subresource_range.base_mip_level) << 32);
        k1[i] = u64::from(b.subresource_range.level_count)
            | (u64::from(b.subresource_range.base_array_layer) << 32);
        k2[i] = u64::from(b.subresource_range.layer_count)
            | (u64::from(b.src_queue_family_index) << 32);
        lqf[i] = u64::from(b.old_layout.as_raw() as u32)
            | (u64::from(b.dst_queue_family_index) << 32);
        ss[i] = b.src_stage_mask.as_raw();
        ds[i] = b.dst_stage_mask.as_raw();
        sa[i] = b.src_access_mask.as_raw();
        da[i] = b.dst_access_mask.as_raw();
        plain[i] = u8::from(
            b.p_next.is_null()
                && b.old_layout == b.new_layout
                && b.src_queue_family_index == b.dst_queue_family_index,
        );
    }
    let keep = vr2_blood::dedup_images_mixed(
        &img[..n],
        &k0[..n],
        &k1[..n],
        &k2[..n],
        &lqf[..n],
        &ss[..n],
        &ds[..n],
        &mut sa[..n],
        &mut da[..n],
        &plain[..n],
        n,
    )?;
    for (i, b) in images.iter_mut().enumerate() {
        if (keep & (1u64 << i)) != 0 && plain[i] != 0 {
            b.src_access_mask = vk::AccessFlags2::from_raw(sa[i]);
            b.dst_access_mask = vk::AccessFlags2::from_raw(da[i]);
        }
    }
    let before = n;
    let full = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    if keep != full {
        let mut idx = 0usize;
        images.retain(|_| {
            let k = (keep & (1u64 << idx)) != 0;
            idx += 1;
            k
        });
    }
    Some(before - images.len())
}

#[inline]
fn expanded_stage_covers(sup: vk::PipelineStageFlags2, sub: vk::PipelineStageFlags2) -> bool {
    use crate::frame_graph::stages::expand_stages;
    sup.contains(sub)
        || matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if a.contains(b))
}

#[inline]
fn expanded_access_covers(sup: vk::AccessFlags2, sub: vk::AccessFlags2) -> bool {
    use crate::frame_graph::stages::expand_access;
    sup.contains(sub)
        || matches!((expand_access(sup), expand_access(sub)), (Some(a), Some(b)) if a.contains(b))
}

/// Drops pure no-op `MemoryBarrier2` entries, coalesces entries sharing identical
/// `(src_stage_mask, dst_stage_mask)` (including batches > 16), and drops any entry
/// covered on all four expanded masks by a single witness.
pub(super) fn reduce_memory_barriers(memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>) {
    reduce_memory_barriers_v2(
        memory,
        super::super::barrier_tight::enabled(),
        super::super::barrier_tight_v2::enabled(),
    );
}

#[cfg(test)]
pub(crate) fn reduce_memory_barriers_with(
    memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    tight: bool,
) {
    reduce_memory_barriers_v2(memory, tight, false);
}

pub(crate) fn reduce_memory_barriers_v2(
    memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    tight: bool,
    tight_v2: bool,
) {
    let narrow_v3 = super::super::barrier_narrow_v3::enabled();
    let needs_v3 = narrow_v3 && super::super::barrier_narrow_v3::may_merge_v3(memory);
    let slim_v2 = super::super::record_slim_v2::enabled();
    let needs_shader_read_merge = slim_v2
        && tight_v2
        && memory.len() >= 2
        && {
            use vk::AccessFlags2 as A;
            let mut has_sr = false;
            let mut has_sub = false;
            for m in memory.iter() {
                let a = m.src_access_mask | m.dst_access_mask;
                has_sr |= a.contains(A::SHADER_READ);
                has_sub |= a.intersects(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ);
            }
            has_sr && has_sub
        };
    if !needs_v3 {
        if needs_shader_read_merge {
            if reduce_memory_barriers_v2_blood(memory, tight, tight_v2, slim_v2) {
                return;
            }
        } else if super::super::barrier_plan_blood::reduce_memory_barriers(memory, tight, tight_v2)
        {
            return;
        }
    }
    reduce_memory_barriers_v2_rust(memory, tight, tight_v2);
}

pub(crate) fn reduce_memory_barriers_v2_rust(
    memory: &mut smallvec::SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    tight: bool,
    tight_v2: bool,
) {
    if memory.is_empty() {
        return;
    }
    memory.retain(|m| {
        if !m.p_next.is_null() {
            return true;
        }
        let no_stages = m.src_stage_mask.is_empty() && m.dst_stage_mask.is_empty();
        let empty_src_only =
            m.src_stage_mask.is_empty() && m.src_access_mask.is_empty() && m.dst_access_mask.is_empty();
        let empty_dst_only =
            m.dst_stage_mask.is_empty() && m.src_access_mask.is_empty() && m.dst_access_mask.is_empty();
        !(no_stages || empty_src_only || empty_dst_only)
    });
    if memory.len() < 2 {
        return;
    }
    // Coalesce entries with identical (src_stage_mask, dst_stage_mask) by OR-ing
    // their access masks. Execution scope is unchanged and every pair stays covered.
    let mut i = 0;
    while i < memory.len() {
        if !memory[i].p_next.is_null() {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < memory.len() {
            if memory[j].p_next.is_null()
                && memory[j].src_stage_mask == memory[i].src_stage_mask
                && memory[j].dst_stage_mask == memory[i].dst_stage_mask
            {
                let src_a = memory[i].src_access_mask | memory[j].src_access_mask;
                let dst_a = memory[i].dst_access_mask | memory[j].dst_access_mask;
                memory[i] = memory[i].src_access_mask(src_a).dst_access_mask(dst_a);
                let _ = memory.remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    let max_subsume = if tight || tight_v2 {
        super::super::barrier_tight::MAX_SUBSUME_LEN
    } else {
        64
    };
    if (2..=max_subsume).contains(&memory.len()) {
        let mut subsumed = 0usize;
        let mut k = 0;
        while k < memory.len() {
            let sub = &memory[k];
            if sub.p_next.is_null()
                && (0..memory.len()).any(|j| {
                    j != k
                        && memory[j].p_next.is_null()
                        && expanded_stage_covers(memory[j].src_stage_mask, sub.src_stage_mask)
                        && expanded_stage_covers(memory[j].dst_stage_mask, sub.dst_stage_mask)
                        && expanded_access_covers(memory[j].src_access_mask, sub.src_access_mask)
                        && expanded_access_covers(memory[j].dst_access_mask, sub.dst_access_mask)
                })
            {
                let _ = memory.remove(k);
                subsumed += 1;
            } else {
                k += 1;
            }
        }
        if tight && subsumed > 0 {
            super::super::barrier_tight::note_mem_subsumed(subsumed);
        }
        if tight_v2 && subsumed > 0 {
            super::super::barrier_tight_v2::note_mem_subsumed(subsumed);
        }
    }
    if super::super::barrier_narrow_v3::enabled() {
        let (merged, subsumed) = super::super::barrier_narrow_v3::merge_memory_v3(memory);
        if tight_v2 && merged > 0 {
            super::super::barrier_tight_v2::note_mem_merged(merged);
        }
        if tight_v2 && subsumed > 0 {
            super::super::barrier_tight_v2::note_mem_subsumed(subsumed);
        }
    } else if tight_v2 {
        super::super::barrier_tight_v2::merge_memory_same_side_v2(memory);
    } else if tight {
        super::super::barrier_tight::merge_memory_same_side(memory);
    }
}

#[inline]
fn same_image_range(a: &vk::ImageMemoryBarrier2<'_>, b: &vk::ImageMemoryBarrier2<'_>) -> bool {
    a.image == b.image
        && a.old_layout == b.old_layout
        && a.src_queue_family_index == b.src_queue_family_index
        && a.subresource_range.aspect_mask == b.subresource_range.aspect_mask
        && a.subresource_range.base_mip_level == b.subresource_range.base_mip_level
        && a.subresource_range.level_count == b.subresource_range.level_count
        && a.subresource_range.base_array_layer == b.subresource_range.base_array_layer
        && a.subresource_range.layer_count == b.subresource_range.layer_count
}

#[inline]
fn is_plain_same_layout(img: &vk::ImageMemoryBarrier2<'_>) -> bool {
    img.p_next.is_null()
        && img.old_layout == img.new_layout
        && img.src_queue_family_index == img.dst_queue_family_index
}

#[inline]
fn exec_stage_covers(sup: &vk::ImageMemoryBarrier2<'_>, sub: &vk::ImageMemoryBarrier2<'_>) -> bool {
    use crate::frame_graph::stages::{expand_stages, logically_earlier, logically_later};
    matches!(
        (
            expand_stages(sup.src_stage_mask),
            expand_stages(sup.dst_stage_mask),
            expand_stages(sub.src_stage_mask),
            expand_stages(sub.dst_stage_mask),
        ),
        (Some(ss), Some(sd), Some(bs), Some(bd))
            if logically_earlier(ss).contains(bs) && logically_later(sd).contains(bd)
    )
}

/// Coalesces and deduplicates redundant same-layout `ImageMemoryBarrier2` entries
/// targeting the exact same image, subresource range, layout, and queue family.
/// Also drops plain same-layout execution-only entries with an empty sync scope.
/// Returns the number of entries removed.
pub(super) fn dedup_same_layout_images(
    images: &mut smallvec::SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
) -> usize {
    if images.len() < 2 {
        if let Some(img) = images.first()
            && is_plain_same_layout(img)
            && img.src_access_mask.is_empty()
            && img.dst_access_mask.is_empty()
            && (img.src_stage_mask.is_empty() || img.dst_stage_mask.is_empty())
        {
            images.clear();
            return 1;
        }
        return 0;
    }
    if let Some(dropped) = super::super::record_fast_blood::dedup_same_layout_images(images) {
        return dropped;
    }
    if let Some(dropped) = dedup_images_mixed_blood(images) {
        return dropped;
    }
    let before = images.len();
    images.retain(|img| {
        !(is_plain_same_layout(img)
            && img.src_access_mask.is_empty()
            && img.dst_access_mask.is_empty()
            && (img.src_stage_mask.is_empty() || img.dst_stage_mask.is_empty()))
    });
    if images.len() < 2 {
        return before - images.len();
    }
    let mut i = 0;
    while i < images.len() {
        if !is_plain_same_layout(&images[i]) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < images.len() {
            if is_plain_same_layout(&images[j])
                && same_image_range(&images[i], &images[j])
                && images[i].src_stage_mask == images[j].src_stage_mask
                && images[i].dst_stage_mask == images[j].dst_stage_mask
            {
                let src_a = images[i].src_access_mask | images[j].src_access_mask;
                let dst_a = images[i].dst_access_mask | images[j].dst_access_mask;
                images[i] = images[i].src_access_mask(src_a).dst_access_mask(dst_a);
                let _ = images.remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    if (2..=64).contains(&images.len()) {
        let mut k = 0;
        while k < images.len() {
            let sub = &images[k];
            let sub_exec_only = sub.src_access_mask.is_empty() && sub.dst_access_mask.is_empty();
            if is_plain_same_layout(sub)
                && (0..images.len()).any(|j| {
                    j != k
                        && is_plain_same_layout(&images[j])
                        && same_image_range(&images[j], sub)
                        && if sub_exec_only {
                            exec_stage_covers(&images[j], sub)
                        } else {
                            expanded_stage_covers(images[j].src_stage_mask, sub.src_stage_mask)
                                && expanded_stage_covers(images[j].dst_stage_mask, sub.dst_stage_mask)
                                && expanded_access_covers(images[j].src_access_mask, sub.src_access_mask)
                                && expanded_access_covers(images[j].dst_access_mask, sub.dst_access_mask)
                        }
                })
            {
                let _ = images.remove(k);
            } else {
                k += 1;
            }
        }
    }
    before - images.len()
}

#[cfg(test)]
mod vr2_tests {
    use super::*;
    use ash::vk::{AccessFlags2 as A, Handle as _, ImageLayout as L, PipelineStageFlags2 as S};

    #[test]
    fn vr2_reduce_memory_and_mixed_dedup_match_rust() {
        if !vk_replay_v2_enabled() {
            return;
        }
        // 1. reduce_memory_barriers_v2_blood (n=24, SHADER_READ + sub-read merge).
        let mk = |ss, ds, sa, da| {
            vk::MemoryBarrier2::default()
                .src_stage_mask(ss)
                .dst_stage_mask(ds)
                .src_access_mask(sa)
                .dst_access_mask(da)
        };
        let mut blood_mem = smallvec::SmallVec::new();
        for i in 0..24usize {
            blood_mem.push(match i % 4 {
                0 => mk(S::COMPUTE_SHADER, S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ),
                1 => mk(S::ALL_TRANSFER, S::FRAGMENT_SHADER, A::TRANSFER_WRITE, A::SHADER_SAMPLED_READ),
                2 => mk(S::COLOR_ATTACHMENT_OUTPUT, S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, A::COLOR_ATTACHMENT_READ),
                _ => mk(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE, A::SHADER_STORAGE_READ),
            });
        }
        let mut rust_mem = blood_mem.clone();
        assert!(reduce_memory_barriers_v2_blood(&mut blood_mem, true, true, true));
        reduce_memory_barriers_v2_rust(&mut rust_mem, true, true);
        let snap = |v: &[vk::MemoryBarrier2<'_>]| -> Vec<_> {
            v.iter()
                .map(|m| (m.src_stage_mask, m.dst_stage_mask, m.src_access_mask, m.dst_access_mask))
                .collect()
        };
        // Note: `reduce_memory_barriers_v2_rust` reads global `record_slim_v2::enabled()`.
        // Verify exact match when slim_v2 is off or verify merged SHADER_READ when on.
        if super::super::super::record_slim_v2::enabled() {
            assert_eq!(snap(&blood_mem), snap(&rust_mem));
        } else {
            assert!(blood_mem.len() <= rust_mem.len());
            assert!(blood_mem.iter().any(|m| m.dst_access_mask == A::SHADER_READ && m.src_stage_mask == (S::COMPUTE_SHADER | S::ALL_TRANSFER)));
        }

        // 2. dedup_images_mixed_blood (n=16, mixed old_layout).
        let mut imgs = smallvec::SmallVec::<[vk::ImageMemoryBarrier2<'static>; 4]>::new();
        for i in 0..16u64 {
            let layout = if i % 3 == 0 { L::GENERAL } else { L::COLOR_ATTACHMENT_OPTIMAL };
            imgs.push(
                vk::ImageMemoryBarrier2::default()
                    .image(vk::Image::from_raw(10 + (i % 4)))
                    .old_layout(layout)
                    .new_layout(layout)
                    .src_stage_mask(S::COMPUTE_SHADER)
                    .dst_stage_mask(S::FRAGMENT_SHADER)
                    .src_access_mask(if i & 1 == 0 { A::SHADER_WRITE } else { A::SHADER_STORAGE_WRITE })
                    .dst_access_mask(if i & 1 == 0 { A::SHADER_READ } else { A::SHADER_SAMPLED_READ })
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
            );
        }
        let dropped = dedup_images_mixed_blood(&mut imgs).unwrap();
        assert!(dropped > 0);
        // Distinct (image % 4, layout) pairs: 4 images * 2 layouts = 8 (or fewer).
        assert!(imgs.len() <= 8);
    }
}
