//! Blood AVX2/branchless acceleration for `victory-vulkan`'s hot per-frame
//! barrier translation, memory barrier reduction/merging, and same-layout image
//! barrier filtering loops.
//!
//! Default ON when the CPU supports AVX2 + BMI1; set
//! `VICTORY_BLOOD_BARRIER_PLAN=0|off|false` to force the pure-Rust paths.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
use smallvec::SmallVec;
use victory_blood::barrier_plan as blood;

use super::Barrier;

/// Whether the Blood `barrier_plan` kernels are enabled
/// (`VICTORY_BLOOD_BARRIER_PLAN=0|off|false` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let env_on = !std::env::var("VICTORY_BLOOD_BARRIER_PLAN")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && blood::supported();
    if on {
        let _ = blood::anchor();
    }
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[derive(Default)]
struct Scratch {
    m_ss: Vec<u64>,
    m_ds: Vec<u64>,
    m_sa: Vec<u64>,
    m_da: Vec<u64>,
    im_ss: Vec<u64>,
    im_ds: Vec<u64>,
    im_sa: Vec<u64>,
    im_da: Vec<u64>,
    im_plain: Vec<u8>,
    keep: Vec<u8>,
    reduce: blood::ReduceScratch,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Flushes batched `translate_enhanced` stats once per call (eliminating
/// per-entry atomic `lock xadd` inside the hot loop).
#[inline]
fn flush_enhanced_stats(stats: &[u64; 9], indirect_omitted: bool) {
    use crate::barrier_ask::R2rSkip;
    if stats[0] != 0 {
        for _ in 0..stats[0] {
            crate::barrier_ask::note_r2r_dropped_in_batch();
        }
    }
    if stats[1] != 0 {
        crate::barrier_census::note_r2r_dropped();
    }
    if stats[2] != 0 {
        crate::barrier_ask::note_sync_none(stats[2], stats[3] != 0);
        if super::barrier_tight_v2::enabled() {
            super::barrier_tight_v2::note_sync_none_dropped(stats[2]);
        }
    }
    if stats[4] != 0 {
        for _ in 0..stats[4] {
            crate::barrier_ask::note_r2r_skip(R2rSkip::ZeroSync);
        }
    }
    if stats[5] != 0 {
        for _ in 0..stats[5] {
            crate::barrier_ask::note_r2r_skip(R2rSkip::AllStage);
        }
    }
    if stats[6] != 0 {
        for _ in 0..stats[6] {
            crate::barrier_ask::note_r2r_skip(R2rSkip::NoAccess);
        }
    }
    if stats[7] != 0 {
        for _ in 0..stats[7] {
            crate::barrier_ask::note_r2r_skip(R2rSkip::DsRead);
        }
    }
    if stats[8] != 0 {
        for _ in 0..stats[8] {
            crate::barrier_ask::note_r2r_skip(R2rSkip::CrossStage);
        }
    }
    if indirect_omitted {
        crate::barrier_ask::note_indirect_exact_omitted();
    }
}

/// Blood fast path for `command::record::enhanced::enhanced_memory_barrier_full`.
/// Returns `None` when disabled or invalid (caller falls back to Rust).
#[inline]
pub(crate) fn translate_enhanced(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
    exact_indirect: bool,
) -> Option<(Option<Barrier>, bool)> {
    if !enabled() {
        return None;
    }
    let flags = u32::from(drop_cross_r2r)
        | (u32::from(sync_none) << 1)
        | (u32::from(exact_indirect) << 2);
    let res = blood::translate_enhanced(barriers, flags)?;
    flush_enhanced_stats(&res.stats, res.indirect_omitted);
    let barrier = match res.kind {
        0 => None,
        1 => Some(Barrier::Memory {
            src_access: A::from_raw(res.src_access),
            dst_access: A::from_raw(res.dst_access),
        }),
        _ => Some(Barrier::MemoryScoped {
            src_stage: S::from_raw(res.src_stage),
            dst_stage: S::from_raw(res.dst_stage),
            src_access: A::from_raw(res.src_access),
            dst_access: A::from_raw(res.dst_access),
        }),
    };
    Some((barrier, res.widened_without_bit))
}

/// Blood fast path for `command::record::dedup::reduce_memory_barriers_v2`.
/// Returns `true` when Blood handled `memory`, `false` to fall back to Rust
/// (e.g. disabled, `len < 2`, or any entry carries a `p_next` chain).
#[inline]
pub(crate) fn reduce_memory_barriers(
    memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>,
    tight: bool,
    tight_v2: bool,
) -> bool {
    let n = memory.len();
    if n < 2 || !enabled() || memory.iter().any(|m| !m.p_next.is_null()) {
        return false;
    }
    let flags = u32::from(tight) | (u32::from(tight_v2) << 1);
    let res = SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.m_ss.clear();
        s.m_ds.clear();
        s.m_sa.clear();
        s.m_da.clear();
        s.m_ss.reserve(n);
        s.m_ds.reserve(n);
        s.m_sa.reserve(n);
        s.m_da.reserve(n);
        for m in memory.iter() {
            s.m_ss.push(m.src_stage_mask.as_raw());
            s.m_ds.push(m.dst_stage_mask.as_raw());
            s.m_sa.push(m.src_access_mask.as_raw());
            s.m_da.push(m.dst_access_mask.as_raw());
        }
        let Scratch { m_ss, m_ds, m_sa, m_da, reduce, .. } = &mut *s;
        let out = blood::reduce_memory(m_ss, m_ds, m_sa, m_da, n, flags, reduce)?;
        let new_len = out.0;
        memory.truncate(new_len);
        for i in 0..new_len {
            memory[i] = vk::MemoryBarrier2::default()
                .src_stage_mask(S::from_raw(m_ss[i]))
                .dst_stage_mask(S::from_raw(m_ds[i]))
                .src_access_mask(A::from_raw(m_sa[i]))
                .dst_access_mask(A::from_raw(m_da[i]));
        }
        Some(out)
    });
    let Some((_, subsumed, merged)) = res else {
        return false;
    };
    if tight && subsumed > 0 {
        super::barrier_tight::note_mem_subsumed(subsumed);
    }
    if tight_v2 && subsumed > 0 {
        super::barrier_tight_v2::note_mem_subsumed(subsumed);
    }
    if merged > 0 {
        if tight_v2 {
            super::barrier_tight_v2::note_mem_merged(merged);
        } else if tight {
            super::barrier_tight::note_mem_merged(merged);
        }
    }
    true
}

/// Blood fast path for `command::reduce::same_layout_images_tight`.
/// Gates on `memory.len() >= 8 || images.len() >= 8` where AVX2 dominates.
/// Returns `Some(dropped)` when handled, `None` to fall back to Rust.
#[inline]
pub(crate) fn same_layout_images(
    memory: &[vk::MemoryBarrier2<'_>],
    images: &mut SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
    drop_r2r: bool,
    tight: bool,
) -> Option<usize> {
    let i_len = images.len();
    let m_len = memory.len();
    if i_len == 0 || (m_len < 8 && i_len < 8) || !enabled() {
        return None;
    }
    if memory.iter().any(|m| !m.p_next.is_null()) {
        return None;
    }
    let flags = u32::from(drop_r2r) | (u32::from(tight) << 1);
    let (dropped, r2r_dropped) = SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.m_ss.clear();
        s.m_ds.clear();
        s.m_sa.clear();
        s.m_da.clear();
        for m in memory {
            s.m_ss.push(m.src_stage_mask.as_raw());
            s.m_ds.push(m.dst_stage_mask.as_raw());
            s.m_sa.push(m.src_access_mask.as_raw());
            s.m_da.push(m.dst_access_mask.as_raw());
        }
        s.im_ss.clear();
        s.im_ds.clear();
        s.im_sa.clear();
        s.im_da.clear();
        s.im_plain.clear();
        for img in images.iter() {
            let plain = img.p_next.is_null()
                && img.old_layout == img.new_layout
                && img.src_queue_family_index == img.dst_queue_family_index;
            s.im_ss.push(img.src_stage_mask.as_raw());
            s.im_ds.push(img.dst_stage_mask.as_raw());
            s.im_sa.push(img.src_access_mask.as_raw());
            s.im_da.push(img.dst_access_mask.as_raw());
            s.im_plain.push(u8::from(plain));
        }
        s.keep.resize(i_len, 1);
        let Scratch { m_ss, m_ds, m_sa, m_da, im_ss, im_ds, im_sa, im_da, im_plain, keep, reduce } = &mut *s;
        let out = blood::same_layout_images(
            m_ss, m_ds, m_sa, m_da, m_len,
            im_ss, im_ds, im_sa, im_da, im_plain, i_len,
            flags, reduce, &mut keep[..i_len],
        )?;
        if out.0 != 0 {
            let mut idx = 0usize;
            images.retain(|_| {
                let k = keep[idx] != 0;
                idx += 1;
                k
            });
        }
        Some(out)
    })?;
    if tight && r2r_dropped > 0 {
        super::barrier_tight::note_r2r_img_dropped(r2r_dropped);
        if super::barrier_tight_v2::enabled() {
            super::barrier_tight_v2::note_r2r_img_dropped(r2r_dropped);
        }
    }
    Some(dropped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::record::{enhanced_memory_barrier_full_rust, reduce_memory_barriers_v2_rust};
    use crate::command::reduce::same_layout_images_tight_rust;

    #[test]
    fn blood_enhanced_reduce_and_images_match_rust_exactly() {
        if !enabled() {
            return;
        }
        // 1. Enhanced translation parity across edge cases & all flag combos.
        let batches: &[&[[u32; 4]]] = &[
            &[],
            &[[0x80, 0x80, 0x10, 0x10]],
            &[[0x80, 0x80, 0x80, 0x80]],
            &[[0x1, 0x1, 0, 0]],
            &[[0, 0, 0x8000_0000, 0x8000_0000]],
            &[[0, 0x10, 0x80, 0x80], [0x80, 0x80, 0x10, 0x10]],
            &[[0x80, 0x800, 0x10, 0x200], [0x200, 0x80, 0x400, 0x80], [0x10, 0x40, 0x40, 0x8]],
        ];
        for batch in batches {
            for flags in 0..8u32 {
                let (d, s, e) = ((flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0);
                let (bl, bw) = translate_enhanced(batch, d, s, e).unwrap();
                let (rl, rw) = enhanced_memory_barrier_full_rust(batch, d, s, e);
                assert_eq!(bw, rw, "widened mismatch batch={batch:?} flags={flags}");
                match (bl, rl) {
                    (None, None) => {}
                    (Some(Barrier::Memory { src_access: a1, dst_access: b1 }), Some(Barrier::Memory { src_access: a2, dst_access: b2 })) => {
                        assert_eq!((a1, b1), (a2, b2));
                    }
                    (
                        Some(Barrier::MemoryScoped { src_stage: s1, dst_stage: d1, src_access: a1, dst_access: b1 }),
                        Some(Barrier::MemoryScoped { src_stage: s2, dst_stage: d2, src_access: a2, dst_access: b2 }),
                    ) => {
                        assert_eq!((s1, d1, a1, b1), (s2, d2, a2, b2));
                    }
                    (x, y) => panic!("barrier kind mismatch: {x:?} vs {y:?} batch={batch:?} flags={flags}"),
                }
            }
        }

        // 2. Memory barrier reduction & v2 merge parity (including clamp.POST + enhanced CS).
        let mem = |ss, ds, sa, da| {
            vk::MemoryBarrier2::default()
                .src_stage_mask(ss)
                .dst_stage_mask(ds)
                .src_access_mask(sa)
                .dst_access_mask(da)
        };
        let r_batch: SmallVec<[vk::MemoryBarrier2<'static>; 4]> = smallvec::smallvec![
            mem(S::COMPUTE_SHADER, S::DRAW_INDIRECT, A::SHADER_STORAGE_WRITE, A::INDIRECT_COMMAND_READ),
            mem(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ | A::SHADER_WRITE),
            mem(S::NONE, S::NONE, A::NONE, A::NONE),
            mem(S::COMPUTE_SHADER, S::VERTEX_SHADER, A::SHADER_WRITE, A::SHADER_READ),
        ];
        let mut b_batch = r_batch.clone();
        assert!(reduce_memory_barriers(&mut b_batch, true, true));
        let mut expected = r_batch.clone();
        reduce_memory_barriers_v2_rust(&mut expected, true, true);
        assert_eq!(b_batch.len(), expected.len());
        for (a, b) in b_batch.iter().zip(&expected) {
            assert_eq!(
                (a.src_stage_mask, a.dst_stage_mask, a.src_access_mask, a.dst_access_mask),
                (b.src_stage_mask, b.dst_stage_mask, b.src_access_mask, b.dst_access_mask),
            );
        }

        // 3. Same-layout image filtering parity (>= 8 entries triggers Blood).
        let mems: Vec<_> = (0..8)
            .map(|_| mem(S::ALL_GRAPHICS | S::COMPUTE_SHADER, S::ALL_GRAPHICS | S::COMPUTE_SHADER, A::MEMORY_WRITE, A::MEMORY_READ | A::MEMORY_WRITE))
            .collect();
        let mut im_b: SmallVec<[vk::ImageMemoryBarrier2<'static>; 4]> = (0..8)
            .map(|k| {
                let mut img = vk::ImageMemoryBarrier2::default()
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(if k == 0 { vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL } else { vk::ImageLayout::GENERAL })
                    .src_stage_mask(S::FRAGMENT_SHADER)
                    .dst_stage_mask(S::COMPUTE_SHADER)
                    .src_access_mask(if k == 1 { A::SHADER_READ } else { A::SHADER_WRITE })
                    .dst_access_mask(A::SHADER_READ);
                if k == 2 {
                    img = img.src_access_mask(A::NONE).dst_access_mask(A::NONE);
                }
                img
            })
            .collect();
        let mut im_r = im_b.clone();
        let bd = same_layout_images(&mems, &mut im_b, true, true).unwrap();
        let rd = same_layout_images_tight_rust(&mems, &mut im_r, true, true);
        assert_eq!(bd, rd);
        assert_eq!(im_b.len(), im_r.len());
        assert_eq!(im_b.len(), 1, "only layout-transition image survives");
    }
}
