//! Blood AVX2 acceleration for `victory-vulkan`'s remaining hot recording loops:
//! - `command::reduce::globals` (literal-bit subsumption mask)
//! - `command::record::dedup::dedup_same_layout_images` (exact 256-bit key coalescing + subsumption)
//! - `barrier_ranges::{Set::intersects, Set::merge}` & `barrier_ranges::enhanced::{ranges_cover, ranges_intersect_set}`
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; `VICTORY_BLOOD_RECORD_FAST=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use ash::vk::{self, AccessFlags2 as A};
use smallvec::SmallVec;
use victory_blood::record_fast as blood;

use crate::indirect_clamp::precise::Range;

/// Whether `VICTORY_BLOOD_RECORD_FAST` is enabled (default ON when supported;
/// `0|off|false` disables).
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
    let env_on = !std::env::var("VICTORY_BLOOD_RECORD_FAST")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && blood::supported();
    if on {
        let _ = blood::anchor();
    }
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Zero-alloc Blood fast path for `command::reduce::globals` (`2..=16` entries).
/// Returns `true` if handled, `false` to fall back to Rust.
#[inline]
pub(crate) fn reduce_globals(memory: &mut SmallVec<[vk::MemoryBarrier2<'_>; 4]>) -> bool {
    let n = memory.len();
    if !(2..=16).contains(&n) || !enabled() {
        return false;
    }
    let mut ss = [0u64; 16];
    let mut ds = [0u64; 16];
    let mut sa = [0u64; 16];
    let mut da = [0u64; 16];
    let mut plain = [0u8; 16];
    for (i, m) in memory.iter().enumerate() {
        ss[i] = m.src_stage_mask.as_raw();
        ds[i] = m.dst_stage_mask.as_raw();
        sa[i] = m.src_access_mask.as_raw();
        da[i] = m.dst_access_mask.as_raw();
        plain[i] = u8::from(m.p_next.is_null());
    }
    let keep = blood::reduce_globals(&ss[..n], &ds[..n], &sa[..n], &da[..n], &plain[..n], n);
    let full = (1u64 << n) - 1;
    if keep != full {
        let mut idx = 0usize;
        memory.retain(|_| {
            let k = (keep & (1u64 << idx)) != 0;
            idx += 1;
            k
        });
    }
    true
}

/// Zero-alloc Blood fast path for `command::record::dedup::dedup_same_layout_images` (`2..=64` entries).
/// Returns `Some(dropped)` if handled, `None` to fall back to Rust.
#[inline]
pub(crate) fn dedup_same_layout_images(
    images: &mut SmallVec<[vk::ImageMemoryBarrier2<'_>; 4]>,
) -> Option<usize> {
    let n = images.len();
    if !(2..=64).contains(&n) || !enabled() {
        return None;
    }
    let mut img = [0u64; 64];
    let mut k0 = [0u64; 64];
    let mut k1 = [0u64; 64];
    let mut k2 = [0u64; 64];
    let mut ss = [0u64; 64];
    let mut ds = [0u64; 64];
    let mut sa = [0u64; 64];
    let mut da = [0u64; 64];
    let mut plain = [0u8; 64];
    // Guarantee zero-collision exact comparison for `old_layout` without extra key words.
    let first_layout = images[0].old_layout;
    for (i, b) in images.iter().enumerate() {
        if b.old_layout != first_layout {
            return None;
        }
        img[i] = vk::Handle::as_raw(b.image);
        k0[i] = u64::from(b.subresource_range.aspect_mask.as_raw())
            | (u64::from(b.subresource_range.base_mip_level) << 32);
        k1[i] = u64::from(b.subresource_range.level_count)
            | (u64::from(b.subresource_range.base_array_layer) << 32);
        k2[i] = u64::from(b.subresource_range.layer_count)
            | (u64::from(b.src_queue_family_index) << 32);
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
    let keep = blood::dedup_images(
        &img[..n],
        &k0[..n],
        &k1[..n],
        &k2[..n],
        &ss[..n],
        &ds[..n],
        &mut sa[..n],
        &mut da[..n],
        &plain[..n],
        n,
    )?;
    for (i, b) in images.iter_mut().enumerate() {
        if (keep & (1u64 << i)) != 0 && plain[i] != 0 {
            b.src_access_mask = A::from_raw(sa[i]);
            b.dst_access_mask = A::from_raw(da[i]);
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

/// Checks whether two sorted disjoint `Range` slices overlap using Blood AVX2.
/// Returns `Some(overlaps)` when handled, `None` when disabled or too small/large.
#[inline]
pub(crate) fn ranges_intersect(a: &[Range], b: &[Range]) -> Option<bool> {
    let (na, nb) = (a.len(), b.len());
    if na == 0 || nb == 0 || na > 256 || nb > 256 || (na + nb) < 6 || !enabled() {
        return None;
    }
    if na <= 32 && nb <= 32 {
        let (mut a_s, mut a_e, mut b_s, mut b_e) = ([0u64; 32], [0u64; 32], [0u64; 32], [0u64; 32]);
        for (i, &(s, l)) in a.iter().enumerate() { a_s[i] = s; a_e[i] = s.saturating_add(l); }
        for (i, &(s, l)) in b.iter().enumerate() { b_s[i] = s; b_e[i] = s.saturating_add(l); }
        return Some(blood::ranges_intersect(&a_s[..na], &a_e[..na], &b_s[..nb], &b_e[..nb]));
    }
    let (mut a_s, mut a_e, mut b_s, mut b_e) = ([0u64; 256], [0u64; 256], [0u64; 256], [0u64; 256]);
    for (i, &(s, l)) in a.iter().enumerate() { a_s[i] = s; a_e[i] = s.saturating_add(l); }
    for (i, &(s, l)) in b.iter().enumerate() { b_s[i] = s; b_e[i] = s.saturating_add(l); }
    Some(blood::ranges_intersect(&a_s[..na], &a_e[..na], &b_s[..nb], &b_e[..nb]))
}

/// Checks whether sorted disjoint `sup` covers every byte in `sub` using Blood.
#[inline]
pub(crate) fn ranges_cover(sup: &[Range], sub: &[Range]) -> Option<bool> {
    let (ns, nb) = (sup.len(), sub.len());
    if ns > 256 || nb > 256 || (ns < 4 && nb < 4) || !enabled() {
        return None;
    }
    if ns <= 32 && nb <= 32 {
        let (mut sup_s, mut sup_e, mut sub_s, mut sub_e) = ([0u64; 32], [0u64; 32], [0u64; 32], [0u64; 32]);
        for (i, &(s, l)) in sup.iter().enumerate() { sup_s[i] = s; sup_e[i] = s.saturating_add(l); }
        for (i, &(s, l)) in sub.iter().enumerate() { sub_s[i] = s; sub_e[i] = s.saturating_add(l); }
        return Some(blood::ranges_cover(&sup_s[..ns], &sup_e[..ns], &sub_s[..nb], &sub_e[..nb]));
    }
    let (mut sup_s, mut sup_e, mut sub_s, mut sub_e) = ([0u64; 256], [0u64; 256], [0u64; 256], [0u64; 256]);
    for (i, &(s, l)) in sup.iter().enumerate() { sup_s[i] = s; sup_e[i] = s.saturating_add(l); }
    for (i, &(s, l)) in sub.iter().enumerate() { sub_s[i] = s; sub_e[i] = s.saturating_add(l); }
    Some(blood::ranges_cover(&sup_s[..ns], &sup_e[..ns], &sub_s[..nb], &sub_e[..nb]))
}

/// Linear O(n+m) sorted disjoint interval merge using Blood.
/// Returns `Some(true)` if merged into `dst`, `Some(false)` if merged result exceeds `max_intervals`,
/// or `None` when disabled / small.
#[inline]
pub(crate) fn ranges_merge_into(dst: &mut Vec<Range>, other: &[Range], max_intervals: usize) -> Option<bool> {
    let (na, nb) = (dst.len(), other.len());
    if nb == 0 || na > 256 || nb > 256 || max_intervals > 256 || (na + nb) < 4 || !enabled() {
        return None;
    }
    let (mut a_s, mut a_e, mut b_s, mut b_e) = ([0u64; 256], [0u64; 256], [0u64; 256], [0u64; 256]);
    let (mut out_s, mut out_e) = ([0u64; 256], [0u64; 256]);
    for (i, &(s, l)) in dst.iter().enumerate() { a_s[i] = s; a_e[i] = s.saturating_add(l); }
    for (i, &(s, l)) in other.iter().enumerate() { b_s[i] = s; b_e[i] = s.saturating_add(l); }
    let Some(n) = blood::ranges_merge(
        &a_s[..na], &a_e[..na], &b_s[..nb], &b_e[..nb], &mut out_s[..max_intervals], &mut out_e[..max_intervals],
    ) else {
        dst.clear();
        return Some(false);
    };
    dst.clear();
    dst.reserve(n);
    for i in 0..n { dst.push((out_s[i], out_e[i] - out_s[i])); }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::PipelineStageFlags2 as S;

    #[test]
    fn reduce_globals_matches_reference_order() {
        if !enabled() {
            return;
        }
        let m = |ss, ds, sa, da| {
            vk::MemoryBarrier2::default()
                .src_stage_mask(ss)
                .dst_stage_mask(ds)
                .src_access_mask(sa)
                .dst_access_mask(da)
        };
        let mut batch: SmallVec<[vk::MemoryBarrier2<'static>; 4]> = smallvec::smallvec![
            m(S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_WRITE, A::SHADER_READ),
            m(S::COMPUTE_SHADER, S::COMPUTE_SHADER | S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ | A::SHADER_WRITE),
            m(S::COMPUTE_SHADER, S::COMPUTE_SHADER | S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ | A::SHADER_WRITE),
            m(S::ALL_TRANSFER, S::COMPUTE_SHADER, A::TRANSFER_WRITE, A::SHADER_READ),
        ];
        assert!(reduce_globals(&mut batch));
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].dst_stage_mask, S::COMPUTE_SHADER | S::FRAGMENT_SHADER);
        assert_eq!(batch[1].src_stage_mask, S::ALL_TRANSFER);
    }

    #[test]
    fn ranges_merge_and_intersect_parity() {
        if !enabled() {
            return;
        }
        let mut a = vec![(100, 50), (300, 50), (500, 50)];
        let b = vec![(120, 100), (600, 20), (700, 10)];
        assert_eq!(ranges_intersect(&a, &b), Some(true));
        assert_eq!(ranges_cover(&a, &[(100, 40), (310, 20), (500, 50), (510, 10)]), Some(true));
        assert_eq!(ranges_merge_into(&mut a, &b, 256), Some(true));
        assert_eq!(a, vec![(100, 120), (300, 50), (500, 50), (600, 20), (700, 10)]);
    }
}
