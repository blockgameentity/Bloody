//! Unit tests for `VICTORY_BARRIER_KEEP_STATE`, raw compute invalidation,
//! and `VICTORY_FOLD_LAZY_BIND` deduplication.

use ash::vk::{self, Handle as _};

use super::super::state_cache::{StateCache, barrier_keep_state_with};
use super::super::transfer::select_fold_bind;
use super::{invalidate_compute_raw_state, should_defer_fold_bind};
use crate::wg_fold::{Binding, Bound};

const BASE: u64 = 0x10;
const FOLDED: u64 = 0x20;
const OTHER: u64 = 0x30;

#[test]
fn descriptor_buffer_displaces_conventional_set_only_at_its_bind_point() {
    let mut cache = StateCache::new();
    let layout = vk::PipelineLayout::from_raw(1);
    let sets = [vk::DescriptorSet::from_raw(2)];
    let gfx = vk::PipelineBindPoint::GRAPHICS;
    let cs = vk::PipelineBindPoint::COMPUTE;
    assert!(!cache.same_or_set_desc_sets(gfx, layout, 0, &sets, &[]));
    assert!(!cache.same_or_set_desc_sets(cs, layout, 0, &sets, &[]));
    cache.invalidate_desc_sets(cs);
    cache.maybe_invalidate_after_barrier(true);
    assert!(cache.same_or_set_desc_sets(gfx, layout, 0, &sets, &[]));
    assert!(!cache.same_or_set_desc_sets(cs, layout, 0, &sets, &[]));
    assert!(cache.same_or_set_desc_sets(cs, layout, 0, &sets, &[]));
}

fn fold_bound(lazy: bool) -> Bound {
    let binding = Binding {
        indirect: false,
        k: 2,
        folded: vk::Pipeline::from_raw(FOLDED),
    };
    Bound::at_bind(
        binding,
        vk::Pipeline::from_raw(BASE),
        vk::PipelineLayout::from_raw(1),
        lazy,
    )
}

#[test]
fn barrier_keep_state_defaults_off_and_opts_in_explicitly() {
    assert!(!barrier_keep_state_with(None));
    assert!(!barrier_keep_state_with(Some("")));
    assert!(!barrier_keep_state_with(Some("0")));
    assert!(!barrier_keep_state_with(Some("off")));
    assert!(!barrier_keep_state_with(Some("false")));
    assert!(!barrier_keep_state_with(Some("2")));
    assert!(barrier_keep_state_with(Some("1")));
    assert!(barrier_keep_state_with(Some(" 1 ")));
    assert!(barrier_keep_state_with(Some("on")));
    assert!(barrier_keep_state_with(Some("true")));
}

#[test]
fn barrier_preserves_state_only_when_opted_in() {
    let layout = vk::PipelineLayout::from_raw(10);
    let gfx = vk::Pipeline::from_raw(1);
    let comp = vk::Pipeline::from_raw(2);
    let s0 = vk::DescriptorSet::from_raw(100);
    let s1 = vk::DescriptorSet::from_raw(101);
    let vp = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: 1280.0,
        height: 720.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };

    let seed = |c: &mut StateCache| {
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx));
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, comp));
        assert!(!c.same_or_set_push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &[1, 2, 3, 4]));
        assert!(!c.same_or_set_desc_sets(vk::PipelineBindPoint::GRAPHICS, layout, 0, &[s0], &[]));
        assert!(!c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, layout, 0, &[s1], &[64]));
        assert!(!c.same_or_set_viewport(&[vp]));
    };

    let mut legacy = StateCache::new();
    seed(&mut legacy);
    legacy.maybe_invalidate_after_barrier(false);
    assert!(!legacy.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx));
    assert!(!legacy.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, comp));
    assert!(!legacy.same_or_set_push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &[1, 2, 3, 4]));
    assert!(!legacy.same_or_set_desc_sets(vk::PipelineBindPoint::GRAPHICS, layout, 0, &[s0], &[]));
    assert!(!legacy.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, layout, 0, &[s1], &[64]));
    assert!(legacy.same_or_set_viewport(&[vp]));

    let mut kept = StateCache::new();
    seed(&mut kept);
    kept.maybe_invalidate_after_barrier(true);
    assert!(kept.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx));
    assert!(kept.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, comp));
    assert!(kept.same_or_set_push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &[1, 2, 3, 4]));
    assert!(kept.same_or_set_desc_sets(vk::PipelineBindPoint::GRAPHICS, layout, 0, &[s0], &[]));
    assert!(kept.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, layout, 0, &[s1], &[64]));
    assert!(kept.same_or_set_viewport(&[vp]));
}

#[test]
fn compute_raw_invalidation_clears_compute_all_push_and_defers_fold() {
    let layout = vk::PipelineLayout::from_raw(10);
    let gfx = vk::Pipeline::from_raw(1);
    let comp = vk::Pipeline::from_raw(FOLDED);
    let s0 = vk::DescriptorSet::from_raw(100);
    let s1 = vk::DescriptorSet::from_raw(101);
    let mut cache = StateCache::new();
    assert!(!cache.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx));
    assert!(!cache.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, comp));
    assert!(!cache.same_or_set_push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &[1, 2, 3, 4]));
    assert!(!cache.same_or_set_push_constants(layout, vk::ShaderStageFlags::COMPUTE, 128, &[5, 6, 7, 8]));
    assert!(!cache.same_or_set_desc_sets(vk::PipelineBindPoint::GRAPHICS, layout, 0, &[s0], &[]));
    assert!(!cache.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, layout, 0, &[s1], &[64]));

    let mut fold = Some(fold_bound(false));
    assert_eq!(fold.as_mut().unwrap().want(true), Some(vk::Pipeline::from_raw(FOLDED)));
    assert_eq!(fold.as_mut().unwrap().want(true), None);

    invalidate_compute_raw_state(&mut cache, &mut fold);

    assert!(!cache.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, comp));
    assert!(!cache.same_or_set_push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &[1, 2, 3, 4]));
    assert!(!cache.same_or_set_push_constants(layout, vk::ShaderStageFlags::COMPUTE, 128, &[5, 6, 7, 8]));
    assert!(cache.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, gfx));
    assert!(cache.same_or_set_desc_sets(vk::PipelineBindPoint::GRAPHICS, layout, 0, &[s0], &[]));
    assert!(cache.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, layout, 0, &[s1], &[64]));
    assert!(fold.expect("fold entry retained for rebind").deferred);

    let mut no_fold = None;
    invalidate_compute_raw_state(&mut cache, &mut no_fold);
    assert!(no_fold.is_none());
}

#[test]
fn select_fold_bind_dedupes_lazy_binds_and_rebinds_after_raw_clamp() {
    let mut cache = StateCache::new();

    // First lazy bind + folded dispatch emits once.
    let mut fold = Some(fold_bound(true));
    assert_eq!(
        select_fold_bind(&mut cache, true, fold.as_mut().unwrap(), true),
        Some(vk::Pipeline::from_raw(FOLDED))
    );

    // Consecutive lazy bind of the same base + folded dispatch skips via StateCache.
    fold = Some(fold_bound(true));
    assert_eq!(select_fold_bind(&mut cache, true, fold.as_mut().unwrap(), true), None);

    // Switching to base emits BASE.
    assert_eq!(
        select_fold_bind(&mut cache, true, fold.as_mut().unwrap(), false),
        Some(vk::Pipeline::from_raw(BASE))
    );
    // Consecutive lazy bind + base dispatch skips via StateCache.
    fold = Some(fold_bound(true));
    assert_eq!(select_fold_bind(&mut cache, true, fold.as_mut().unwrap(), false), None);

    // Back to folded emits FOLDED.
    assert_eq!(
        select_fold_bind(&mut cache, true, fold.as_mut().unwrap(), true),
        Some(vk::Pipeline::from_raw(FOLDED))
    );

    // Mid-list indirect_clamp without a new bind_pipeline must rebind folded...
    invalidate_compute_raw_state(&mut cache, &mut fold);
    assert_eq!(
        select_fold_bind(&mut cache, true, fold.as_mut().unwrap(), true),
        Some(vk::Pipeline::from_raw(FOLDED))
    );
    // ...and also rebind base when the next dispatch is unfolded.
    invalidate_compute_raw_state(&mut cache, &mut fold);
    assert_eq!(
        select_fold_bind(&mut cache, true, fold.as_mut().unwrap(), false),
        Some(vk::Pipeline::from_raw(BASE))
    );

    // An intervening non-folded compute bind forces rebind of folded.
    assert!(!cache.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, vk::Pipeline::from_raw(OTHER)));
    fold = Some(fold_bound(true));
    assert_eq!(
        select_fold_bind(&mut cache, true, fold.as_mut().unwrap(), true),
        Some(vk::Pipeline::from_raw(FOLDED))
    );
}

#[test]
fn select_fold_bind_respects_dedup_off_and_heap_exclusion() {
    let mut cache = StateCache::new();
    let mut fold = fold_bound(true);
    assert_eq!(
        select_fold_bind(&mut cache, false, &mut fold, true),
        Some(vk::Pipeline::from_raw(FOLDED))
    );
    // Same Bound without a fresh title bind: Bound::want returns None.
    assert_eq!(select_fold_bind(&mut cache, false, &mut fold, true), None);
    // Fresh lazy bind with dedup=false emits even though StateCache already stores FOLDED.
    let mut fresh = fold_bound(true);
    assert_eq!(
        select_fold_bind(&mut cache, false, &mut fresh, true),
        Some(vk::Pipeline::from_raw(FOLDED))
    );

    assert!(should_defer_fold_bind(true, false));
    assert!(!should_defer_fold_bind(true, true));
    assert!(!should_defer_fold_bind(false, false));
    assert!(!should_defer_fold_bind(false, true));
}
