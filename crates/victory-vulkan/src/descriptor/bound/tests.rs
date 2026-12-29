use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ash::vk;

use super::state::{BindAction, CachedBindTracker, should_shrink_registry};
use super::{lookup_layout, write_mapped_bytes};

struct FakeBinding {
    alive: AtomicBool,
    stride: u64,
}

impl FakeBinding {
    fn new(stride: u64) -> Arc<Self> {
        Arc::new(Self {
            alive: AtomicBool::new(true),
            stride,
        })
    }
}

fn step(
    tracker: &mut CachedBindTracker<FakeBinding>,
    point: vk::PipelineBindPoint,
    layout: u64,
    param_bytes: u64,
    lookups: &AtomicUsize,
    current: &Arc<FakeBinding>,
) -> Option<BindAction> {
    tracker
        .resolve_and_plan(
            point,
            layout,
            |s| s.alive.load(Ordering::Acquire),
            || {
                lookups.fetch_add(1, Ordering::Relaxed);
                Some(Arc::clone(current))
            },
            |s| (param_bytes / 1024) * s.stride,
        )
        .map(|(_, action)| action)
}

#[test]
fn cache_hits_skip_repeat_lookups_and_deduplicate_offsets() {
    let mut tracker = CachedBindTracker::default();
    let lookups = AtomicUsize::new(0);
    let binding = FakeBinding::new(64);

    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            0,
            &lookups,
            &binding,
        ),
        Some(BindAction::BindAndSetAll { set0_offset: 0 })
    );
    assert_eq!(lookups.load(Ordering::Relaxed), 1);

    // Same layout & offset is a Noop and does not re-query the registry.
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            0,
            &lookups,
            &binding,
        ),
        Some(BindAction::Noop)
    );
    // Changed Set 0 offset emits SetParam only.
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            2048,
            &lookups,
            &binding,
        ),
        Some(BindAction::SetParam { set0_offset: 128 })
    );
    assert_eq!(lookups.load(Ordering::Relaxed), 1);
}

#[test]
fn graphics_and_compute_bind_points_track_offsets_independently() {
    let mut tracker = CachedBindTracker::default();
    let lookups = AtomicUsize::new(0);
    let binding = FakeBinding::new(64);

    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            1024,
            &lookups,
            &binding,
        ),
        Some(BindAction::BindAndSetAll { set0_offset: 64 })
    );
    // Compute on the same layout still needs SetAll (buffers already bound).
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::COMPUTE,
            0x100,
            0,
            &lookups,
            &binding,
        ),
        Some(BindAction::SetAll { set0_offset: 0 })
    );
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            1024,
            &lookups,
            &binding,
        ),
        Some(BindAction::Noop)
    );
    assert_eq!(lookups.load(Ordering::Relaxed), 1);
}

#[test]
fn invalidate_all_and_invalidate_offsets_preserve_alive_cache() {
    let mut tracker = CachedBindTracker::default();
    let lookups = AtomicUsize::new(0);
    let binding = FakeBinding::new(64);

    step(
        &mut tracker,
        vk::PipelineBindPoint::GRAPHICS,
        0x100,
        0,
        &lookups,
        &binding,
    );
    tracker.invalidate_offsets();
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            0,
            &lookups,
            &binding,
        ),
        Some(BindAction::SetAll { set0_offset: 0 })
    );

    tracker.invalidate_all();
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            1024,
            &lookups,
            &binding,
        ),
        Some(BindAction::BindAndSetAll { set0_offset: 64 })
    );
    assert_eq!(lookups.load(Ordering::Relaxed), 1);
}

#[test]
fn dead_binding_forces_relookup_and_rebind_on_handle_reuse() {
    let mut tracker = CachedBindTracker::default();
    let lookups = AtomicUsize::new(0);
    let first = FakeBinding::new(64);

    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            1024,
            &lookups,
            &first,
        ),
        Some(BindAction::BindAndSetAll { set0_offset: 64 })
    );
    first.alive.store(false, Ordering::Release);

    // Same raw layout handle reused by a new BindingState must rebind and use new stride.
    let second = FakeBinding::new(128);
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            1024,
            &lookups,
            &second,
        ),
        Some(BindAction::BindAndSetAll { set0_offset: 128 })
    );
    assert_eq!(lookups.load(Ordering::Relaxed), 2);
}

#[test]
fn null_or_missing_layout_returns_none_without_corrupting_valid_cache() {
    let mut tracker = CachedBindTracker::default();
    let lookups = AtomicUsize::new(0);
    let binding = FakeBinding::new(64);

    assert!(lookup_layout(vk::PipelineLayout::null()).is_none());
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0,
            0,
            &lookups,
            &binding,
        ),
        None
    );

    step(
        &mut tracker,
        vk::PipelineBindPoint::GRAPHICS,
        0x100,
        0,
        &lookups,
        &binding,
    );
    let missing = tracker.resolve_and_plan(
        vk::PipelineBindPoint::GRAPHICS,
        0x200,
        |s| s.alive.load(Ordering::Acquire),
        || {
            lookups.fetch_add(1, Ordering::Relaxed);
            None
        },
        |_| 0,
    );
    assert!(missing.is_none());
    // Original live cache entry for 0x100 remains intact.
    assert_eq!(
        step(
            &mut tracker,
            vk::PipelineBindPoint::GRAPHICS,
            0x100,
            0,
            &lookups,
            &binding,
        ),
        Some(BindAction::Noop)
    );
    assert_eq!(lookups.load(Ordering::Relaxed), 2);
}

#[test]
fn write_mapped_bytes_copies_exact_bytes_across_sizes_and_alignments() {
    #[repr(align(16))]
    struct Buf([u8; 64]);

    for (offset, len) in [(0usize, 4usize), (4, 4), (0, 8), (8, 8), (0, 16), (0, 24), (1, 13)] {
        let mut dst = Buf([0u8; 64]);
        let src: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(17).wrapping_add(3)).collect();
        // SAFETY: `dst` is 64 bytes and `offset + len <= 64`.
        unsafe { write_mapped_bytes(dst.0.as_mut_ptr().add(offset), &src) };
        assert_eq!(&dst.0[offset..offset + len], &src[..]);
        assert!(dst.0[..offset].iter().all(|&b| b == 0));
        assert!(dst.0[offset + len..].iter().all(|&b| b == 0));
    }
}

#[test]
fn fill_repeated_copies_exact_patterns_across_sizes_and_alignments() {
    #[repr(align(16))]
    struct Buf([u8; 256]);

    for (offset, stride, count) in [
        (0usize, 4usize, 10usize),
        (2, 4, 5),
        (0, 8, 8),
        (4, 8, 4),
        (0, 32, 6),
        (1, 7, 9),
        (0, 8, 0),
    ] {
        let mut dst = Buf([0xEEu8; 256]);
        let pattern: Vec<u8> = (0..stride).map(|i| (i as u8).wrapping_mul(29).wrapping_add(5)).collect();
        // SAFETY: `offset + stride * count <= 256`.
        unsafe { super::fill_repeated(dst.0.as_mut_ptr().add(offset), &pattern, count) };
        for i in 0..count {
            let at = offset + i * stride;
            assert_eq!(&dst.0[at..at + stride], &pattern[..]);
        }
        assert!(dst.0[..offset].iter().all(|&b| b == 0xEE));
        assert!(dst.0[offset + stride * count..].iter().all(|&b| b == 0xEE));
    }
}

#[test]
fn registry_shrink_triggers_only_for_large_sparse_maps() {
    assert!(!should_shrink_registry(0, 64), "tiny maps stay allocated");
    assert!(!should_shrink_registry(64, 256), "4x ratio is boundary, not sparse");
    assert!(should_shrink_registry(63, 256), "over 4x spare shrinks");
    assert!(should_shrink_registry(0, 128), "empty grown map shrinks");
}
