//! Focused unit tests for read-lock-first cached view probes, `touch_frame`,
//! and `placed` prelude fast paths.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::format;
use victory_vulkan::pipeline::IMAGE_DIM_2D_ARRAY;
use victory_vulkan::view_shape::ViewShape;

use super::placed::{cached_view_from_rel_iter, fast_mip_range_with, resolve_placed_hit_with};
use super::plane::Plane;
use super::shaped::{cached_shaped_lookup, shaped_key};
use super::storage::cached_cast_probe;
use super::touch_frame_atomic;

#[test]
fn cached_view_from_rel_handles_base_hit_miss_plane_and_oob() {
    let firsts = [
        (1, Plane::Default, 101u64),
        (1, Plane::Depth, 102u64),
        (2, Plane::Stencil, 103u64),
    ];

    // Base mip 0 always hits without touching `firsts`.
    assert_eq!(
        cached_view_from_rel_iter(4, 10, firsts.iter().copied(), 0, Plane::Default),
        Some(Some(10))
    );
    // Cached sub-mip hits distinguish planes.
    assert_eq!(
        cached_view_from_rel_iter(4, 10, firsts.iter().copied(), 1, Plane::Default),
        Some(Some(101))
    );
    assert_eq!(
        cached_view_from_rel_iter(4, 10, firsts.iter().copied(), 1, Plane::Depth),
        Some(Some(102))
    );
    assert_eq!(
        cached_view_from_rel_iter(4, 10, firsts.iter().copied(), 2, Plane::Stencil),
        Some(Some(103))
    );
    // In-range uncached sub-mip misses (must fall back to write lock).
    assert_eq!(
        cached_view_from_rel_iter(4, 10, firsts.iter().copied(), 2, Plane::Default),
        None
    );
    assert_eq!(
        cached_view_from_rel_iter(4, 10, firsts.iter().copied(), 1, Plane::Stencil),
        None
    );
    // Out-of-range sub-mip is definitely unavailable under read lock.
    assert_eq!(
        cached_view_from_rel_iter(4, 10, firsts.iter().copied(), 4, Plane::Default),
        Some(None)
    );
    assert_eq!(
        cached_view_from_rel_iter(4, 10, firsts.iter().copied(), 9, Plane::Depth),
        Some(None)
    );
}

#[test]
fn cached_cast_probe_matches_cast_or_default_across_format_storage_and_shape() {
    let rgba8 = |dxgi: u32| format::from_console(dxgi) == format::from_console(28);
    let rgba8_srgb = |dxgi: u32| format::from_console(dxgi) == format::from_console(29);
    let array_shape = ViewShape {
        tag: IMAGE_DIM_2D_ARRAY,
        first_layer: 0,
        layers: 4,
        swizzle: 0,
        mips: 0,
    };
    let mapped_shape = array_shape.with_swizzle(7);

    let firsts = [(1, Plane::Default, 201u64)];
    let format_views = [
        (0, false, 42u32, 301u64), // sampled format cast
        (1, false, 42u32, 302u64), // sampled format cast at mip 1
        (0, true, 28u32, 303u64),  // linear UAV view for sRGB image
        (0, true, 42u32, 304u64),  // storage format cast
    ];
    let shaped = [
        (shaped_key(0, Plane::Default, false, 0, mapped_shape), 401u64),
        (shaped_key(0, Plane::Default, true, 28, array_shape), 402u64),
    ];

    // 1. Base default view (sampled vs storage).
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 0, false, ViewShape::PLAIN,
        ),
        Some(Some(11))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 0, true, ViewShape::PLAIN,
        ),
        Some(Some(10))
    );

    // 2. Same-format DXGI cast bypasses `format_views` (matches `ImageView::cast_for_dxgi` returning None).
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 28, false, ViewShape::PLAIN,
        ),
        Some(Some(11))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            1, 28, false, ViewShape::PLAIN,
        ),
        Some(Some(201))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            2, 28, false, ViewShape::PLAIN,
        ),
        None
    );
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            4, 28, false, ViewShape::PLAIN,
        ),
        Some(None)
    );

    // 3. Different-format cast hits `format_views` when cached, returns None (write fallback) when absent.
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 42, false, ViewShape::PLAIN,
        ),
        Some(Some(301))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            1, 42, false, ViewShape::PLAIN,
        ),
        Some(Some(302))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 67, false, ViewShape::PLAIN,
        ),
        None
    );
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 42, true, ViewShape::PLAIN,
        ),
        Some(Some(304))
    );

    // 4. sRGB storage view normalises to linear UAV DXGI 28 and hits/misses `format_views`.
    assert_eq!(
        cached_cast_probe(
            rgba8_srgb, 4, true, Some(28), 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 0, true, ViewShape::PLAIN,
        ),
        Some(Some(303))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8_srgb, 4, true, Some(28), 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 29, true, ViewShape::PLAIN,
        ),
        Some(Some(303))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8_srgb, 4, true, Some(28), 10, 11,
            firsts.iter().copied(), [].into_iter(), shaped.iter().copied(),
            0, 29, true, ViewShape::PLAIN,
        ),
        None
    );

    // 5. Storage request on non-storage image returns guaranteed None without write lock.
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, false, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 0, true, ViewShape::PLAIN,
        ),
        Some(None)
    );

    // 6. Shaped views hit when cached (storage strips swizzle and normalises sRGB DXGI).
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 0, false, mapped_shape,
        ),
        Some(Some(401))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8_srgb, 4, true, Some(28), 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            0, 29, true, mapped_shape,
        ),
        Some(Some(402))
    );
    assert_eq!(
        cached_cast_probe(
            rgba8, 4, true, None, 10, 11,
            firsts.iter().copied(), format_views.iter().copied(), shaped.iter().copied(),
            1, 0, false, mapped_shape,
        ),
        None
    );
    assert_eq!(
        cached_shaped_lookup(shaped.iter().copied(), shaped_key(0, Plane::Default, false, 0, mapped_shape)),
        Some(401)
    );
}

#[test]
fn resolve_placed_hit_only_falls_back_to_write_on_view_miss() {
    // 1. Cached view hit: never takes write lock.
    let hit = resolve_placed_hit_with(
        || Some(Ok(Some(Some((42u64, true))))),
        || panic!("must not take write lock on cached view hit"),
    );
    assert_eq!(hit, Some(Ok(Some((42, true)))));

    // 2. Guaranteed unavailable (e.g. rel >= mips): never takes write lock.
    let unavail: Option<Result<Option<(u64, bool)>, ()>> = resolve_placed_hit_with(
        || Some(Ok(Some(None))),
        || panic!("must not take write lock when guaranteed None"),
    );
    assert_eq!(unavail, Some(Ok(None)));

    // 3. Target missing: never takes write lock.
    let missing: Option<Result<Option<(u64, bool)>, ()>> = resolve_placed_hit_with(
        || None,
        || panic!("must not take write lock when target is absent"),
    );
    assert_eq!(missing, None);

    // 4. `target.from > base`: returns Err(()) so caller retires without write lock.
    let stale: Option<Result<Option<(u64, bool)>, ()>> = resolve_placed_hit_with(
        || Some(Err(())),
        || panic!("must not take write lock when target.from > base"),
    );
    assert_eq!(stale, Some(Err(())));

    // 5. Cache miss (`Ok(None)`): falls back to write path and returns its result.
    let mut wrote = false;
    let miss = resolve_placed_hit_with(
        || Some(Ok(None)),
        || {
            wrote = true;
            Some(Ok(Some((99u64, false))))
        },
    );
    assert!(wrote);
    assert_eq!(miss, Some(Ok(Some((99, false)))));
}

#[test]
fn fast_mip_range_skips_layout_only_at_mip_zero_without_clamp() {
    assert_eq!(fast_mip_range_with(false, 0), Some((0, 0)));
    assert_eq!(fast_mip_range_with(false, 1), None);
    assert_eq!(fast_mip_range_with(true, 0), None);
    assert_eq!(fast_mip_range_with(true, 1), None);
}

#[test]
fn touch_frame_updates_only_when_changed() {
    let slot = AtomicU64::new(10);
    touch_frame_atomic(&slot, 10);
    assert_eq!(slot.load(Ordering::Relaxed), 10);
    touch_frame_atomic(&slot, 11);
    assert_eq!(slot.load(Ordering::Relaxed), 11);
    touch_frame_atomic(&slot, 11);
    assert_eq!(slot.load(Ordering::Relaxed), 11);
}
