//! Views of a placed target.

use super::*;

#[cold]
fn init_alias_inherit(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var("VICTORY_ALIAS_INHERIT").map_or(true, |v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// The view format to ask of a GPU-written alias image for a placed SRV whose view format is
/// `view_dxgi` (`0` = the SRV's own resource format, `resource_dxgi`). "Inherit" means the placed
/// resource's format, not the alias owner's: a null-desc SRV of a placed `R9G9B9E5_SHAREDEXP` texture
/// over memory an `R32_UINT` UAV writes must be a cast view (`MUTABLE_FORMAT`, 0e46f07d), or the float
/// sample of the `R32_UINT` view gives the packed bits in red and 0 in green and blue (red-only lit
/// target, b13 at-120). `VICTORY_ALIAS_INHERIT=0` = old (the owner's own format).
#[inline]
fn alias_inherit_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_alias_inherit(&ON),
    }
}

/// Lock-free / counter-free version of [`alias_view_dxgi`] for shared read hits.
#[inline]
pub(super) fn alias_view_dxgi_quiet(view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    alias_view_dxgi_with(alias_inherit_enabled(), view_dxgi, resource_dxgi, plane)
}

pub(super) fn alias_view_dxgi(view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    let dxgi = alias_view_dxgi_with(alias_inherit_enabled(), view_dxgi, resource_dxgi, plane);
    if dxgi != view_dxgi {
        // First 16, then powers of two: which formats a null-desc alias SRV inherited.
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::info!(n, resource_dxgi, "alias SRV with no view format inherits the placed resource's format (cast view of the GPU-written image)");
        }
    }
    dxgi
}

pub(super) fn alias_view_dxgi_with(on: bool, view_dxgi: u32, resource_dxgi: u32, plane: Plane) -> u32 {
    if on && view_dxgi == 0 && plane == Plane::Default { resource_dxgi } else { view_dxgi }
}

static MISMATCH_COUNT: AtomicU64 = AtomicU64::new(0);
static MIP_UPGRADE_COUNT: AtomicU64 = AtomicU64::new(0);
static WRITTEN_MISMATCH_COUNT: AtomicU64 = AtomicU64::new(0);
static FORMAT_ALIAS_COUNT: AtomicU64 = AtomicU64::new(0);

fn register_desc_check_counters(out: &mut Vec<(String, u64)>) {
    out.push(("placed_cache.target_desc_mismatch".to_owned(), MISMATCH_COUNT.load(Ordering::Relaxed)));
    out.push(("placed_cache.target_desc_mip_upgrade".to_owned(), MIP_UPGRADE_COUNT.load(Ordering::Relaxed)));
    out.push(("placed_cache.written_desc_mismatch".to_owned(), WRITTEN_MISMATCH_COUNT.load(Ordering::Relaxed)));
    out.push(("placed_cache.target_format_alias".to_owned(), FORMAT_ALIAS_COUNT.load(Ordering::Relaxed)));
}

#[cold]
fn init_placed_desc_check(slot: &std::sync::atomic::AtomicU8) -> bool {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    REGISTERED.call_once(|| crate::counters::register_provider(register_desc_check_counters));
    let on = std::env::var_os("VICTORY_PLACED_DESC_CHECK").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// `VICTORY_PLACED_DESC_CHECK=0` = old behavior: `sampled_placed_view` reuses
/// an existing `TARGETS[addr]` without comparing its description to `desc`.
#[inline]
pub(super) fn placed_desc_check_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_placed_desc_check(&ON),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExistingMatch {
    Exact,
    /// GPU-written image with same geometry and compatible uncompressed format: served as before.
    FormatAlias,
    /// GPU-written image with different geometry or incompatible format: served as before (content is nowhere else) and counted apart.
    WrittenMismatch,
    /// Read-only image with different `phys_signature()`: retired and remade.
    ReadonlyMismatch,
}

fn format_alias_compatible(existing_dxgi: u32, wanted_dxgi: u32) -> bool {
    if existing_dxgi == wanted_dxgi {
        return true;
    }
    let (Some(a), Some(b)) = (
        victory_vulkan::format::from_console(existing_dxgi),
        victory_vulkan::format::from_console(wanted_dxgi),
    ) else {
        return false;
    };
    if a == b {
        return true;
    }
    let color = ash::vk::ImageAspectFlags::COLOR;
    let (aa, ab) = (victory_vulkan::format::aspect(a), victory_vulkan::format::aspect(b));
    if aa == color && ab == color {
        return victory_vulkan::format::view_format_compatible(a, b);
    }
    if aa != color && ab == color {
        return matches!(
            (crate::resource::element(existing_dxgi), crate::resource::element(wanted_dxgi)),
            (Some((x, 1)), Some((y, 1))) if x == y
        );
    }
    false
}

/// Whether an existing target described by `existing` may serve a placed SRV
/// asking for `wanted`. Read-only images require an exact `phys_signature()`
/// (`ReadonlyMismatch` otherwise). GPU-written images are never retired here
/// because their content exists nowhere else: compatible uncompressed aliases
/// return `FormatAlias`, and shape or incompatible-format differences return
/// `WrittenMismatch` (count and log only).
pub(super) fn placed_existing_matches(
    existing: &ResourceDesc,
    wanted: &ResourceDesc,
    gpu_written: bool,
) -> ExistingMatch {
    if existing.phys_signature() == wanted.phys_signature() {
        return ExistingMatch::Exact;
    }
    if !gpu_written {
        return ExistingMatch::ReadonlyMismatch;
    }
    let same_geom = (
        existing.dimension,
        existing.width,
        existing.height,
        existing.depth_or_array_size,
        existing.mip_count(),
        existing.sample_count,
    ) == (
        wanted.dimension,
        wanted.width,
        wanted.height,
        wanted.depth_or_array_size,
        wanted.mip_count(),
        wanted.sample_count,
    );
    if same_geom && format_alias_compatible(existing.format, wanted.format) {
        ExistingMatch::FormatAlias
    } else {
        ExistingMatch::WrittenMismatch
    }
}

/// Whether two read-only descriptions share the exact same texture identity
/// (`dimension`, `depth_or_array_size`, `format`, `layout`, `sample_count`) and
/// differ only in streamed resolution / mip count (normal mip-tail -> full-res streaming).
pub(super) fn is_mip_stream_resize(existing: &ResourceDesc, wanted: &ResourceDesc) -> bool {
    existing.dimension == wanted.dimension
        && existing.depth_or_array_size == wanted.depth_or_array_size
        && existing.format == wanted.format
        && existing.layout == wanted.layout
        && existing.sample_count == wanted.sample_count
        && (existing.width != wanted.width
            || existing.height != wanted.height
            || existing.mip_count() != wanted.mip_count())
}

pub(super) fn check_target_desc_with(
    on: bool,
    addr: u64,
    existing: Option<&ResourceDesc>,
    wanted: &ResourceDesc,
    gpu_written: bool,
    last_write_frame: Option<u64>,
) -> (ExistingMatch, Option<(u32, u32, u32, u32, u32)>) {
    if !on {
        return (ExistingMatch::Exact, None);
    }
    match existing {
        Some(prev) => {
            let written = gpu_written || prev.gpu_writable();
            let m = placed_existing_matches(prev, wanted, written);
            match m {
                ExistingMatch::FormatAlias => {
                    let n = FORMAT_ALIAS_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 16 || n.is_power_of_two() {
                        tracing::info!(
                            n,
                            addr = format_args!("{addr:#x}"),
                            existing_fmt = prev.format,
                            wanted_fmt = wanted.format,
                            size = ?(wanted.width, wanted.height),
                            mips = wanted.mip_count(),
                            "placed SRV reuses a GPU-written image under a compatible alias format"
                        );
                    }
                }
                ExistingMatch::WrittenMismatch => {
                    let n = WRITTEN_MISMATCH_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 32 {
                        tracing::warn!(
                            n,
                            addr = format_args!("{addr:#x}"),
                            last_write_frame = ?last_write_frame,
                            released_or_remapped_since = "not_seen_by_retire",
                            rewritten_since = "unknown",
                            existing = ?(prev.dimension, prev.width, prev.height, prev.depth_or_array_size, prev.mip_count(), prev.format, prev.layout, prev.flags),
                            wanted = ?(wanted.dimension, wanted.width, wanted.height, wanted.depth_or_array_size, wanted.mip_count(), wanted.format, wanted.layout, wanted.flags),
                            "GPU-written placed target differs from view description; keeping it (content is nowhere else)"
                        );
                    }
                }
                ExistingMatch::ReadonlyMismatch => {
                    if is_mip_stream_resize(prev, wanted) {
                        let n = MIP_UPGRADE_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 16 || n.is_power_of_two() {
                            tracing::info!(
                                n,
                                addr = format_args!("{addr:#x}"),
                                existing = ?(prev.dimension, prev.width, prev.height, prev.depth_or_array_size, prev.mip_count(), prev.format, prev.layout),
                                wanted = ?(wanted.dimension, wanted.width, wanted.height, wanted.depth_or_array_size, wanted.mip_count(), wanted.format, wanted.layout),
                                "read-only placed target changed streamed mip resolution; retiring old image"
                            );
                        }
                    } else {
                        let n = MISMATCH_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 16 || n.is_power_of_two() {
                            tracing::warn!(
                                n,
                                addr = format_args!("{addr:#x}"),
                                existing = ?(prev.dimension, prev.width, prev.height, prev.depth_or_array_size, prev.mip_count(), prev.format, prev.layout),
                                wanted = ?(wanted.dimension, wanted.width, wanted.height, wanted.depth_or_array_size, wanted.mip_count(), wanted.format, wanted.layout),
                                "read-only placed target at recycled address does not match the new description; retiring it"
                            );
                        }
                    }
                }
                ExistingMatch::Exact => {}
            }
            (m, None)
        }
        None if gpu_written => (ExistingMatch::Exact, None),
        None => (
            ExistingMatch::Exact,
            Some((
                wanted.width as u32,
                wanted.height,
                if wanted.dimension == crate::resource::TEXTURE_3D {
                    u32::from(wanted.depth_or_array_size).max(1)
                } else {
                    1
                },
                wanted.array_layers(),
                wanted.mip_count(),
            )),
        ),
    }
}

pub(super) fn image_geom_matches(
    img_desc: victory_vulkan::image::Description,
    mip_shift: u32,
    want: (u32, u32, u32, u32, u32),
) -> bool {
    let s = mip_shift;
    img_desc.width == (want.0 >> s).max(1)
        && img_desc.height == (want.1 >> s).max(1)
        && img_desc.depth == (want.2 >> s).max(1)
        && img_desc.layers == want.3
        && img_desc.mips == want.4.saturating_sub(s).max(1)
}

/// Checks an existing `TARGETS[key]` before `sampled_placed_view` reuses it
/// directly by address. Returns `None` only when a **read-only** mismatched
/// image was retired so the caller makes a new one. GPU-written images are
/// never retired here (their content is nowhere else; tracked release/remap
/// already retires them in `retire_resource` / `memory_changed_kind`, and
/// content writes are not tracked for `writable` targets).
///
/// Lock & lifetime note: no `TARGETS`, `DESCRIPTIONS`, or `hazard` lock is
/// held when `made::retire(key)` runs (every read guard has already dropped).
/// `made::retire` calls `forget_texture_slots`, `table_cache::bump_texture`,
/// and hands the old `Target` to `crate::remap::retire` (the retire ring), so
/// no recorded list can observe a freed view or keep showing the retired image.
pub(super) fn check_and_prepare_direct_hit(
    key: usize,
    addr: u64,
    desc: &ResourceDesc,
) -> Option<Option<(u32, u32, u32, u32, u32)>> {
    if !placed_desc_check_enabled() || !TARGETS.contains(key) {
        return Some(None);
    }
    let existing = DESCRIPTIONS.get(key);
    let written = crate::hazard::gpu_written(key);
    let last_write_frame = written.then(|| crate::hazard::last_storage_frame(key)).flatten();
    let (verdict, geom) = check_target_desc_with(true, addr, existing.as_ref(), desc, written, last_write_frame);
    if verdict == ExistingMatch::ReadonlyMismatch {
        // Re-check before retiring so a concurrent thread that replaced `key`
        // with a matching or GPU-written image is never torn down.
        if DESCRIPTIONS.get(key).as_ref().is_some_and(|now| {
            placed_existing_matches(now, desc, crate::hazard::gpu_written(key) || now.gpu_writable())
                == ExistingMatch::ReadonlyMismatch
        }) {
            crate::hazard::retiring(key, crate::hazard::Reason::DescChanged);
            super::super::made::retire(key);
        }
        return None;
    }
    Some(geom)
}

/// Read-only probe for [`view_from`]:
/// - `Some(Some(raw))` = cached/default view hit under a shared read lock.
/// - `Some(None)` = guaranteed `None` (e.g. `rel >= d.mips`) without creating a view.
/// - `None` = cache miss; caller must fall back to `TARGETS.with_mut(...)` + [`view_from`].
pub(in crate::target) fn cached_view_from(
    target: &Target,
    base: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<Option<u64>> {
    let rel = base.saturating_sub(target.mip_shift);
    if shape.own_view() {
        return super::super::shaped::cached_shaped_view(target, rel, plane, view_dxgi, false, shape)
            .map(Some);
    }
    if plane == Plane::Default && view_dxgi != 0 {
        return super::super::storage::cached_cast_or_default_view(target, rel, view_dxgi, false, shape);
    }
    cached_view_from_rel(target, rel, plane)
}

/// Read-only probe for [`view_from_rel`].
pub(in crate::target) fn cached_view_from_rel(target: &Target, rel: u32, plane: Plane) -> Option<Option<u64>> {
    if rel == 0 {
        return Some(Some(target.view_for_plane(plane)));
    }
    cached_view_from_rel_iter(
        target.image.description().mips,
        0,
        target.firsts().iter().map(|(b, p, v)| (*b, *p, v.raw())),
        rel,
        plane,
    )
}

/// Shared non-zero-mip read-only lookup for [`cached_view_from_rel`] and unit tests.
pub(in crate::target) fn cached_view_from_rel_iter(
    mips: u32,
    default_raw: u64,
    mut firsts: impl Iterator<Item = (u32, Plane, u64)>,
    rel: u32,
    plane: Plane,
) -> Option<Option<u64>> {
    if rel == 0 {
        return Some(Some(default_raw));
    }
    if let Some((_, _, raw)) = firsts.find(|(b, p, _)| *b == rel && *p == plane) {
        return Some(Some(raw));
    }
    if rel >= mips {
        return Some(None);
    }
    None
}

/// The view of `target` that starts at mip `base` for `(plane, view_dxgi)`.
pub(in crate::target) fn view_from(
    device: &Device,
    target: &mut Target,
    base: u32,
    plane: Plane,
    view_dxgi: u32,
    shape: ViewShape,
) -> Option<u64> {
    let rel = base.saturating_sub(target.mip_shift);
    if shape.own_view() {
        return super::super::shaped::shaped_view(device, target, rel, plane, view_dxgi, false, shape);
    }
    if plane == Plane::Default && view_dxgi != 0 {
        return super::super::storage::cast_or_default_view(device, target, rel, view_dxgi, false, shape);
    }
    view_from_rel(device, target, rel, plane)
}

/// The view of `target` starting at already-shifted mip `rel` for `plane`.
pub(in crate::target) fn view_from_rel(
    device: &Device,
    target: &mut Target,
    rel: u32,
    plane: Plane,
) -> Option<u64> {
    if rel == 0 {
        return Some(target.view_for_plane(plane));
    }
    if let Some((_, _, view)) = target.firsts().iter().find(|(b, p, _)| *b == rel && *p == plane) {
        return Some(view.raw());
    }
    let d = target.image.description();
    if rel >= d.mips {
        return None;
    }
    let view = if victory_vulkan::format::has_depth_and_stencil(d.format) {
        match plane {
            Plane::Stencil => ImageView::stencil_from_mip(device, &target.image, rel).ok()?,
            Plane::Depth | Plane::Default => {
                ImageView::depth_from_mip(device, &target.image, rel).ok()?
            }
        }
    } else {
        let range = target.image.whole().base_mip_level(rel).level_count(d.mips - rel);
        ImageView::with_range(device, &target.image, range, d.format).ok()?
    };
    let raw = view.raw();
    target.extra_mut().firsts.push((rel, plane, view));
    Some(raw)
}
