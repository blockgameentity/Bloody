//! Depth-plane UAV twins and cross-format depth copies on Vulkan.
//!
//! Xbox Scarlett allows compute shaders (notably GTA6's `CS_GenerateMaterialMasks`)
//! to write a depth-stencil texture (`DXGI 118` `D16_UNORM_S8_UINT`, mapped to
//! `D24_UNORM_S8_UINT`) through an unordered-access view (`STORAGE_IMAGE`),
//! then test `depth_cmp = EQUAL` against it in `VS_TiledLighting` / `TL_PS_*`.
//! Vulkan forbids `VK_IMAGE_USAGE_STORAGE_BIT` on depth formats, so each depth
//! resource bound as a UAV lazily gets a companion colour storage twin
//! (`R16_UNORM`/`R16_UINT` or `R32_SFLOAT`/`R32_UINT`), synced into the depth
//! plane before rendering via [`victory_vulkan::depth_copy::DepthCopy`].

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use victory_vulkan::depth_copy::{DepthCopy, DepthCopyMode};
use victory_vulkan::device::Device;
use victory_vulkan::image::{Image, ImageView};
use victory_vulkan::stream::handles;

use super::depth_twin_array::{
    DepthUavKind, RefuseReason, classify_depth_uav, needs_extra_array_view, note_refused, note_served,
};
use super::{TARGETS, This};
use victory_vulkan::view_shape::ViewShape;

/// Fast lock-free/RwLock registry of `Target` keys that currently own a
/// [`DepthUavTwin`], so barrier recording avoids locking `TARGETS` unless a
/// transitioning resource actually has a depth twin.
static TWIN_KEYS: RwLock<Option<HashSet<usize>>> = RwLock::new(None);
static TWIN_COUNT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The compute pipeline this thread bound last, and a stencil-plane UAV view
    /// created since (resource key, view dxgi, frame) that no pipeline has claimed.
    static LAST_COMPUTE: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    static LAST_COMPUTE_ARC: std::cell::RefCell<Option<std::sync::Arc<str>>> = const { std::cell::RefCell::new(None) };
    static PENDING_STENCIL: std::cell::Cell<Option<(usize, u32, u64)>> = const { std::cell::Cell::new(None) };
}

#[inline]
fn last_compute_string() -> String {
    if let Some(h) = LAST_COMPUTE_ARC.with(|l| l.borrow().clone()) {
        return h.to_string();
    }
    LAST_COMPUTE.with(|l| l.borrow().clone())
}

/// A compute pipeline was bound on this thread. A UAV is created before the
/// dispatch that uses it, so the first pipeline bound after a stencil-plane UAV
/// creation is the likely user (the log line names both it and the one before).
pub(crate) fn note_compute_bound(hash: &str) {
    if let Some((key, view_dxgi, frame)) = PENDING_STENCIL.take() {
        tracing::warn!(
            key = format_args!("{key:#x}"),
            view_dxgi,
            frame,
            next_compute = hash,
            "stencil-plane UAV not routed: the compute pipeline bound after its creation"
        );
    }
    LAST_COMPUTE_ARC.with(|l| {
        let mut l = l.borrow_mut();
        if l.is_some() {
            *l = None;
        }
    });
    LAST_COMPUTE.with(|l| {
        let mut l = l.borrow_mut();
        l.clear();
        l.push_str(hash);
    });
}

/// [`note_compute_bound`] sharing the pipeline's `Arc<str>` without copying bytes on every bind.
pub(crate) fn note_compute_bound_arc(hash: &std::sync::Arc<str>) {
    if let Some((key, view_dxgi, frame)) = PENDING_STENCIL.take() {
        tracing::warn!(
            key = format_args!("{key:#x}"),
            view_dxgi,
            frame,
            next_compute = hash.as_ref(),
            "stencil-plane UAV not routed: the compute pipeline bound after its creation"
        );
    }
    LAST_COMPUTE_ARC.with(|l| {
        let mut l = l.borrow_mut();
        if l.as_ref().is_some_and(|cur| std::sync::Arc::ptr_eq(cur, hash)) {
            return;
        }
        *l = Some(std::sync::Arc::clone(hash));
    });
}

pub(crate) fn has_any_depth_uav_twin() -> bool {
    TWIN_COUNT.load(Ordering::Acquire) > 0
}

pub(crate) fn has_depth_uav_twin(resource: This) -> bool {
    if resource.is_null() || !has_any_depth_uav_twin() {
        return false;
    }
    TWIN_KEYS
        .read()
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)))
}

fn register_depth_uav_twin(key: usize) {
    let mut guard = TWIN_KEYS.write();
    let set = guard.get_or_insert_with(HashSet::new);
    set.insert(key);
    TWIN_COUNT.store(set.len() as u64, Ordering::Release);
}

pub(super) fn unregister_depth_uav_twin(key: usize) {
    if !has_any_depth_uav_twin() {
        return;
    }
    let mut guard = TWIN_KEYS.write();
    if let Some(set) = guard.as_mut() {
        if set.remove(&key) {
            TWIN_COUNT.store(set.len() as u64, Ordering::Release);
        }
    }
}

/// Companion colour storage image mirroring a depth target's depth plane.
pub(crate) struct DepthUavTwin {
    pub(crate) image: std::sync::Arc<Image>,
    pub(crate) read_view: ImageView,
    /// Per-layer (sampled colour, depth attachment) pairs after layer zero.
    pub(crate) slices: Vec<(ImageView, ImageView)>,
    pub(crate) storage_float_view: ImageView,
    pub(crate) storage_uint_view: ImageView,
    /// `TYPE_2D_ARRAY` `(float, uint)` views for a single-layer twin bound through an array UAV slot.
    pub(crate) array_storage_views: Option<(ImageView, ImageView)>,
    pub(crate) mode: DepthCopyMode,
    /// Views of a stencil twin served as stencil SRVs (`twin_stencil.rs`), by component mapping.
    pub(crate) sampled: Vec<(u16, ImageView)>,
}

impl DepthUavTwin {
    /// The view a stencil SRV with component mapping `swizzle` gets: as the plane's own, `.r` and `.g` both read the stencil.
    pub(super) fn sampled_view(&mut self, device: &Device, swizzle: u16) -> Option<u64> {
        if let Some((_, view)) = self.sampled.iter().find(|(s, _)| *s == swizzle) {
            return Some(view.raw());
        }
        let components = victory_vulkan::image::view_components(true, false, swizzle);
        let kind = self.image.description().view_type();
        // No `STORAGE` in its usage: a storage view may not be swizzled.
        let usage = Some(ash::vk::ImageUsageFlags::SAMPLED);
        let view = ImageView::shaped(device, &self.image, kind, self.image.whole(), ash::vk::Format::R8_UINT, components, usage)
            .map_err(|why| tracing::warn!(%why, "no sampled view of a stencil twin"))
            .ok()?;
        let raw = view.raw();
        self.sampled.push((swizzle, view));
        Some(raw)
    }
}

impl Drop for DepthUavTwin {
    fn drop(&mut self) {
        if self.mode == DepthCopyMode::Stencil8 {
            super::twin_stencil::gone(handles::image(self.image.raw()));
        }
    }
}

/// Whether `view_dxgi` targets a stencil plane rather than a depth plane.
fn is_stencil_uav(view_dxgi: u32) -> bool {
    matches!(view_dxgi, 22 | 47 | 62 | 120)
}

#[cold]
fn init_stencil_twins(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var("VICTORY_STENCIL_TWIN").map_or(true, |v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether a stencil-plane UAV of `img` gets an `R8_UINT` twin synced into its stencil
/// (`VICTORY_STENCIL_TWIN=0`: the old drop, no slot). The title's `CS_GenerateMaterialMasks`
/// writes its material flags there; compute programs read them through a stencil view, and no draw tests them (w242..w301).
#[inline]
fn stencil_twins_on(img: &Image) -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let on = match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_stencil_twins(&ON),
    };
    on && img.stencil_twin_spec().is_some()
}

/// Whether `view_dxgi` requests an unsigned-integer UAV view (`R16_UINT` / `R32_UINT`).
fn is_uint_uav(view_dxgi: u32) -> bool {
    matches!(view_dxgi, 42 | 57)
}

fn select_storage_view(twin: &DepthUavTwin, view_dxgi: u32, kind: DepthUavKind) -> Option<u64> {
    let uint = is_uint_uav(view_dxgi);
    if needs_extra_array_view(kind, twin.image.description().array_layers()) {
        let (float_view, uint_view) = twin.array_storage_views.as_ref()?;
        return Some(if uint { uint_view.raw() } else { float_view.raw() });
    }
    Some(if uint {
        twin.storage_uint_view.raw()
    } else {
        twin.storage_float_view.raw()
    })
}

fn refuse(reason: RefuseReason, key: usize, view_dxgi: u32, shape: ViewShape, first: u32, img: &Image) {
    let n = note_refused(reason);
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(
            n,
            reason = reason.as_str(),
            resource = format_args!("{key:#x}"),
            view_dxgi,
            ?shape,
            d = ?img.description(),
            first,
            "a UAV of a depth image with a non-plain shape: no twin, no slot"
        );
    }
}

#[cold]
fn init_depth_arrays(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_DEPTH_ARRAY_TWIN").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn depth_arrays() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_depth_arrays(&ON),
    }
}

/// Lazily creates (if absent) and returns a `STORAGE_IMAGE` `VkImageView` raw
/// handle on the companion depth-plane twin of `key`, or `None` if `img` is not
/// a supported 2D depth image or `view_dxgi` targets stencil.
pub(super) fn storage_view_for_depth(
    device: &Device,
    key: usize,
    img: &Image,
    view_dxgi: u32,
    first: u32,
    shape: ViewShape,
) -> Option<u64> {
    if !img.is_depth() {
        return None;
    }
    let stencil = is_stencil_uav(view_dxgi);
    let d = img.description();
    let kind = match classify_depth_uav(shape, d.array_layers(), first, d.mip_levels(), stencil, depth_arrays()) {
        Ok(k) => k,
        Err(reason) => {
            refuse(reason, key, view_dxgi, shape, first, img);
            return None;
        }
    };
    if stencil && !stencil_twins_on(img) {
        note_refused(RefuseReason::Stencil);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        PENDING_STENCIL.set(Some((key, view_dxgi, frame)));
        if SAID.load(Ordering::Relaxed) < 16 && SAID.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::warn!(
                key = format_args!("{key:#x}"),
                view_dxgi,
                frame,
                previous_compute = last_compute_string(),
                "stencil-plane UAV on depth texture not routed to depth twin"
            );
        }
        return None;
    }
    let cached = TARGETS.with_ref(key, |target| {
        let twin = if stencil {
            target.stencil_uav_twin.as_deref()
        } else {
            target.depth_uav_twin.as_deref()
        }?;
        Some(select_storage_view(twin, view_dxgi, kind))
    });
    if let Some(Some(hit)) = cached {
        if let Some(raw) = hit {
            note_served(kind);
            return Some(raw);
        }
        // Existing single-layer twin lacks dedicated `TYPE_2D_ARRAY` storage views; create them lazily.
        let upgraded = TARGETS
            .with_mut(key, |target| {
                let twin = if stencil {
                    target.stencil_uav_twin.as_deref_mut()
                } else {
                    target.depth_uav_twin.as_deref_mut()
                }?;
                if twin.array_storage_views.is_none() {
                    let views = ImageView::depth_twin_array_storage_views(device, &twin.image, twin.mode)
                        .map_err(|why| {
                            tracing::warn!(
                                key = format_args!("{key:#x}"),
                                %why,
                                "failed to create TYPE_2D_ARRAY storage views for depth-plane UAV twin"
                            );
                            note_refused(RefuseReason::CreateFailed);
                        })
                        .ok()?;
                    twin.array_storage_views = Some(views);
                }
                select_storage_view(twin, view_dxgi, kind)
            })
            .flatten()?;
        note_served(kind);
        return Some(upgraded);
    }
    let Some((twin_desc, mode)) = (if stencil { img.stencil_twin_spec() } else { img.depth_twin_spec() }) else {
        note_refused(RefuseReason::NoSpec);
        return None;
    };
    let twin_img = match Image::new(device, twin_desc) {
        Ok(i) => std::sync::Arc::new(i),
        Err(why) => {
            note_refused(RefuseReason::CreateFailed);
            tracing::warn!(
                key = format_args!("{key:#x}"),
                %why,
                "failed to create depth-plane UAV twin image"
            );
            return None;
        }
    };
    if !twin_img.supports_storage() {
        note_refused(RefuseReason::CreateFailed);
        tracing::warn!(
            key = format_args!("{key:#x}"),
            format = ?twin_desc.format,
            "depth-plane UAV twin format lacks STORAGE_IMAGE support"
        );
        return None;
    }
    if let Err(why) = victory_vulkan::upload::transition_to_general(device, &twin_img) {
        note_refused(RefuseReason::CreateFailed);
        tracing::warn!(
            key = format_args!("{key:#x}"),
            %why,
            "transition_to_general failed for depth-plane UAV twin"
        );
        return None;
    }
    let (read_view, storage_float_view, storage_uint_view) =
        match ImageView::depth_twin_views(device, &twin_img, mode) {
            Ok(views) => views,
            Err(why) => {
                note_refused(RefuseReason::CreateFailed);
                tracing::warn!(
                    key = format_args!("{key:#x}"),
                    %why,
                    "failed to create depth-plane UAV twin views"
                );
                return None;
            }
        };
    let array_storage_views = if needs_extra_array_view(kind, twin_desc.layers) {
        match ImageView::depth_twin_array_storage_views(device, &twin_img, mode) {
            Ok(views) => Some(views),
            Err(why) => {
                note_refused(RefuseReason::CreateFailed);
                tracing::warn!(
                    key = format_args!("{key:#x}"),
                    %why,
                    "failed to create TYPE_2D_ARRAY storage views for depth-plane UAV twin"
                );
                return None;
            }
        }
    } else {
        None
    };
    let mut slices = Vec::new();
    for layer in 1..twin_desc.layers {
        let range = twin_img.whole().base_array_layer(layer).layer_count(1);
        let source = ImageView::with_range(device, &twin_img, range, mode.twin_view_formats().0);
        let dest = ImageView::of_subresource(device, img, 0, layer, false);
        match (source, dest) {
            (Ok(src), Ok(dst)) => slices.push((src, dst)),
            (src, dst) => {
                note_refused(RefuseReason::CreateFailed);
                tracing::warn!(layer, src = ?src.err(), dst = ?dst.err(), "depth twin slice view failed");
                return None;
            }
        }
    }
    if !slices.is_empty() {
        for handle in [twin_img.handle(), img.handle()] {
            victory_vulkan::target_layout::widen_barriers(handle, 1, twin_desc.layers);
        }
    }
    let candidate = DepthUavTwin {
        slices,
        image: twin_img,
        read_view,
        storage_float_view,
        storage_uint_view,
        array_storage_views,
        mode,
        sampled: Vec::new(),
    };
    let (raw, installed) = TARGETS.with_mut(key, |target| {
        let slot = if stencil {
            &mut target.stencil_uav_twin
        } else {
            &mut target.depth_uav_twin
        };
        let installed = slot.is_none();
        let twin = match slot {
            Some(existing) => {
                // Another thread's twin won: views of its own image, as the candidate's image goes with the candidate.
                if needs_extra_array_view(kind, twin_desc.layers) && existing.array_storage_views.is_none() {
                    existing.array_storage_views =
                        ImageView::depth_twin_array_storage_views(device, &existing.image, existing.mode).ok();
                }
                existing
            }
            None => slot.insert(Box::new(candidate)),
        };
        (select_storage_view(twin, view_dxgi, kind), installed)
    })?;
    let raw = raw?;
    if installed {
        register_depth_uav_twin(key);
        if stencil && let Some(copy) = stencil_twin_copy(key as This) {
            super::twin_window::twin_made(&copy);
            super::twin_stencil::made(&copy);
        }
        tracing::info!(
            key = format_args!("{key:#x}"),
            width = twin_desc.width,
            height = twin_desc.height,
            layers = twin_desc.layers,
            depth_format = ?img.description().format,
            twin_format = ?twin_desc.format,
            ?mode,
            ?kind,
            view_dxgi,
            "created a depth or stencil plane UAV twin for storage writes"
        );
    }
    note_served(kind);
    Some(raw)
}

/// The depth plane and the stencil plane, as [`barrier_planes`] bits.
pub(crate) const BOTH_PLANES: u8 = 3;
const DEPTH_PLANE: u8 = 1;
const STENCIL_PLANE: u8 = 2;

/// The copy of `resource`'s stencil twin into its stencil plane, if it has one.
pub(super) fn stencil_twin_copy(resource: This) -> Option<DepthCopy> {
    depth_uav_twin_copy(resource, STENCIL_PLANE).pop()
}

/// The planes a `D3D12_BARRIER_SUBRESOURCE_RANGE` names (first mip or index, mips, first slice, slices, first plane,
/// planes). Writes to a plane it leaves out are not ended by the barrier, so its twin has nothing to sync:
/// `CS_MaterialTilesInitial` writes only depth, and copying the stencil twin again cost 0.25 ms a frame (w301).
/// `VICTORY_TWIN_PLANES=0` = always both.
pub(crate) fn barrier_planes(range: [u32; 6]) -> u8 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TWIN_PLANES").is_none_or(|v| v != "0")) {
        return BOTH_PLANES;
    }
    planes_of(range)
}

fn planes_of([index, mips, _, _, first, count]: [u32; 6]) -> u8 {
    match (mips, first, count) {
        // No mips: `index` is one subresource, or all of them. Without the layer count only 0 is surely depth.
        (0, ..) if index == 0 => DEPTH_PLANE,
        (0, ..) => BOTH_PLANES,
        (_, 0, 1) => DEPTH_PLANE,
        (_, 1, 1) => STENCIL_PLANE,
        _ => BOTH_PLANES,
    }
}

/// The [`DepthCopy`] commands that sync `resource`'s UAV twins into its planes: the depth
/// twin (a fullscreen pass), then the stencil twin (buffer copies, [`DepthCopyMode::Stencil8`]).
pub(crate) fn depth_uav_twin_copy(resource: This, planes: u8) -> Vec<DepthCopy> {
    if !has_depth_uav_twin(resource) {
        return Vec::new();
    }
    TARGETS
        .with_ref(resource as usize, |target| {
            let d = target.image.description();
            if d.mip_levels() != 1 {
                return Vec::new();
            }
            [target.depth_uav_twin.as_deref(), target.stencil_uav_twin.as_deref()]
                .into_iter()
                .flatten()
                .filter(|t| t.slices.len() + 1 == d.array_layers() as usize)
                .filter(|t| planes & if t.mode == DepthCopyMode::Stencil8 { STENCIL_PLANE } else { DEPTH_PLANE } != 0)
                .flat_map(|twin| {
                    let views = std::iter::once((&twin.read_view, &target.view))
                        .chain(twin.slices.iter().map(|(src, dst)| (src, dst)));
                    views.map(move |(src, dst)| DepthCopy {
                        src_image: handles::image(twin.image.raw()),
                        src_view: handles::image_view(src.raw()),
                        src_format: handles::format(twin.image.format_bits()),
                        dst_image: handles::image(target.image.raw()),
                        dst_view: handles::image_view(dst.raw()),
                        dst_format: handles::format(target.image.format_bits()),
                        src_offset: (0, 0),
                        dst_offset: (0, 0),
                        extent: (d.width, d.height),
                        mode: twin.mode,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Logs barriers that name a depth resource with a UAV twin (the first 256,
/// then powers of two): whether the title ever moves it out of unordered
/// access decides whether the twin is copied into the depth plane at all.
/// `words` is the title's barrier header as read (enhanced: sync before/after,
/// access before/after, layout before/after; legacy: kind, flags, state
/// before, state after).
pub(crate) fn note_twin_barrier(resource: This, what: &'static str, words: [u32; 6], range: [u32; 6], ended: bool) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n > 256 && !n.is_power_of_two() {
        return;
    }
    let copies = depth_uav_twin_copy(resource, BOTH_PLANES);
    let copy = copies.first();
    tracing::info!(
        n,
        what,
        resource = format_args!("{:#x}", resource as usize),
        layers = copies.len(),
        extent = ?copy.map(|c| c.extent),
        dst_format = ?copy.map(|c| c.dst_format),
        words = format_args!("{words:x?}"),
        range = format_args!("{range:x?}"),
        ended,
        "a barrier names a depth resource with a UAV twin"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_barrier_syncs_only_the_planes_it_names() {
        assert_eq!(planes_of([u32::MAX, 0, 0, 0, 0, 0]), BOTH_PLANES);
        assert_eq!(planes_of([0, 0, 0, 0, 0, 0]), DEPTH_PLANE);
        assert_eq!(planes_of([1, 0, 0, 0, 0, 0]), BOTH_PLANES);
        assert_eq!(planes_of([0, 1, 0, 1, 0, 1]), DEPTH_PLANE);
        assert_eq!(planes_of([0, 1, 0, 1, 1, 1]), STENCIL_PLANE);
        assert_eq!(planes_of([0, 1, 0, 1, 0, 2]), BOTH_PLANES);
        assert_eq!(planes_of([0, 1, 0, 1, 0, 0]), BOTH_PLANES);
    }
}
