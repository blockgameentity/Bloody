//! Where each of a title's render targets was left, so the next pass over it
//! can keep what it holds.
//!
//! A console title draws into one target in several passes, with passes on
//! other targets between them, and clears a target only when it says so
//! (`ClearRenderTargetView`, `ClearDepthStencilView`). Opening every pass with
//! a clear from `UNDEFINED` threw away what the earlier passes drew: the legal
//! screen's heading, menu and half the letters of its text were drawn in one
//! pass and wiped by the next one over the same target. A pass now loads the
//! target from the layout recorded here, and clears only a target that has
//! never been written (nothing to keep) or that the title cleared.
//!
//! Recorded when commands are recorded, which is in submission order for the
//! lists of one queue.

use std::cell::RefCell;
use std::sync::LazyLock;

use ash::vk;
use ash::vk::Handle;
use parking_lot::Mutex;

#[path = "target_layout_hash.rs"]
mod hash;
pub(crate) use hash::HandleMap;
#[path = "target_layout_wide.rs"]
mod wide;
pub use wide::{barrier_extent, barriers_cover, note_subresources, widen_barriers};
#[path = "target_layout_ahead.rs"]
mod ahead;
pub(crate) use ahead::world_changed;
pub use ahead::{Chain, Entry, Mismatch};

static LAYOUTS: LazyLock<Mutex<GlobalState>> = LazyLock::new(|| Mutex::new(GlobalState::default()));

/// Bitmask of pipeline stages that last wrote (or may have touched) an image
/// since its last barrier, used to emit narrow `srcStageMask` / `srcAccessMask`
/// instead of `ALL_COMMANDS / MEMORY_WRITE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TargetWriter(u8);

impl TargetWriter {
    /// Fresh / `UNDEFINED` image: no prior writes to synchronize.
    pub const NONE: Self = Self(0);
    /// Last written as a colour render-pass attachment (`COLOR_ATTACHMENT_OUTPUT`).
    pub const COLOR: Self = Self(1 << 0);
    /// Last written as a depth/stencil attachment (`EARLY_FRAGMENT_TESTS | LATE_FRAGMENT_TESTS`).
    pub const DEPTH_STENCIL: Self = Self(1 << 1);
    /// Last written (or potentially touched in `GENERAL`) by compute (`COMPUTE_SHADER`).
    pub const COMPUTE: Self = Self(1 << 2);
    /// Last written by a transfer op (`ALL_TRANSFER`: clear/copy/upload).
    pub const TRANSFER: Self = Self(1 << 3);
    /// Potentially read/written in `GENERAL` by graphics shaders (`ALL_GRAPHICS`).
    pub const GRAPHICS_SHADER: Self = Self(1 << 4);
    /// Unknown / conservative fallback (`ALL_COMMANDS / MEMORY_WRITE`).
    pub const ALL: Self = Self(1 << 5);

    /// Combines two writer masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether all bits of `other` are present in `self`.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Whether no writer stages are recorded.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Synchronization2 `(srcStageMask, srcAccessMask)` covering all writers in `self`.
    pub fn src_scope(self) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        if self.0 == 0 {
            return (S::NONE, A::NONE);
        }
        if self.contains(Self::ALL) {
            return (S::ALL_COMMANDS, A::MEMORY_WRITE);
        }
        let mut stage = S::NONE;
        let mut access = A::NONE;
        if self.contains(Self::COLOR) {
            stage |= S::COLOR_ATTACHMENT_OUTPUT;
            access |= A::COLOR_ATTACHMENT_WRITE;
        }
        if self.contains(Self::DEPTH_STENCIL) {
            stage |= S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
            access |= A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        }
        if self.contains(Self::COMPUTE) {
            stage |= S::COMPUTE_SHADER;
            access |= A::SHADER_WRITE;
        }
        if self.contains(Self::TRANSFER) {
            stage |= S::ALL_TRANSFER;
            access |= A::TRANSFER_WRITE;
        }
        if self.contains(Self::GRAPHICS_SHADER) {
            stage |= S::ALL_GRAPHICS;
            access |= A::SHADER_WRITE;
        }
        (stage, access)
    }
}

/// Tracked layout and writer history for one `VkImage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TargetState {
    pub(crate) layout: vk::ImageLayout,
    pub(crate) writer: TargetWriter,
    pub(crate) compute_epoch: u64,
    pub(crate) graphics_epoch: u64,
}

impl Default for TargetState {
    fn default() -> Self {
        Self {
            layout: vk::ImageLayout::UNDEFINED,
            writer: TargetWriter::NONE,
            compute_epoch: 0,
            graphics_epoch: 0,
        }
    }
}

impl TargetState {
    fn new(
        layout: vk::ImageLayout,
        writer: TargetWriter,
        compute_epoch: u64,
        graphics_epoch: u64,
    ) -> Self {
        Self {
            layout,
            writer,
            compute_epoch,
            graphics_epoch,
        }
    }

    fn effective_writer(self, compute_epoch: u64, graphics_epoch: u64) -> TargetWriter {
        if self.layout == vk::ImageLayout::UNDEFINED {
            return TargetWriter::NONE;
        }
        let mut w = self.writer;
        if matches!(
            self.layout,
            vk::ImageLayout::GENERAL | vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        ) {
            if compute_epoch > self.compute_epoch {
                w = w.union(TargetWriter::COMPUTE);
            }
            if graphics_epoch > self.graphics_epoch {
                w = w.union(TargetWriter::GRAPHICS_SHADER);
            }
        }
        w
    }
}

#[derive(Clone, Debug, Default)]
struct GlobalState {
    entries: HandleMap<TargetState>,
    compute_epoch: u64,
    graphics_epoch: u64,
}

/// Per-stream image layout and writer table keyed by raw `VkImage` handle.
#[derive(Clone, Debug, Default)]
pub struct LayoutMap {
    pub(crate) entries: HandleMap<TargetState>,
    pub(crate) compute_epoch: u64,
    pub(crate) graphics_epoch: u64,
    /// Images the recorder asked for that the plan did not name: it was told `UNDEFINED`.
    pub(crate) missed: smallvec::SmallVec<[u64; 2]>,
}

impl LayoutMap {
    /// Entry layout recorded for `raw`, if present.
    pub fn get(&self, raw: &u64) -> Option<&vk::ImageLayout> {
        self.entries.get(raw).map(|s| &s.layout)
    }

    /// Entry writer mask recorded for `raw` (including epoch effects at the
    /// stream's entry point), if present.
    pub fn writer(&self, raw: &u64) -> Option<TargetWriter> {
        self.entries
            .get(raw)
            .map(|s| s.effective_writer(self.compute_epoch, self.graphics_epoch))
    }
}

thread_local! {
    /// Per-worker layout/writer map active during parallel `Stream::record_with`,
    /// eliminating lock contention and cross-stream races on `LAYOUTS`.
    static LOCAL_LAYOUTS: RefCell<Option<LayoutMap>> = const { RefCell::new(None) };
}

/// The layout `image` was left in, or `UNDEFINED` for one never written.
pub fn get(image: vk::Image) -> vk::ImageLayout {
    state_of(image).0
}

/// The layout and effective last writer stage(s) of `image`.
pub fn state_of(image: vk::Image) -> (vk::ImageLayout, TargetWriter) {
    let raw = image.as_raw();
    let local = LOCAL_LAYOUTS.with(|cell| {
        cell.borrow_mut().as_mut().map(|map| {
            let state = map.entries.get(&raw).copied().unwrap_or_else(|| {
                if raw != 0 {
                    map.missed.push(raw);
                }
                TargetState::default()
            });
            (
                state.layout,
                state.effective_writer(map.compute_epoch, map.graphics_epoch),
            )
        })
    });
    if let Some(pair) = local {
        return pair;
    }
    let guard = LAYOUTS.lock();
    let state = guard.entries.get(&raw).copied().unwrap_or_default();
    (
        state.layout,
        state.effective_writer(guard.compute_epoch, guard.graphics_epoch),
    )
}

/// `image` is now in `layout` with conservative `TargetWriter::ALL` (or `NONE`
/// if `UNDEFINED`).
pub fn set(image: vk::Image, layout: vk::ImageLayout) {
    let writer = if layout == vk::ImageLayout::UNDEFINED {
        TargetWriter::NONE
    } else {
        TargetWriter::ALL
    };
    set_writer(image, layout, writer);
}

/// `image` is now in `layout`, last written by `writer`.
pub fn set_writer(image: vk::Image, layout: vk::ImageLayout, writer: TargetWriter) {
    let raw = image.as_raw();
    let updated_local = LOCAL_LAYOUTS.with(|cell| {
        if let Some(map) = cell.borrow_mut().as_mut() {
            let state = TargetState::new(layout, writer, map.compute_epoch, map.graphics_epoch);
            map.entries.insert(raw, state);
            true
        } else {
            false
        }
    });
    if !updated_local {
        let mut guard = LAYOUTS.lock();
        let state = TargetState::new(layout, writer, guard.compute_epoch, guard.graphics_epoch);
        guard.entries.insert(raw, state);
    }
}

/// Records that a compute dispatch ran (may have read/written any `GENERAL` image).
pub fn note_compute_dispatch() {
    bump_epoch(|c, _| *c = c.saturating_add(1));
}

/// Records that a graphics draw ran (may have sampled/written any `GENERAL` image).
pub fn note_graphics_draw() {
    bump_epoch(|_, g| *g = g.saturating_add(1));
}

fn bump_epoch(f: impl FnOnce(&mut u64, &mut u64)) {
    let mut f = Some(f);
    let updated_local = LOCAL_LAYOUTS.with(|cell| {
        if let Some(map) = cell.borrow_mut().as_mut() {
            if let Some(f) = f.take() {
                f(&mut map.compute_epoch, &mut map.graphics_epoch);
            }
            true
        } else {
            false
        }
    });
    if !updated_local && let Some(f) = f {
        let state = &mut *LAYOUTS.lock();
        f(&mut state.compute_epoch, &mut state.graphics_epoch);
    }
}

/// Runs `f` with a thread-local layout map seeded with `initial`, returning
/// `(result, final_layouts)` without touching the global `LAYOUTS` mutex.
pub fn with_local_layouts<R>(initial: LayoutMap, f: impl FnOnce() -> R) -> (R, LayoutMap) {
    struct Restore(Option<LayoutMap>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            LOCAL_LAYOUTS.with(|cell| *cell.borrow_mut() = prev);
        }
    }
    let prev = LOCAL_LAYOUTS.with(|cell| cell.borrow_mut().replace(initial));
    let _restore = Restore(prev);
    let result = f();
    let final_map = LOCAL_LAYOUTS
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    (result, final_map)
}

/// Read-mostly overlay over global `LAYOUTS` used by the sequential pre-pass
/// that computes per-stream entry layouts before parallel recording.
pub struct LayoutSnapshot<'a> {
    base: &'a HandleMap<TargetState>,
    overrides: HandleMap<TargetState>,
    compute_epoch: u64,
    graphics_epoch: u64,
    /// What the plan of a submission recorded ahead took from before it ([`Chain::plan`]).
    reads: Option<RefCell<ahead::Reads>>,
}

impl LayoutSnapshot<'_> {
    /// Creates an empty seed `LayoutMap` stamped with the current planned epochs.
    pub fn start_stream(&self) -> LayoutMap {
        LayoutMap {
            entries: HandleMap::default(),
            compute_epoch: self.compute_epoch,
            graphics_epoch: self.graphics_epoch,
            missed: Default::default(),
        }
    }

    /// Returns the state of `image` visible at the current point in the plan.
    fn state(&self, image: vk::Image) -> TargetState {
        let raw = image.as_raw();
        let state = self.overrides.get(&raw).or_else(|| self.base.get(&raw)).copied().unwrap_or_default();
        if let Some(reads) = &self.reads {
            reads.borrow_mut().note(raw, state);
        }
        state
    }

    /// Returns the layout of `image` visible at the current point in the plan.
    pub fn get(&self, image: vk::Image) -> vk::ImageLayout {
        self.state(image).layout
    }

    /// Advances the planned compute dispatch epoch.
    pub fn note_compute(&mut self) {
        self.compute_epoch = self.compute_epoch.saturating_add(1);
    }

    /// Advances the planned graphics draw epoch.
    pub fn note_graphics(&mut self) {
        self.graphics_epoch = self.graphics_epoch.saturating_add(1);
    }

    /// Advances the planned layout of `image` with conservative `TargetWriter::ALL`.
    pub fn touch(&mut self, seed: &mut LayoutMap, image: vk::Image, next_layout: vk::ImageLayout) {
        let writer = if next_layout == vk::ImageLayout::UNDEFINED {
            TargetWriter::NONE
        } else {
            TargetWriter::ALL
        };
        self.touch_writer(seed, image, next_layout, writer);
    }

    /// Advances the planned layout and writer of `image` while capturing its
    /// entry state on the first touch in `seed`.
    pub fn touch_writer(
        &mut self,
        seed: &mut LayoutMap,
        image: vk::Image,
        next_layout: vk::ImageLayout,
        writer: TargetWriter,
    ) {
        let raw = image.as_raw();
        let prev = self.state(image);
        seed.entries.entry(raw).or_insert(prev);
        let state = TargetState::new(next_layout, writer, self.compute_epoch, self.graphics_epoch);
        self.overrides.insert(raw, state);
    }

    /// Captures the entry state of `image` in `seed` without modifying it.
    pub fn peek(&self, seed: &mut LayoutMap, image: vk::Image) {
        let raw = image.as_raw();
        seed.entries.entry(raw).or_insert_with(|| self.state(image));
    }
}

/// Runs `f` against an immutable borrow of global `LAYOUTS` without cloning it.
pub fn plan_with<R>(f: impl FnOnce(&mut LayoutSnapshot<'_>) -> R) -> R {
    let guard = LAYOUTS.lock();
    let mut snapshot = LayoutSnapshot {
        base: &guard.entries,
        overrides: HandleMap::default(),
        compute_epoch: guard.compute_epoch,
        graphics_epoch: guard.graphics_epoch,
        reads: None,
    };
    f(&mut snapshot)
}

/// Commits per-stream final local layouts into global `LAYOUTS` in stream order.
pub fn commit_layouts(maps: &[LayoutMap]) {
    if maps.is_empty() {
        return;
    }
    let mut guard = LAYOUTS.lock();
    for map in maps {
        for (&raw, &state) in &map.entries {
            guard.entries.insert(raw, state);
        }
        guard.compute_epoch = guard.compute_epoch.max(map.compute_epoch);
        guard.graphics_epoch = guard.graphics_epoch.max(map.graphics_epoch);
    }
}

/// Nothing is known of any image (tests).
#[cfg(test)]
pub(crate) fn reset() {
    *LAYOUTS.lock() = GlobalState::default();
    wide::reset();
}

/// `image` is gone: a new image may get its handle, and starts undefined.
pub fn forget(image: vk::Image) {
    LAYOUTS.lock().entries.remove(&image.as_raw());
    wide::forget(image);
}

/// What a pass does with an attachment found in `layout`: keep it, or clear
/// one that holds nothing yet.
pub fn load_op(layout: vk::ImageLayout) -> vk::AttachmentLoadOp {
    if layout == vk::ImageLayout::GENERAL {
        vk::AttachmentLoadOp::LOAD
    } else {
        vk::AttachmentLoadOp::CLEAR
    }
}

pub use crate::depth_load::depth_load_op;

/// What a title clear writes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClearValue {
    Color([f32; 4]),
    /// `ClearDepthStencilView`: the planes its flags named.
    DepthStencil {
        depth: Option<f32>,
        stencil: Option<u8>,
    },
}

pub use crate::open_pass::OpenPass;

/// Builds the pre-clear transition barrier for an outside-of-pass clear of
/// `image` using its tracked last writer stage instead of `ALL_COMMANDS`.
pub fn clear_pre_barrier(image: vk::Image, format: vk::Format) -> crate::command::Barrier {
    let (before, writer) = state_of(image);
    let (src, src_access) = writer.src_scope();
    crate::command::Barrier::Image {
        image,
        aspect: crate::format::aspect(format),
        from: before,
        to: vk::ImageLayout::GENERAL,
        src,
        dst: vk::PipelineStageFlags2::ALL_TRANSFER,
        src_access,
        dst_access: vk::AccessFlags2::TRANSFER_WRITE,
    }
}

fn clear_aspect(format: vk::Format, depth: Option<f32>, stencil: Option<u8>) -> vk::ImageAspectFlags {
    let mut aspect = vk::ImageAspectFlags::empty();
    if depth.is_some() {
        aspect |= vk::ImageAspectFlags::DEPTH;
    }
    if stencil.is_some() && crate::format::aspect(format).contains(vk::ImageAspectFlags::STENCIL) {
        aspect |= vk::ImageAspectFlags::STENCIL;
    }
    aspect
}

/// The attachment a clear of `value` is, for `vkCmdClearAttachments`, or `None`
/// when its flags name no plane the format has.
pub fn clear_attachment(
    format: vk::Format,
    value: ClearValue,
    color_attachment: u32,
) -> Option<vk::ClearAttachment> {
    let attachment = match value {
        ClearValue::Color(color) => vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment,
            clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: color } },
        },
        ClearValue::DepthStencil { depth, stencil } => vk::ClearAttachment {
            aspect_mask: clear_aspect(format, depth, stencil),
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: depth.unwrap_or(0.0),
                    stencil: u32::from(stencil.unwrap_or(0)),
                },
            },
        },
    };
    (!attachment.aspect_mask.is_empty()).then_some(attachment)
}

/// Records a title clear of `image`: inside `open` when the image is one of
/// its attachments, else outside a pass as a transfer clear in `GENERAL`.
pub fn record_clear(
    commands: &crate::command::CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
    open: &OpenPass,
) {
    record_clear_area(commands, image, format, value, None, open);
}

/// [`record_clear`] for a clear of the mip/slice and rectangles `area` names:
/// inside the pass only when the pass draws into that very subresource
/// (rectangles via `vkCmdClearAttachments`); outside a pass a whole-view
/// subresource clear (rectangles outside a pass are the stream's business:
/// it opens a pass over the view).
pub fn record_clear_area(
    commands: &crate::command::CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
    area: Option<&crate::clear_area::ClearArea>,
    open: &OpenPass,
) {
    if commands.pass_is_open() {
        let index = match value {
            ClearValue::Color(_) => open.color_slot(image, area),
            ClearValue::DepthStencil { .. } => open.holds_clear(image, area, value).then_some(0),
        };
        if let Some(index) = index
            && let Some(attachment) = clear_attachment(format, value, index as u32)
        {
            match area.map(|a| a.rects.as_slice()).filter(|r| !r.is_empty()) {
                Some(rects) => commands.clear_attachments_rects(&[attachment], rects),
                None => commands.clear_attachments(&[attachment], open.extent),
            }
        }
        return;
    }
    if crate::bisect::barriers_enabled() {
        commands.barrier(&[clear_pre_barrier(image, format)]);
    }
    record_clear_outside_area(commands, image, format, value, area);
}

/// Records the transfer clear command (without its pre-barrier) and marks
/// `image` as `GENERAL` written by `TargetWriter::TRANSFER`.
pub fn record_clear_outside_body(
    commands: &crate::command::CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
) {
    record_clear_outside_area(commands, image, format, value, None);
}

/// [`record_clear_outside_body`] over the mip/slice `area` names (a plain
/// area or none = the whole image, as before).
pub fn record_clear_outside_area(
    commands: &crate::command::CommandBuffer<'_>,
    image: vk::Image,
    format: vk::Format,
    value: ClearValue,
    area: Option<&crate::clear_area::ClearArea>,
) {
    let sub = area.filter(|a| a.mip != 0 || a.layer != 0).map(|a| (a.mip, a.layer));
    match value {
        ClearValue::Color(color) => {
            let (mip, layer) = sub.unwrap_or((0, 0));
            commands.clear_color_subresource(image, vk::ImageLayout::GENERAL, color, mip, layer)
        }
        ClearValue::DepthStencil { depth, stencil } => {
            let aspect = clear_aspect(format, depth, stencil);
            if !aspect.is_empty() {
                let value = vk::ClearDepthStencilValue {
                    depth: depth.unwrap_or(0.0),
                    stencil: u32::from(stencil.unwrap_or(0)),
                };
                match sub {
                    Some((mip, layer)) => commands.clear_depth_subresource(
                        image,
                        vk::ImageLayout::GENERAL,
                        aspect,
                        value,
                        mip,
                        layer,
                    ),
                    None => commands.clear_depth_image(image, vk::ImageLayout::GENERAL, aspect, value),
                }
            }
        }
    }
    set_writer(image, vk::ImageLayout::GENERAL, TargetWriter::TRANSFER);
}

#[cfg(test)]
#[path = "target_layout_tests.rs"]
mod tests;
