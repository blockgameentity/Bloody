//! Per-command-buffer redundant state elision (`VICTORY_CMD_STATE_DEDUP`, default ON; `=0` rollback).
//!
//! Tracks the last Vulkan state emitted into a [`super::CommandBuffer`] so repeated
//! `vkCmdBindPipeline`, `vkCmdSet*`, `vkCmdPushConstants`, and `vkCmdBindDescriptorSets`
//! calls with identical values are skipped before entering the driver.
//!
//! Safety against out-of-band raw `vkCmd*` calls:
//! - `depth_copy::record` binds its own graphics pipeline (which only declares
//!   `VIEWPORT`/`SCISSOR` dynamic), sets viewport/scissor/push descriptor set 0/
//!   push constants, then calls `commands.bind_graphics(false)`, which calls
//!   [`StateCache::invalidate_graphics`] (clearing `gfx_pipeline`, graphics
//!   dynamic states, `push`, and `desc_sets[0]`).
//! - `indirect_clamp::gpu` calls `commands.invalidate_compute_raw()`
//!   unconditionally before its raw compute bind/push calls, clearing
//!   `comp_pipeline`, all `push` words, and marking `CommandBuffer::fold`
//!   deferred.
//! - `CommandBuffer::barrier()` preserves `StateCache` only when opt-in
//!   `VICTORY_BARRIER_KEEP_STATE=1` is set (default OFF: keeps legacy
//!   [`StateCache::invalidate_after_barrier`]).
//! - Note: `VK_EXT_descriptor_buffer` binds in `descriptor/bound/state.rs` and
//!   `descriptor/buffer.rs` bypass `desc_sets`; do not assume `desc_sets` stays
//!   fresh if a command buffer mixes descriptor-buffer and descriptor-set binds
//!   on the same bind point without a `push_descriptor_buffer` in between.
//! - Mesh pipelines omit `PRIMITIVE_TOPOLOGY` and `PRIMITIVE_RESTART_ENABLE` from
//!   their dynamic state list, so binding one calls [`StateCache::invalidate_mesh_topology`].

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use ash::vk;

mod ext;
pub(crate) use ext::ext_enabled;
#[cfg(test)]
pub(crate) use ext::ext_enabled_with;
mod parts;
use parts::{DescBind, PushCache, StencilOpState};

const MAX_ATTACH: usize = 8;
const MAX_SETS: usize = 8;
const MAX_DYN_OFFSETS: usize = 8;
const PUSH_BUF_BYTES: usize = 256;

/// `VICTORY_CMD_STATE_DEDUP=0` turns redundant command-state elision off (default ON).
#[inline]
pub(crate) fn enabled() -> bool {
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = enabled_with(std::env::var("VICTORY_CMD_STATE_DEDUP").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

pub(crate) fn enabled_with(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0" | "off" | "false"))
}

/// `VICTORY_BARRIER_KEEP_STATE=1` keeps `StateCache` across
/// `CommandBuffer::barrier()` (default OFF). The cache is one command buffer's and kept up either way, so the
/// in-run A/B may flip this at any barrier.
#[inline]
pub(crate) fn barrier_keep_state() -> bool {
    use victory_core::ab::live::{Live, get};
    if let Some(on) = get(Live::BarrierKeepState) {
        return on;
    }
    if super::record_slim_v2::enabled() {
        return true;
    }
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_barrier_keep_state(&ON),
    }
}

#[cold]
fn init_barrier_keep_state(slot: &AtomicU8) -> bool {
    let on = barrier_keep_state_with(std::env::var("VICTORY_BARRIER_KEEP_STATE").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

pub(crate) fn barrier_keep_state_with(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1" | "on" | "true"))
}

#[inline]
fn viewport_eq(a: vk::Viewport, b: vk::Viewport) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.width.to_bits() == b.width.to_bits()
        && a.height.to_bits() == b.height.to_bits()
        && a.min_depth.to_bits() == b.min_depth.to_bits()
        && a.max_depth.to_bits() == b.max_depth.to_bits()
}

#[inline]
fn blend_eq(a: vk::ColorBlendEquationEXT, b: vk::ColorBlendEquationEXT) -> bool {
    a.src_color_blend_factor == b.src_color_blend_factor
        && a.dst_color_blend_factor == b.dst_color_blend_factor
        && a.color_blend_op == b.color_blend_op
        && a.src_alpha_blend_factor == b.src_alpha_blend_factor
        && a.dst_alpha_blend_factor == b.dst_alpha_blend_factor
        && a.alpha_blend_op == b.alpha_blend_op
}

#[inline]
fn f32x4_bits(v: [f32; 4]) -> [u32; 4] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), v[3].to_bits()]
}

#[derive(Clone)]
pub(crate) struct StateCache {
    gfx_pipeline: Option<vk::Pipeline>,
    comp_pipeline: Option<vk::Pipeline>,
    viewport: Option<vk::Viewport>,
    scissor: Option<vk::Rect2D>,
    stencil_ref: Option<u32>,
    cull_mode: Option<vk::CullModeFlags>,
    front_face: Option<vk::FrontFace>,
    primitive_topology: Option<vk::PrimitiveTopology>,
    primitive_restart: Option<bool>,
    depth_test: Option<bool>,
    depth_write: Option<bool>,
    depth_compare: Option<vk::CompareOp>,
    depth_bounds_test: Option<bool>,
    depth_bounds: Option<[u32; 2]>,
    depth_bias_enable: Option<bool>,
    depth_bias: Option<[u32; 3]>,
    depth_clamp_enable: Option<bool>,
    depth_clip_enable: Option<bool>,
    stencil_test: Option<bool>,
    stencil_front: Option<StencilOpState>,
    stencil_back: Option<StencilOpState>,
    stencil_compare_mask: Option<u32>,
    stencil_write_mask: Option<u32>,
    blend_constants: Option<[u32; 4]>,
    polygon_mode: Option<vk::PolygonMode>,
    logic_op_enable: Option<bool>,
    blend_enable_mask: u8,
    blend_enable: [bool; MAX_ATTACH],
    blend_eq_mask: u8,
    blend_eq: [vk::ColorBlendEquationEXT; MAX_ATTACH],
    write_mask_bits: u8,
    write_mask: [vk::ColorComponentFlags; MAX_ATTACH],
    push: PushCache,
    desc_sets: [DescBind; 2],
    ext: Option<Box<ext::StateCacheExt>>,
}

impl Default for StateCache {
    fn default() -> Self {
        Self::new()
    }
}

impl StateCache {
    pub(crate) const fn new() -> Self {
        Self {
            gfx_pipeline: None,
            comp_pipeline: None,
            viewport: None,
            scissor: None,
            stencil_ref: None,
            cull_mode: None,
            front_face: None,
            primitive_topology: None,
            primitive_restart: None,
            depth_test: None,
            depth_write: None,
            depth_compare: None,
            depth_bounds_test: None,
            depth_bounds: None,
            depth_bias_enable: None,
            depth_bias: None,
            depth_clamp_enable: None,
            depth_clip_enable: None,
            stencil_test: None,
            stencil_front: None,
            stencil_back: None,
            stencil_compare_mask: None,
            stencil_write_mask: None,
            blend_constants: None,
            polygon_mode: None,
            logic_op_enable: None,
            blend_enable_mask: 0,
            blend_enable: [false; MAX_ATTACH],
            blend_eq_mask: 0,
            blend_eq: [vk::ColorBlendEquationEXT {
                src_color_blend_factor: vk::BlendFactor::ZERO,
                dst_color_blend_factor: vk::BlendFactor::ZERO,
                color_blend_op: vk::BlendOp::ADD,
                src_alpha_blend_factor: vk::BlendFactor::ZERO,
                dst_alpha_blend_factor: vk::BlendFactor::ZERO,
                alpha_blend_op: vk::BlendOp::ADD,
            }; MAX_ATTACH],
            write_mask_bits: 0,
            write_mask: [vk::ColorComponentFlags::empty(); MAX_ATTACH],
            push: PushCache {
                layout: vk::PipelineLayout::null(),
                stages: vk::ShaderStageFlags::empty(),
                valid_words: 0,
                bytes: [0u8; PUSH_BUF_BYTES],
            },
            desc_sets: [DescBind {
                valid: false,
                layout: vk::PipelineLayout::null(),
                first_set: 0,
                set_count: 0,
                dyn_count: 0,
                sets: [vk::DescriptorSet::null(); MAX_SETS],
                dyn_offsets: [0; MAX_DYN_OFFSETS],
            }; 2],
            ext: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        let mut ext = self.ext.take();
        if let Some(e) = ext.as_mut() {
            e.reset();
        }
        *self = Self::new();
        self.ext = ext;
    }

    /// Clears graphics pipeline and dynamic states (called on `bind_graphics(false)`,
    /// which covers `end_rendering` and `depth_copy::record`'s out-of-band bind).
    pub(crate) fn invalidate_graphics(&mut self) {
        self.gfx_pipeline = None;
        self.viewport = None;
        self.scissor = None;
        self.stencil_ref = None;
        self.cull_mode = None;
        self.front_face = None;
        self.primitive_topology = None;
        self.primitive_restart = None;
        self.depth_test = None;
        self.depth_write = None;
        self.depth_compare = None;
        self.depth_bounds_test = None;
        self.depth_bounds = None;
        self.depth_bias_enable = None;
        self.depth_bias = None;
        self.depth_clamp_enable = None;
        self.depth_clip_enable = None;
        self.stencil_test = None;
        self.stencil_front = None;
        self.stencil_back = None;
        self.stencil_compare_mask = None;
        self.stencil_write_mask = None;
        self.blend_constants = None;
        self.polygon_mode = None;
        self.logic_op_enable = None;
        self.blend_enable_mask = 0;
        self.blend_eq_mask = 0;
        self.write_mask_bits = 0;
        self.push.clear();
        self.desc_sets[0].valid = false;
        if let Some(e) = self.ext.as_mut() { e.invalidate_graphics(); }
    }

    pub(crate) fn invalidate_after_barrier(&mut self) {
        self.gfx_pipeline = None;
        self.comp_pipeline = None;
        self.push.clear();
        self.desc_sets[0].valid = false;
        self.desc_sets[1].valid = false;
        if let Some(e) = self.ext.as_mut() { e.invalidate_after_barrier(); }
    }

    pub(crate) fn maybe_invalidate_after_barrier(&mut self, keep_state: bool) {
        if !keep_state {
            self.invalidate_after_barrier();
        }
    }

    pub(crate) fn invalidate_compute_raw(&mut self) {
        self.clear_pipeline(vk::PipelineBindPoint::COMPUTE);
        self.push.clear();
    }

    pub(crate) fn invalidate_mesh_topology(&mut self) {
        self.primitive_topology = None;
        self.primitive_restart = None;
    }

    pub(crate) fn clear_pipeline(&mut self, point: vk::PipelineBindPoint) {
        match point {
            vk::PipelineBindPoint::GRAPHICS => self.gfx_pipeline = None,
            vk::PipelineBindPoint::COMPUTE => self.comp_pipeline = None,
            _ => {}
        }
    }

    pub(crate) fn set_pipeline(&mut self, point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
        match point { vk::PipelineBindPoint::GRAPHICS => self.gfx_pipeline = Some(pipeline), vk::PipelineBindPoint::COMPUTE => self.comp_pipeline = Some(pipeline), _ => {} }
    }

    /// Returns `true` if `pipeline` is already bound at `point` and may be skipped.
    pub(crate) fn same_or_set_pipeline(
        &mut self,
        point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline,
    ) -> bool {
        let slot = match point {
            vk::PipelineBindPoint::GRAPHICS => &mut self.gfx_pipeline,
            vk::PipelineBindPoint::COMPUTE => &mut self.comp_pipeline,
            _ => return false,
        };
        if *slot == Some(pipeline) {
            return true;
        }
        *slot = Some(pipeline);
        false
    }

    pub(crate) fn same_or_set_viewport(&mut self, viewports: &[vk::Viewport]) -> bool {
        if let [vp] = viewports {
            if self.viewport.is_some_and(|prev| viewport_eq(prev, *vp)) {
                return true;
            }
            self.viewport = Some(*vp);
            false
        } else {
            self.viewport = None;
            false
        }
    }

    pub(crate) fn same_or_set_scissor(&mut self, scissors: &[vk::Rect2D]) -> bool {
        if let [sc] = scissors {
            if self.scissor == Some(*sc) {
                return true;
            }
            self.scissor = Some(*sc);
            false
        } else {
            self.scissor = None;
            false
        }
    }

    pub(crate) fn same_or_set_stencil_ref(&mut self, reference: u32) -> bool {
        if self.stencil_ref == Some(reference) {
            return true;
        }
        self.stencil_ref = Some(reference);
        false
    }

    pub(crate) fn same_or_set_cull_mode(&mut self, mode: vk::CullModeFlags) -> bool {
        same_or_set(&mut self.cull_mode, mode)
    }

    pub(crate) fn same_or_set_front_face(&mut self, face: vk::FrontFace) -> bool {
        same_or_set(&mut self.front_face, face)
    }

    pub(crate) fn same_or_set_primitive_topology(&mut self, topo: vk::PrimitiveTopology) -> bool {
        same_or_set(&mut self.primitive_topology, topo)
    }

    pub(crate) fn same_or_set_primitive_restart(&mut self, on: bool) -> bool {
        same_or_set(&mut self.primitive_restart, on)
    }

    pub(crate) fn same_or_set_depth_test(&mut self, on: bool) -> bool {
        same_or_set(&mut self.depth_test, on)
    }

    pub(crate) fn same_or_set_depth_write(&mut self, on: bool) -> bool {
        same_or_set(&mut self.depth_write, on)
    }

    pub(crate) fn same_or_set_depth_compare(&mut self, op: vk::CompareOp) -> bool {
        same_or_set(&mut self.depth_compare, op)
    }

    pub(crate) fn same_or_set_depth_bounds_test(&mut self, on: bool) -> bool {
        same_or_set(&mut self.depth_bounds_test, on)
    }

    pub(crate) fn same_or_set_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        same_or_set(&mut self.depth_bounds, [min.to_bits(), max.to_bits()])
    }

    pub(crate) fn same_or_set_depth_bias_enable(&mut self, on: bool) -> bool {
        same_or_set(&mut self.depth_bias_enable, on)
    }

    pub(crate) fn same_or_set_depth_bias(&mut self, bias: [f32; 3]) -> bool {
        same_or_set(&mut self.depth_bias, bias.map(f32::to_bits))
    }

    pub(crate) fn same_or_set_depth_clamp_enable(&mut self, on: bool) -> bool {
        same_or_set(&mut self.depth_clamp_enable, on)
    }

    pub(crate) fn same_or_set_depth_clip_enable(&mut self, on: bool) -> bool {
        same_or_set(&mut self.depth_clip_enable, on)
    }

    pub(crate) fn same_or_set_stencil_test(&mut self, on: bool) -> bool {
        same_or_set(&mut self.stencil_test, on)
    }

    pub(crate) fn same_or_set_stencil_op(
        &mut self,
        faces: vk::StencilFaceFlags,
        fail: vk::StencilOp,
        pass: vk::StencilOp,
        depth_fail: vk::StencilOp,
        compare: vk::CompareOp,
    ) -> bool {
        let next = StencilOpState {
            fail,
            pass,
            depth_fail,
            compare,
        };
        let (do_front, do_back) = (faces.contains(vk::StencilFaceFlags::FRONT), faces.contains(vk::StencilFaceFlags::BACK));
        if !do_front && !do_back {
            return false;
        }
        let front_same = !do_front || self.stencil_front == Some(next);
        let back_same = !do_back || self.stencil_back == Some(next);
        if front_same && back_same {
            return true;
        }
        if do_front {
            self.stencil_front = Some(next);
        }
        if do_back {
            self.stencil_back = Some(next);
        }
        false
    }

    pub(crate) fn same_or_set_stencil_compare_mask(&mut self, mask: u32) -> bool {
        same_or_set(&mut self.stencil_compare_mask, mask)
    }

    pub(crate) fn same_or_set_stencil_write_mask(&mut self, mask: u32) -> bool {
        same_or_set(&mut self.stencil_write_mask, mask)
    }

    pub(crate) fn same_or_set_blend_constants(&mut self, constants: [f32; 4]) -> bool {
        same_or_set(&mut self.blend_constants, f32x4_bits(constants))
    }

    pub(crate) fn same_or_set_polygon_mode(&mut self, mode: vk::PolygonMode) -> bool {
        same_or_set(&mut self.polygon_mode, mode)
    }

    pub(crate) fn same_or_set_logic_op_enable(&mut self, on: bool) -> bool {
        same_or_set(&mut self.logic_op_enable, on)
    }

    pub(crate) fn same_or_set_color_blend_enable(&mut self, first: u32, enable: &[bool]) -> bool {
        let start = first as usize;
        if enable.is_empty() || start + enable.len() > MAX_ATTACH {
            self.blend_enable_mask = 0;
            return false;
        }
        let mut all_same = true;
        for (i, &on) in enable.iter().enumerate() {
            let idx = start + i;
            let bit = 1u8 << idx;
            if (self.blend_enable_mask & bit) == 0 || self.blend_enable[idx] != on {
                all_same = false;
                self.blend_enable[idx] = on;
                self.blend_enable_mask |= bit;
            }
        }
        all_same
    }

    pub(crate) fn same_or_set_color_blend_equation(
        &mut self,
        first: u32,
        equations: &[vk::ColorBlendEquationEXT],
    ) -> bool {
        let start = first as usize;
        if equations.is_empty() || start + equations.len() > MAX_ATTACH {
            self.blend_eq_mask = 0;
            return false;
        }
        let mut all_same = true;
        for (i, &eq) in equations.iter().enumerate() {
            let idx = start + i;
            let bit = 1u8 << idx;
            if (self.blend_eq_mask & bit) == 0 || !blend_eq(self.blend_eq[idx], eq) {
                all_same = false;
                self.blend_eq[idx] = eq;
                self.blend_eq_mask |= bit;
            }
        }
        all_same
    }

    pub(crate) fn same_or_set_color_write_mask(
        &mut self,
        first: u32,
        masks: &[vk::ColorComponentFlags],
    ) -> bool {
        let start = first as usize;
        if masks.is_empty() || start + masks.len() > MAX_ATTACH {
            self.write_mask_bits = 0;
            return false;
        }
        let mut all_same = true;
        for (i, &mask) in masks.iter().enumerate() {
            let idx = start + i;
            let bit = 1u8 << idx;
            if (self.write_mask_bits & bit) == 0 || self.write_mask[idx] != mask {
                all_same = false;
                self.write_mask[idx] = mask;
                self.write_mask_bits |= bit;
            }
        }
        all_same
    }

    pub(crate) fn same_or_set_push_constants(
        &mut self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        bytes: &[u8],
    ) -> bool {
        self.push.check_and_store(layout, stages, offset, bytes)
    }

    pub(crate) fn invalidate_push(&mut self) {
        self.push.clear();
    }

    pub(crate) fn invalidate_push_range(&mut self, offset: u32, len: usize) {
        self.push.invalidate_range(offset, len);
    }

    pub(crate) fn same_or_set_desc_sets(
        &mut self,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> bool {
        let idx = match point {
            vk::PipelineBindPoint::GRAPHICS => 0,
            vk::PipelineBindPoint::COMPUTE => 1,
            _ => return false,
        };
        self.desc_sets[idx].check_and_store(layout, first_set, sets, dynamic_offsets)
    }

    pub(crate) fn invalidate_desc_sets(&mut self, point: vk::PipelineBindPoint) {
        if let Some(e) = self.ext.as_mut() { e.invalidate_desc_sets(point); }
        match point {
            vk::PipelineBindPoint::GRAPHICS => self.desc_sets[0].valid = false,
            vk::PipelineBindPoint::COMPUTE => self.desc_sets[1].valid = false,
            _ => {
                self.desc_sets[0].valid = false;
                self.desc_sets[1].valid = false;
            }
        }
    }
}

#[inline]
fn same_or_set<T: Copy + PartialEq>(slot: &mut Option<T>, val: T) -> bool {
    if *slot == Some(val) {
        return true;
    }
    *slot = Some(val);
    false
}

#[cfg(test)]
mod ext_tests;
#[cfg(test)]
mod tests;
