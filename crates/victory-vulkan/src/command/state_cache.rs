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
/// `CommandBuffer::barrier()` (default OFF).
#[inline]
pub(crate) fn barrier_keep_state() -> bool {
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

#[derive(Clone, Copy, PartialEq, Eq)]
struct StencilOpState {
    fail: vk::StencilOp,
    pass: vk::StencilOp,
    depth_fail: vk::StencilOp,
    compare: vk::CompareOp,
}

#[derive(Clone, Copy)]
struct DescBind {
    valid: bool,
    layout: vk::PipelineLayout,
    first_set: u32,
    set_count: u8,
    dyn_count: u8,
    sets: [vk::DescriptorSet; MAX_SETS],
    dyn_offsets: [u32; MAX_DYN_OFFSETS],
}

impl Default for DescBind {
    fn default() -> Self {
        Self {
            valid: false,
            layout: vk::PipelineLayout::null(),
            first_set: 0,
            set_count: 0,
            dyn_count: 0,
            sets: [vk::DescriptorSet::null(); MAX_SETS],
            dyn_offsets: [0; MAX_DYN_OFFSETS],
        }
    }
}

impl DescBind {
    fn check_and_store(
        &mut self,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[vk::DescriptorSet],
        dyn_offsets: &[u32],
    ) -> bool {
        if sets.len() > MAX_SETS || dyn_offsets.len() > MAX_DYN_OFFSETS {
            self.valid = false;
            return false;
        }
        let n = sets.len();
        let d = dyn_offsets.len();
        if self.valid
            && self.layout == layout
            && self.first_set == first_set
            && self.set_count as usize == n
            && self.dyn_count as usize == d
            && self.sets[..n] == *sets
            && self.dyn_offsets[..d] == *dyn_offsets
        {
            return true;
        }
        self.valid = true;
        self.layout = layout;
        self.first_set = first_set;
        self.set_count = n as u8;
        self.dyn_count = d as u8;
        self.sets[..n].copy_from_slice(sets);
        self.dyn_offsets[..d].copy_from_slice(dyn_offsets);
        false
    }
}

#[derive(Clone, Copy)]
struct PushCache {
    layout: vk::PipelineLayout,
    stages: vk::ShaderStageFlags,
    valid_words: u64,
    bytes: [u8; PUSH_BUF_BYTES],
}

impl Default for PushCache {
    fn default() -> Self {
        Self {
            layout: vk::PipelineLayout::null(),
            stages: vk::ShaderStageFlags::empty(),
            valid_words: 0,
            bytes: [0u8; PUSH_BUF_BYTES],
        }
    }
}

impl PushCache {
    #[inline]
    fn clear(&mut self) {
        self.valid_words = 0;
    }

    #[inline]
    fn word_mask(offset: usize, len: usize) -> Option<u64> {
        if len == 0 || !offset.is_multiple_of(4) || !len.is_multiple_of(4) {
            return None;
        }
        let end = offset.checked_add(len)?;
        if end > PUSH_BUF_BYTES {
            return None;
        }
        let first_word = offset / 4;
        let words = len / 4;
        if words == 64 {
            Some(u64::MAX)
        } else {
            Some(((1u64 << words) - 1) << first_word)
        }
    }

    /// Returns `true` if the exact push was already issued and can be skipped.
    fn check_and_store(
        &mut self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        data: &[u8],
    ) -> bool {
        let off = offset as usize;
        let Some(mask) = Self::word_mask(off, data.len()) else {
            self.clear();
            return false;
        };
        let end = off + data.len();
        if self.layout == layout && self.stages == stages {
            if (self.valid_words & mask) == mask && self.bytes[off..end] == *data {
                return true;
            }
            self.bytes[off..end].copy_from_slice(data);
            self.valid_words |= mask;
            false
        } else {
            self.layout = layout;
            self.stages = stages;
            self.bytes[off..end].copy_from_slice(data);
            self.valid_words = mask;
            false
        }
    }

    fn invalidate_range(&mut self, offset: u32, len: usize) {
        match Self::word_mask(offset as usize, len) {
            Some(mask) => self.valid_words &= !mask,
            None => self.clear(),
        }
    }
}

#[derive(Clone, Copy)]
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
    depth_bias_enable: Option<bool>,
    depth_bias: Option<[u32; 3]>,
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
            depth_bias_enable: None,
            depth_bias: None,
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
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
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
        self.depth_bias_enable = None;
        self.depth_bias = None;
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
    }

    /// Clears state that out-of-band `commands.raw()` helpers (`indirect_clamp`,
    /// `depth_copy`) may mutate immediately before calling `commands.barrier`.
    pub(crate) fn invalidate_after_barrier(&mut self) {
        self.gfx_pipeline = None;
        self.comp_pipeline = None;
        self.push.clear();
        self.desc_sets[0].valid = false;
        self.desc_sets[1].valid = false;
    }

    pub(crate) fn maybe_invalidate_after_barrier(&mut self, keep_state: bool) {
        if !keep_state {
            self.invalidate_after_barrier();
        }
    }

    /// Invalidates compute pipeline and all push constant words after an
    /// out-of-band raw compute bind/push (`indirect_clamp::gpu`).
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
        match point {
            vk::PipelineBindPoint::GRAPHICS => self.gfx_pipeline = Some(pipeline),
            vk::PipelineBindPoint::COMPUTE => self.comp_pipeline = Some(pipeline),
            _ => {}
        }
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

    pub(crate) fn same_or_set_depth_bias_enable(&mut self, on: bool) -> bool {
        same_or_set(&mut self.depth_bias_enable, on)
    }

    pub(crate) fn same_or_set_depth_bias(&mut self, bias: [f32; 3]) -> bool {
        same_or_set(&mut self.depth_bias, bias.map(f32::to_bits))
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
        let do_front = faces.contains(vk::StencilFaceFlags::FRONT);
        let do_back = faces.contains(vk::StencilFaceFlags::BACK);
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
mod tests {
    use super::*;
    use vk::Handle;

    #[test]
    fn a_depth_bias_is_elided_only_while_it_stands() {
        let mut c = StateCache::new();
        let bias = [1.0, 0.00225, 1.8125];
        assert!(!c.same_or_set_depth_bias(bias));
        assert!(c.same_or_set_depth_bias(bias));
        for at in 0..3 {
            let mut other = bias;
            other[at] += 1.0;
            assert!(!c.same_or_set_depth_bias(other), "word {at}");
            assert!(!c.same_or_set_depth_bias(bias));
        }
        // Switched off and on again: the values still stand.
        assert!(!c.same_or_set_depth_bias_enable(true));
        assert!(!c.same_or_set_depth_bias_enable(false));
        assert!(c.same_or_set_depth_bias(bias));
        // Another pipeline's static state (`depth_copy`), a pass's end, a new command buffer: said again.
        c.invalidate_graphics();
        assert!(!c.same_or_set_depth_bias(bias) && !c.same_or_set_depth_bias_enable(false));
        c.reset();
        assert!(!c.same_or_set_depth_bias(bias) && !c.same_or_set_depth_bias_enable(false));
    }

    #[test]
    fn dedup_defaults_on_and_rolls_back_on_zero() {
        assert!(enabled_with(None));
        assert!(enabled_with(Some("1")));
        assert!(!enabled_with(Some("0")));
        assert!(!enabled_with(Some(" off ")));
        assert!(!enabled_with(Some("false")));
    }

    #[test]
    fn pipeline_viewport_scissor_and_float_sign_bits() {
        let mut c = StateCache::new();
        let p1 = vk::Pipeline::from_raw(1);
        let p2 = vk::Pipeline::from_raw(2);
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p1));
        assert!(c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p1));
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p2));
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, p1));
        assert!(c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, p1));

        let vp_pos = vk::Viewport { x: 0.0, y: 0.0, width: 1280.0, height: 720.0, min_depth: 0.0, max_depth: 1.0 };
        let vp_neg = vk::Viewport { x: -0.0, ..vp_pos };
        assert!(!c.same_or_set_viewport(&[vp_pos]));
        assert!(c.same_or_set_viewport(&[vp_pos]));
        assert!(!c.same_or_set_viewport(&[vp_neg]), "-0.0 differs bitwise from +0.0");

        let sc = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1280, height: 720 } };
        assert!(!c.same_or_set_scissor(&[sc]));
        assert!(c.same_or_set_scissor(&[sc]));
        assert!(!c.same_or_set_scissor(&[sc, sc]));
        assert!(!c.same_or_set_scissor(&[sc]), "multi-scissor invalidated single cache");
    }

    #[test]
    fn push_constants_track_partial_words_and_invalidation() {
        let mut c = StateCache::new();
        let l1 = vk::PipelineLayout::from_raw(10);
        let l2 = vk::PipelineLayout::from_raw(20);
        let s = vk::ShaderStageFlags::COMPUTE;
        assert!(!c.same_or_set_push_constants(l1, s, 0, &[1, 2, 3, 4, 5, 6, 7, 8]));
        assert!(c.same_or_set_push_constants(l1, s, 0, &[1, 2, 3, 4, 5, 6, 7, 8]));
        assert!(c.same_or_set_push_constants(l1, s, 4, &[5, 6, 7, 8]), "sub-range hit");
        assert!(!c.same_or_set_push_constants(l1, s, 4, &[9, 9, 9, 9]));
        assert!(c.same_or_set_push_constants(l1, s, 0, &[1, 2, 3, 4]), "untouched word stays valid");
        assert!(!c.same_or_set_push_constants(l2, s, 0, &[1, 2, 3, 4]), "layout change invalidates");
        c.invalidate_push_range(0, 4);
        assert!(!c.same_or_set_push_constants(l2, s, 0, &[1, 2, 3, 4]));
    }

    #[test]
    fn desc_sets_and_barriers_invalidate_cleanly() {
        let mut c = StateCache::new();
        let l = vk::PipelineLayout::from_raw(1);
        let s0 = vk::DescriptorSet::from_raw(100);
        let s1 = vk::DescriptorSet::from_raw(101);
        assert!(!c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, l, 0, &[s0, s1], &[64]));
        assert!(c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, l, 0, &[s0, s1], &[64]));
        assert!(!c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, l, 0, &[s0, s1], &[128]));

        let p = vk::Pipeline::from_raw(7);
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, p));
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p));
        c.invalidate_after_barrier();
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, p));
        assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p));
        assert!(!c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, l, 0, &[s0, s1], &[128]));
    }

    #[test]
    fn mesh_and_graphics_invalidation_clear_expected_dynamic_state() {
        let mut c = StateCache::new();
        assert!(!c.same_or_set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST));
        assert!(c.same_or_set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST));
        assert!(!c.same_or_set_primitive_restart(true));
        assert!(c.same_or_set_primitive_restart(true));
        assert!(!c.same_or_set_depth_test(true));
        c.invalidate_mesh_topology();
        assert!(!c.same_or_set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST));
        assert!(!c.same_or_set_primitive_restart(true));
        assert!(c.same_or_set_depth_test(true));

        assert!(!c.same_or_set_color_blend_enable(0, &[false, true]));
        assert!(c.same_or_set_color_blend_enable(0, &[false, true]));
        assert!(!c.same_or_set_color_blend_enable(1, &[false]));
        c.invalidate_graphics();
        assert!(!c.same_or_set_depth_test(true));
        assert!(!c.same_or_set_color_blend_enable(0, &[false, false]));
    }
}
