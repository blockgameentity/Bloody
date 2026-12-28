//! Dynamic pipeline state: the `vkCmdSet*` calls of extended dynamic state 1,
//! 2 and 3 and of vertex-input dynamic state (`docs/vulkan-dynamic-state.md`,
//! section 2).
//!
//! Each wrapper is state, legal in or out of a pass, and refuses with a
//! message when the device was not created with the bit behind it
//! (`Extensions::extended_dynamic_state`, `eds3.*`, `vertex_input_dynamic_state`),
//! the way `draw_multi` refuses without `VK_EXT_multi_draw`: an undefined
//! driver call never reaches a recorder. The core 1.3 commands (EDS1, most
//! of EDS2) are `ash::Device` methods; EDS3, the logic-op command of EDS2 and
//! vertex input are extension tables, loaded once for the process (every
//! device in it comes from the same driver, as `indirect::entry` assumes).

use std::sync::OnceLock;

use ash::vk;

use super::record::CommandBuffer;
use crate::device::Device;

/// Extension tables for the commands `ash::Device` does not carry.
struct Tables {
    eds3: Option<ash::ext::extended_dynamic_state3::Device>,
    vertex_input: Option<ash::ext::vertex_input_dynamic_state::Device>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn tables(device: &Device) -> &'static Tables {
    TABLES.get_or_init(|| {
        let e = &device.extensions;
        // `load` resolves every entry point of the extension and is only
        // sound for an extension that was enabled at device creation, which
        // the flags below say.
        Tables {
            eds3: (e.eds3.count() > 0).then(|| {
                ash::ext::extended_dynamic_state3::Device::load(device.instance(), device.device())
            }),
            vertex_input: e.vertex_input_dynamic_state.then(|| {
                ash::ext::vertex_input_dynamic_state::Device::load(
                    device.instance(),
                    device.device(),
                )
            }),
        }
    })
}

/// Why a state command was refused.
fn missing(what: &str) -> String {
    format!("{what} is not enabled on this device")
}

impl CommandBuffer<'_> {
    fn eds1(&self) -> Result<&ash::Device, String> {
        if self.backend_device().extensions.extended_dynamic_state {
            Ok(self.device())
        } else {
            Err(missing("extendedDynamicState"))
        }
    }

    fn eds2(&self) -> Result<&ash::Device, String> {
        if self.backend_device().extensions.extended_dynamic_state2 {
            Ok(self.device())
        } else {
            Err(missing("extendedDynamicState2"))
        }
    }

    fn eds3(
        &self,
        on: bool,
        name: &str,
    ) -> Result<&'static ash::ext::extended_dynamic_state3::Device, String> {
        match tables(self.backend_device()).eds3.as_ref() {
            Some(table) if on => Ok(table),
            _ => Err(missing(name)),
        }
    }

    /// `vkCmdSetCullMode`.
    pub fn set_cull_mode(&self, mode: vk::CullModeFlags) -> Result<(), String> {
        let device = self.eds1()?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_cull_mode(mode) {
            return Ok(());
        }
        // SAFETY: recording is open and the feature is enabled (`eds1`).
        unsafe { device.cmd_set_cull_mode(self.raw(), mode) };
        Ok(())
    }

    /// `vkCmdSetFrontFace`.
    pub fn set_front_face(&self, face: vk::FrontFace) -> Result<(), String> {
        let device = self.eds1()?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_front_face(face) {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`.
        unsafe { device.cmd_set_front_face(self.raw(), face) };
        Ok(())
    }

    /// `vkCmdSetPrimitiveTopology`: a title's `IASetPrimitiveTopology`.
    pub fn set_primitive_topology(&self, topology: vk::PrimitiveTopology) -> Result<(), String> {
        let device = self.eds1()?;
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_primitive_topology(topology)
        {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`.
        unsafe { device.cmd_set_primitive_topology(self.raw(), topology) };
        Ok(())
    }

    /// `vkCmdSetPrimitiveRestartEnable` (EDS2): the strip cut value.
    pub fn set_primitive_restart(&self, on: bool) -> Result<(), String> {
        let device = self.eds2()?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_primitive_restart(on)
        {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`, with EDS2.
        unsafe { device.cmd_set_primitive_restart_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetDepthTestEnable`.
    pub fn set_depth_test(&self, on: bool) -> Result<(), String> {
        let device = self.eds1()?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_depth_test(on) {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`.
        unsafe { device.cmd_set_depth_test_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetDepthWriteEnable`.
    pub fn set_depth_write(&self, on: bool) -> Result<(), String> {
        let device = self.eds1()?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_depth_write(on) {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`.
        unsafe { device.cmd_set_depth_write_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetDepthCompareOp`.
    pub fn set_depth_compare(&self, op: vk::CompareOp) -> Result<(), String> {
        let device = self.eds1()?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_depth_compare(op) {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`.
        unsafe { device.cmd_set_depth_compare_op(self.raw(), op) };
        Ok(())
    }

    /// `vkCmdSetDepthBoundsTestEnable`. Without core `depthBounds`, forces
    /// `false` (`VUID-vkCmdSetDepthBoundsTestEnable-depthBounds-03349`).
    pub fn set_depth_bounds_test(&self, on: bool) -> Result<(), String> {
        let device = self.eds1()?;
        let on = on && self.backend_device().extensions.depth_bounds;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_depth_bounds_test(on)
        {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`, and `on` is gated by `depthBounds`.
        unsafe { device.cmd_set_depth_bounds_test_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetDepthBounds` (Vulkan 1.0 core; skipped when `depthBounds` is off).
    /// Clamps `min`/`max` to `[0.0, 1.0]` (`VUID-vkCmdSetDepthBounds-minDepthBounds-00600`).
    pub fn set_depth_bounds(&self, min: f32, max: f32) {
        if !self.backend_device().extensions.depth_bounds {
            return;
        }
        let min = if min.is_finite() { min.clamp(0.0, 1.0) } else { 0.0 };
        let max = if max.is_finite() { max.clamp(0.0, 1.0) } else { 1.0 };
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_depth_bounds(min, max)
        {
            return;
        }
        // SAFETY: recording is open and `min`/`max` are in `[0.0, 1.0]`.
        unsafe { self.device().cmd_set_depth_bounds(self.raw(), min, max) };
    }

    /// `vkCmdSetDepthBiasEnable` (EDS2).
    pub fn set_depth_bias_enable(&self, on: bool) -> Result<(), String> {
        let device = self.eds2()?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_depth_bias_enable(on)
        {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`, with EDS2.
        unsafe { device.cmd_set_depth_bias_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetDepthBias`. A device without `depthBiasClamp` takes no clamp but 0 (`VUID-vkCmdSetDepthBias-depthBiasClamp-00790`):
    /// the bias is then unbounded, as it is for a title that states no clamp.
    pub fn set_depth_bias(&self, constant: f32, clamp: f32, slope: f32) {
        let clamp = if self.backend_device().extensions.depth_bias_clamp { clamp } else { 0.0 };
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_depth_bias([constant, clamp, slope]) {
            return;
        }
        // SAFETY: core 1.0 state; recording is open, and the clamp is 0 without its feature.
        unsafe { self.device().cmd_set_depth_bias(self.raw(), constant, clamp, slope) };
    }

    /// `vkCmdSetDepthClampEnableEXT` (EDS3). Without core `depthClamp`, clamps to `false`
    /// (`VUID-vkCmdSetDepthClampEnableEXT-depthClamp-07449`).
    pub fn set_depth_clamp_enable(&self, on: bool) -> Result<(), String> {
        let table = self.eds3(
            self.backend_device().extensions.eds3.depth_clamp_enable,
            "depthClampEnable",
        )?;
        let on = on && self.backend_device().extensions.depth_clamp;
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_depth_clamp_enable(on)
        {
            return Ok(());
        }
        // SAFETY: recording is open, EDS3 depthClampEnable is enabled, and `on` is gated by `depthClamp`.
        unsafe { table.cmd_set_depth_clamp_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetDepthClipEnableEXT` (EDS3 + `VK_EXT_depth_clip_enable`).
    pub fn set_depth_clip_enable(&self, on: bool) -> Result<(), String> {
        let table = self.eds3(
            self.backend_device().extensions.eds3.depth_clip_enable,
            "depthClipEnable",
        )?;
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_depth_clip_enable(on)
        {
            return Ok(());
        }
        // SAFETY: recording is open and both EDS3 depthClipEnable and VK_EXT_depth_clip_enable are enabled.
        unsafe { table.cmd_set_depth_clip_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetStencilTestEnable`.
    pub fn set_stencil_test(&self, on: bool) -> Result<(), String> {
        let device = self.eds1()?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_stencil_test(on) {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`.
        unsafe { device.cmd_set_stencil_test_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetStencilOp` for the faces in `faces`.
    pub fn set_stencil_op(
        &self,
        faces: vk::StencilFaceFlags,
        fail: vk::StencilOp,
        pass: vk::StencilOp,
        depth_fail: vk::StencilOp,
        compare: vk::CompareOp,
    ) -> Result<(), String> {
        let device = self.eds1()?;
        if super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_stencil_op(faces, fail, pass, depth_fail, compare)
        {
            return Ok(());
        }
        // SAFETY: as `set_cull_mode`.
        unsafe { device.cmd_set_stencil_op(self.raw(), faces, fail, pass, depth_fail, compare) };
        Ok(())
    }

    /// `vkCmdSetStencilCompareMask`, both faces.
    pub fn set_stencil_compare_mask(&self, mask: u32) {
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_stencil_compare_mask(mask)
        {
            return;
        }
        // SAFETY: core 1.0 state; recording is open.
        unsafe {
            self.device().cmd_set_stencil_compare_mask(
                self.raw(),
                vk::StencilFaceFlags::FRONT_AND_BACK,
                mask,
            )
        };
    }

    /// `vkCmdSetStencilWriteMask`, both faces.
    pub fn set_stencil_write_mask(&self, mask: u32) {
        if super::state_cache::enabled()
            && self.state.borrow_mut().same_or_set_stencil_write_mask(mask)
        {
            return;
        }
        // SAFETY: core 1.0 state; recording is open.
        unsafe {
            self.device().cmd_set_stencil_write_mask(
                self.raw(),
                vk::StencilFaceFlags::FRONT_AND_BACK,
                mask,
            )
        };
    }

    /// `vkCmdSetBlendConstants`: a title's `OMSetBlendFactor`.
    pub fn set_blend_constants(&self, constants: [f32; 4]) {
        if super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_blend_constants(constants)
        {
            return;
        }
        // SAFETY: core 1.0 state; recording is open.
        unsafe {
            self.device()
                .cmd_set_blend_constants(self.raw(), &constants)
        };
    }

    /// `vkCmdSetColorBlendEnableEXT` from attachment `first`.
    pub fn set_color_blend_enable(&self, first: u32, enable: &[bool]) -> Result<(), String> {
        let table = self.eds3(
            self.backend_device().extensions.eds3.color_blend_enable,
            "colorBlendEnable",
        )?;
        if super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_color_blend_enable(first, enable)
        {
            return Ok(());
        }
        let enable: smallvec::SmallVec<[vk::Bool32; 8]> =
            enable.iter().map(|&on| vk::Bool32::from(on)).collect();
        // SAFETY: recording is open, the bit is enabled and the slice borrows
        // for the call.
        unsafe { table.cmd_set_color_blend_enable(self.raw(), first, &enable) };
        Ok(())
    }

    /// `vkCmdSetColorBlendEquationEXT` from attachment `first`.
    pub fn set_color_blend_equation(
        &self,
        first: u32,
        equations: &[vk::ColorBlendEquationEXT],
    ) -> Result<(), String> {
        let table = self.eds3(
            self.backend_device().extensions.eds3.color_blend_equation,
            "colorBlendEquation",
        )?;
        if super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_color_blend_equation(first, equations)
        {
            return Ok(());
        }
        // SAFETY: as `set_color_blend_enable`.
        unsafe { table.cmd_set_color_blend_equation(self.raw(), first, equations) };
        Ok(())
    }

    /// `vkCmdSetColorWriteMaskEXT` from attachment `first`.
    pub fn set_color_write_mask(
        &self,
        first: u32,
        masks: &[vk::ColorComponentFlags],
    ) -> Result<(), String> {
        let table = self.eds3(
            self.backend_device().extensions.eds3.color_write_mask,
            "colorWriteMask",
        )?;
        if super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_color_write_mask(first, masks)
        {
            return Ok(());
        }
        // SAFETY: as `set_color_blend_enable`.
        unsafe { table.cmd_set_color_write_mask(self.raw(), first, masks) };
        Ok(())
    }

    /// `vkCmdSetPolygonModeEXT`.
    pub fn set_polygon_mode(&self, mode: vk::PolygonMode) -> Result<(), String> {
        let table = self.eds3(
            self.backend_device().extensions.eds3.polygon_mode,
            "polygonMode",
        )?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_polygon_mode(mode) {
            return Ok(());
        }
        // SAFETY: as `set_color_blend_enable`.
        unsafe { table.cmd_set_polygon_mode(self.raw(), mode) };
        Ok(())
    }

    /// `vkCmdSetLogicOpEnableEXT`.
    pub fn set_logic_op_enable(&self, on: bool) -> Result<(), String> {
        let table = self.eds3(
            self.backend_device().extensions.eds3.logic_op_enable,
            "logicOpEnable",
        )?;
        if super::state_cache::enabled() && self.state.borrow_mut().same_or_set_logic_op_enable(on)
        {
            return Ok(());
        }
        // SAFETY: as `set_color_blend_enable`.
        unsafe { table.cmd_set_logic_op_enable(self.raw(), on) };
        Ok(())
    }

    /// `vkCmdSetVertexInputEXT`: the bindings and attributes a title's input
    /// layout declares, in place of the pipeline's baked ones.
    pub fn set_vertex_input(
        &self,
        bindings: &[vk::VertexInputBindingDescription2EXT<'_>],
        attributes: &[vk::VertexInputAttributeDescription2EXT<'_>],
    ) -> Result<(), String> {
        let table = tables(self.backend_device())
            .vertex_input
            .as_ref()
            .ok_or_else(|| missing("vertexInputDynamicState"))?;
        if super::state_cache::enabled()
            && super::state_cache::ext_enabled()
            && self.state.borrow_mut().same_or_set_vertex_input(bindings, attributes)
        {
            return Ok(());
        }
        // SAFETY: recording is open, the feature is enabled and both slices
        // borrow for the call.
        unsafe { table.cmd_set_vertex_input(self.raw(), bindings, attributes) };
        Ok(())
    }

    /// `vkCmdBindVertexBuffers2`: buffers with their offsets, sizes and
    /// strides (a stride here is dynamic only when the pipeline says so).
    pub fn bind_vertex_buffers2(
        &self,
        first: u32,
        buffers: &[vk::Buffer],
        offsets: &[vk::DeviceSize],
        sizes: Option<&[vk::DeviceSize]>,
        strides: Option<&[vk::DeviceSize]>,
    ) -> Result<(), String> {
        let device = self.eds1()?;
        if buffers.is_empty() {
            return Ok(());
        }
        self.state.borrow_mut().invalidate_vertex_buffers();
        // SAFETY: as `set_cull_mode`; Vulkan reads `buffers.len()` of each
        // array, which the caller sizes alike.
        unsafe {
            device.cmd_bind_vertex_buffers2(self.raw(), first, buffers, offsets, sizes, strides)
        };
        Ok(())
    }
}
