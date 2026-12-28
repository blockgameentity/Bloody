//! Dynamic state, pipeline libraries and shader objects: what the adapter
//! offers of them, and the feature chain that turns them on.
//!
//! `docs/vulkan-dynamic-state.md` plans to move the title's draw state out of
//! the pipeline key. Nothing records a dynamic-state command yet; this is only
//! the device side, so later steps do not have to touch device creation again.
//! Every group is enabled only when the adapter reports both the extension and
//! its feature bit, and `Extensions` records which came back.

use std::ffi::{CStr, c_void};

use ash::vk;

/// The `VK_EXT_extended_dynamic_state3` bits the migration plan needs
/// (section 2 of the document): everything a title's blend, raster and
/// multisample state is set through. The other 21 bits stay off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Eds3 {
    pub depth_clamp_enable: bool,
    pub polygon_mode: bool,
    pub rasterization_samples: bool,
    pub sample_mask: bool,
    pub alpha_to_coverage_enable: bool,
    pub logic_op_enable: bool,
    pub color_blend_enable: bool,
    pub color_blend_equation: bool,
    pub color_write_mask: bool,
    /// Also needs `VK_EXT_depth_clip_enable`'s own feature.
    pub depth_clip_enable: bool,
}

impl Eds3 {
    /// Every bit the plan needs came back.
    pub fn all(&self) -> bool {
        *self == Eds3::ALL
    }

    /// How many of the ten are on.
    pub fn count(&self) -> usize {
        self.bits().iter().filter(|(_, on)| *on).count()
    }

    const ALL: Eds3 = Eds3 {
        depth_clamp_enable: true,
        polygon_mode: true,
        rasterization_samples: true,
        sample_mask: true,
        alpha_to_coverage_enable: true,
        logic_op_enable: true,
        color_blend_enable: true,
        color_blend_equation: true,
        color_write_mask: true,
        depth_clip_enable: true,
    };

    /// `(name, on)` for each bit, for a log line.
    pub fn bits(&self) -> [(&'static str, bool); 10] {
        [
            ("depth_clamp_enable", self.depth_clamp_enable),
            ("polygon_mode", self.polygon_mode),
            ("rasterization_samples", self.rasterization_samples),
            ("sample_mask", self.sample_mask),
            ("alpha_to_coverage_enable", self.alpha_to_coverage_enable),
            ("logic_op_enable", self.logic_op_enable),
            ("color_blend_enable", self.color_blend_enable),
            ("color_blend_equation", self.color_blend_equation),
            ("color_write_mask", self.color_write_mask),
            ("depth_clip_enable", self.depth_clip_enable),
        ]
    }
}

/// What the adapter offers, and so what is enabled.
#[derive(Clone, Debug, Default)]
pub(super) struct Offered {
    pub(super) extended_dynamic_state: bool,
    pub(super) extended_dynamic_state2: bool,
    pub(super) extended_dynamic_state2_logic_op: bool,
    pub(super) eds3: Eds3,
    pub(super) vertex_input_dynamic_state: bool,
    pub(super) dynamic_rendering_unused_attachments: bool,
    pub(super) graphics_pipeline_library: bool,
    pub(super) shader_object: bool,
    pub(super) depth_clip_enable: bool,
    /// `VK_EXT_depth_bias_control`, and the `depthBiasExact` bit that makes a
    /// float target's bias exact (`raster::bias`).
    pub(super) depth_bias_control: bool,
    pub(super) depth_bias_exact: bool,
    /// Core 1.3 `pipelineCreationCacheControl`: `FAIL_ON_PIPELINE_COMPILE_REQUIRED`.
    pub(super) pipeline_creation_cache_control: bool,
    /// `graphicsPipelineLibraryFastLinking` (a property, not a feature).
    pub(super) gpl_fast_linking: bool,
    /// `graphicsPipelineLibraryIndependentInterpolationDecoration`.
    pub(super) gpl_independent_interpolation_decoration: bool,
    /// EDS3 `dynamicPrimitiveTopologyUnrestricted`: a topology class may change
    /// between draws without a new pipeline.
    pub(super) dynamic_primitive_topology_unrestricted: bool,
}

/// Asks the adapter, once. A group whose extension is not listed is not
/// queried at all (its feature struct would be an unknown chain node).
pub(super) fn query(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    available: &[String],
) -> Offered {
    let has = |name: &CStr| available.iter().any(|a| name.to_string_lossy() == *a);
    let mut eds = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
    let mut eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
    let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
    let mut vid = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
    let mut unused = vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
    let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
    let mut object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
    let mut clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
    let mut bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
    let mut cache = vk::PhysicalDevicePipelineCreationCacheControlFeatures::default();
    let mut tail: *mut c_void = std::ptr::null_mut();
    // Each node's `p_next` is written once, from the tail forward, and every
    // struct is a local that outlives the query below.
    macro_rules! link {
        ($on:expr, $node:ident) => {
            if $on {
                $node.p_next = tail;
                tail = std::ptr::from_mut(&mut $node).cast::<c_void>();
            }
        };
    }
    let (has_eds, has_eds3) = (
        has(vk::EXT_EXTENDED_DYNAMIC_STATE_NAME),
        has(vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME),
    );
    link!(has_eds, eds);
    link!(has(vk::EXT_EXTENDED_DYNAMIC_STATE2_NAME), eds2);
    link!(has_eds3, eds3);
    link!(has(vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME), vid);
    link!(
        has(vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME),
        unused
    );
    link!(
        has(vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME) && has(vk::KHR_PIPELINE_LIBRARY_NAME),
        gpl
    );
    link!(has(vk::EXT_SHADER_OBJECT_NAME), object);
    link!(has(vk::EXT_DEPTH_CLIP_ENABLE_NAME), clip);
    link!(has(vk::EXT_DEPTH_BIAS_CONTROL_NAME), bias);
    link!(true, cache);
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: tail,
        ..Default::default()
    };
    // SAFETY: a physical device the caller's instance listed; the chain is
    // locals that outlive the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };

    let on = |b: vk::Bool32| b == vk::TRUE;
    let clip_ok = on(clip.depth_clip_enable);
    let bias_ok = on(bias.depth_bias_control);
    let eds3_bits = Eds3 {
        depth_clamp_enable: on(eds3.extended_dynamic_state3_depth_clamp_enable),
        polygon_mode: on(eds3.extended_dynamic_state3_polygon_mode),
        rasterization_samples: on(eds3.extended_dynamic_state3_rasterization_samples),
        sample_mask: on(eds3.extended_dynamic_state3_sample_mask),
        alpha_to_coverage_enable: on(eds3.extended_dynamic_state3_alpha_to_coverage_enable),
        logic_op_enable: on(eds3.extended_dynamic_state3_logic_op_enable),
        color_blend_enable: on(eds3.extended_dynamic_state3_color_blend_enable),
        color_blend_equation: on(eds3.extended_dynamic_state3_color_blend_equation),
        color_write_mask: on(eds3.extended_dynamic_state3_color_write_mask),
        // `vkCmdSetDepthClipEnableEXT` needs `depthClipEnable` itself.
        depth_clip_enable: on(eds3.extended_dynamic_state3_depth_clip_enable) && clip_ok,
    };

    // The two properties the plan relies on, one query for both.
    let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
    let mut eds3_props = vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT::default();
    let (has_gpl, mut ptail) = (
        gpl.graphics_pipeline_library == vk::TRUE,
        std::ptr::null_mut(),
    );
    if has_gpl {
        gpl_props.p_next = ptail;
        ptail = std::ptr::from_mut(&mut gpl_props).cast::<c_void>();
    }
    if has_eds3 {
        eds3_props.p_next = ptail;
        ptail = std::ptr::from_mut(&mut eds3_props).cast::<c_void>();
    }
    let mut props = vk::PhysicalDeviceProperties2 {
        p_next: ptail,
        ..Default::default()
    };
    // SAFETY: as above; the property structs are locals too.
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };

    Offered {
        extended_dynamic_state: has_eds && on(eds.extended_dynamic_state),
        extended_dynamic_state2: on(eds2.extended_dynamic_state2),
        extended_dynamic_state2_logic_op: on(eds2.extended_dynamic_state2_logic_op),
        eds3: eds3_bits,
        vertex_input_dynamic_state: on(vid.vertex_input_dynamic_state),
        dynamic_rendering_unused_attachments: on(unused.dynamic_rendering_unused_attachments),
        graphics_pipeline_library: has_gpl,
        shader_object: on(object.shader_object),
        depth_clip_enable: clip_ok,
        depth_bias_control: bias_ok,
        // `depthBiasExact` is a bit of the same struct, and means nothing
        // without the extension's own feature.
        depth_bias_exact: bias_ok && on(bias.depth_bias_exact),
        pipeline_creation_cache_control: on(cache.pipeline_creation_cache_control),
        gpl_fast_linking: has_gpl && on(gpl_props.graphics_pipeline_library_fast_linking),
        gpl_independent_interpolation_decoration: has_gpl
            && on(gpl_props.graphics_pipeline_library_independent_interpolation_decoration),
        dynamic_primitive_topology_unrestricted: has_eds3
            && on(eds3_props.dynamic_primitive_topology_unrestricted),
    }
}

impl Offered {
    /// The device extensions to enable: one per group that came back whole.
    pub(super) fn extensions(&self) -> Vec<&'static CStr> {
        let mut names = Vec::new();
        let mut add = |on: bool, name: &'static CStr| {
            if on {
                names.push(name);
            }
        };
        add(
            self.extended_dynamic_state,
            vk::EXT_EXTENDED_DYNAMIC_STATE_NAME,
        );
        add(
            self.extended_dynamic_state2 || self.extended_dynamic_state2_logic_op,
            vk::EXT_EXTENDED_DYNAMIC_STATE2_NAME,
        );
        add(self.eds3.count() > 0, vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME);
        add(
            self.vertex_input_dynamic_state,
            vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME,
        );
        add(
            self.dynamic_rendering_unused_attachments,
            vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME,
        );
        add(
            self.graphics_pipeline_library,
            vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME,
        );
        add(
            self.graphics_pipeline_library,
            vk::KHR_PIPELINE_LIBRARY_NAME,
        );
        add(self.shader_object, vk::EXT_SHADER_OBJECT_NAME);
        add(self.depth_clip_enable, vk::EXT_DEPTH_CLIP_ENABLE_NAME);
        add(self.depth_bias_control, vk::EXT_DEPTH_BIAS_CONTROL_NAME);
        names
    }
}

/// The enabling structs, owned in one place so the `p_next` pointers into them
/// stay valid for as long as this value is neither moved nor dropped.
#[derive(Default)]
pub(super) struct Chain {
    eds: vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'static>,
    eds2: vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'static>,
    eds3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static>,
    vid: vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT<'static>,
    unused: vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT<'static>,
    gpl: vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'static>,
    object: vk::PhysicalDeviceShaderObjectFeaturesEXT<'static>,
    clip: vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'static>,
    bias: vk::PhysicalDeviceDepthBiasControlFeaturesEXT<'static>,
    cache: vk::PhysicalDevicePipelineCreationCacheControlFeatures<'static>,
}

impl Chain {
    /// Puts the offered groups on `tail` and returns the new head. `self` must
    /// stay where it is (a local of the caller) until `vkCreateDevice` returns.
    pub(super) fn link(&mut self, o: &Offered, mut tail: *mut c_void) -> *mut c_void {
        macro_rules! link {
            ($on:expr, $node:ident) => {
                if $on {
                    self.$node.p_next = tail;
                    tail = std::ptr::from_mut(&mut self.$node).cast::<c_void>();
                }
            };
        }
        let e = &o.eds3;
        self.eds.extended_dynamic_state = vk::Bool32::from(o.extended_dynamic_state);
        self.eds2.extended_dynamic_state2 = vk::Bool32::from(o.extended_dynamic_state2);
        self.eds2.extended_dynamic_state2_logic_op =
            vk::Bool32::from(o.extended_dynamic_state2_logic_op);
        self.eds3 = self
            .eds3
            .extended_dynamic_state3_depth_clamp_enable(e.depth_clamp_enable)
            .extended_dynamic_state3_polygon_mode(e.polygon_mode)
            .extended_dynamic_state3_rasterization_samples(e.rasterization_samples)
            .extended_dynamic_state3_sample_mask(e.sample_mask)
            .extended_dynamic_state3_alpha_to_coverage_enable(e.alpha_to_coverage_enable)
            .extended_dynamic_state3_logic_op_enable(e.logic_op_enable)
            .extended_dynamic_state3_color_blend_enable(e.color_blend_enable)
            .extended_dynamic_state3_color_blend_equation(e.color_blend_equation)
            .extended_dynamic_state3_color_write_mask(e.color_write_mask)
            .extended_dynamic_state3_depth_clip_enable(e.depth_clip_enable);
        self.vid.vertex_input_dynamic_state = vk::Bool32::from(o.vertex_input_dynamic_state);
        self.unused.dynamic_rendering_unused_attachments =
            vk::Bool32::from(o.dynamic_rendering_unused_attachments);
        self.gpl.graphics_pipeline_library = vk::Bool32::from(o.graphics_pipeline_library);
        self.object.shader_object = vk::Bool32::from(o.shader_object);
        self.clip.depth_clip_enable = vk::Bool32::from(o.depth_clip_enable);
        self.bias.depth_bias_control = vk::Bool32::from(o.depth_bias_control);
        self.bias.depth_bias_exact = vk::Bool32::from(o.depth_bias_exact);
        self.cache.pipeline_creation_cache_control =
            vk::Bool32::from(o.pipeline_creation_cache_control);
        link!(o.extended_dynamic_state, eds);
        link!(
            o.extended_dynamic_state2 || o.extended_dynamic_state2_logic_op,
            eds2
        );
        link!(e.count() > 0, eds3);
        link!(o.vertex_input_dynamic_state, vid);
        link!(o.dynamic_rendering_unused_attachments, unused);
        link!(o.graphics_pipeline_library, gpl);
        link!(o.shader_object, object);
        link!(o.depth_clip_enable, clip);
        link!(o.depth_bias_control, bias);
        link!(o.pipeline_creation_cache_control, cache);
        tail
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_offered_enables_nothing() {
        let none = Offered::default();
        assert!(none.extensions().is_empty());
        let mut chain = Chain::default();
        assert!(chain.link(&none, std::ptr::null_mut()).is_null());
    }

    #[test]
    fn a_group_that_came_back_is_named_and_chained() {
        let some = Offered {
            extended_dynamic_state: true,
            graphics_pipeline_library: true,
            eds3: Eds3 {
                polygon_mode: true,
                ..Eds3::default()
            },
            ..Offered::default()
        };
        let names = some.extensions();
        assert!(names.contains(&vk::EXT_EXTENDED_DYNAMIC_STATE_NAME));
        assert!(names.contains(&vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME));
        // GPL is two extensions: the library one needs `VK_KHR_pipeline_library`.
        assert!(names.contains(&vk::KHR_PIPELINE_LIBRARY_NAME));
        assert!(!names.contains(&vk::EXT_SHADER_OBJECT_NAME));
        let mut chain = Chain::default();
        let head = chain.link(&some, std::ptr::null_mut());
        assert!(!head.is_null());
        assert_eq!(chain.eds3.extended_dynamic_state3_polygon_mode, vk::TRUE);
        assert_eq!(
            chain.eds3.extended_dynamic_state3_color_blend_enable,
            vk::FALSE
        );
    }

    #[test]
    fn all_ten_bits_are_all() {
        assert!(!Eds3::default().all());
        assert_eq!(Eds3::ALL.count(), 10);
        assert!(Eds3::ALL.all());
    }
}
