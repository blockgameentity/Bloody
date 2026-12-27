//! One shader part made into the pipeline store and dropped (`super::super::warm_parts`): the modules and create calls are
//! those of [`super::gather`], so a bind that needs the part finds it under the driver's own key.

use std::sync::Arc;

use victory_vulkan::device::Device;
use victory_vulkan::pipeline::Layout;

use super::super::{Shader, topology};
use super::{fragment_translation, parts, translation};

const NO_TRANSLATION: &str = "no translation";

pub(in crate::pipeline) fn vertex(device: &Device, layout: &Layout, vs: &Arc<Shader>, elements: &[(u32, u32, u32)], topo: u32) -> Result<(), String> {
    let t = translation(vs, elements).ok_or(NO_TRANSLATION)?;
    parts::pre_raster(device, layout, vs.hash(), &t, topology::of(topo).rects).map(drop)
}

pub(in crate::pipeline) fn mesh(device: &Device, layout: &Layout, ms: &Arc<Shader>) -> Result<(), String> {
    let t = translation(ms, &[]).ok_or(NO_TRANSLATION)?;
    parts::pre_raster_mesh(device, layout, ms.hash(), &t).map(drop)
}

pub(in crate::pipeline) fn pixel(device: &Device, layout: &Layout, ps: &Arc<Shader>, dual: bool) -> Result<(), String> {
    let t = fragment_translation(ps, dual).ok_or(NO_TRANSLATION)?;
    parts::fragment(device, layout, ps.hash(), &t).map(drop)
}
