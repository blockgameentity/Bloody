//! Making a capture's objects on a device, for a replay: images, views and
//! pipelines from their records. Kept here so the crate that drives a replay
//! needs no `ash`.

use ash::vk::{self, Handle};

use super::model::{ImageRec, PipelineRec, ViewRec};
use crate::device::Device;
use crate::image::{Description, Image, ImageView};
use crate::pipeline::{Graphics, Layout, Pipeline, Stage};

/// The image a record describes (2D; the capture holds no 3D targets).
pub fn image(device: &Device, rec: &ImageRec) -> Result<Image, String> {
    Image::new(
        device,
        Description {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::from_raw(rec.format),
            width: rec.width,
            height: rec.height,
            depth: 1,
            mips: rec.mips.max(1),
            layers: rec.layers.max(1),
            usage: vk::ImageUsageFlags::from_raw(rec.usage) | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            prefers_dedicated: false,
            block_view_compatible: false,
            mutable_format: true,
        },
    )
}

/// The view a record describes, of `image`.
pub fn view(device: &Device, image: &Image, rec: &ViewRec) -> Result<ImageView, String> {
    match rec.role.as_str() {
        "whole" => ImageView::new(device, image, image.aspects()),
        "depth" => ImageView::depth_only(device, image),
        "stencil" => ImageView::stencil_only(device, image),
        other => Err(format!("view {:#x}: role {other:?} cannot be rebuilt", rec.handle)),
    }
}

/// Fills every level of `image` with zeros and leaves it in a layout a shader
/// may read (`general`: `GENERAL`, else `SHADER_READ_ONLY_OPTIMAL`).
pub fn zero_fill(device: &Device, image: &Image, general: bool) -> Result<(), String> {
    let d = image.description();
    let mut levels = Vec::new();
    for mip in 0..d.mips {
        let w = (d.width >> mip).max(1);
        let h = (d.height >> mip).max(1);
        let bytes = crate::upload::level_bytes(d.format, d.width, d.height, mip)
            .ok_or_else(|| format!("{:?}: no byte size for {w}x{h}", d.format))?;
        for layer in 0..d.layers {
            levels.push(((mip, layer), vec![0u8; bytes as usize]));
        }
    }
    let refs: Vec<_> = levels.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    crate::upload::upload_levels_with_layout(device, image, &refs, general)
}

fn stage_flags(name: &str) -> Result<vk::ShaderStageFlags, String> {
    Ok(match name {
        "vertex" => vk::ShaderStageFlags::VERTEX,
        "pixel" => vk::ShaderStageFlags::FRAGMENT,
        "geometry" | "rect" => vk::ShaderStageFlags::GEOMETRY,
        "mesh" => vk::ShaderStageFlags::MESH_EXT,
        "compute" => vk::ShaderStageFlags::COMPUTE,
        other => return Err(format!("stage {other:?} is not one a replay can make")),
    })
}

/// A pipeline from its record and the SPIR-V of each stage (same order as
/// `rec.stages`), for these attachment formats (raw `VkFormat` numbers).
pub fn pipeline(
    device: &Device,
    layout: &Layout,
    rec: &PipelineRec,
    spirv: &[Vec<u8>],
    color: &[i32],
    depth: Option<i32>,
) -> Result<Pipeline, String> {
    let modules: Vec<_> = rec
        .stages
        .iter()
        .zip(spirv)
        .map(|(s, code)| Ok((stage_flags(&s.stage)?, device.shader_module(code)?)))
        .collect::<Result<_, String>>()?;
    if rec.compute {
        let (_, module) = modules.first().ok_or("a compute pipeline with no stage")?;
        return Pipeline::compute(device, layout, module, vk::PipelineCache::null());
    }
    let stages: Vec<Stage<'_>> = modules.iter().map(|(stage, module)| Stage { stage: *stage, module }).collect();
    let color: Vec<_> = color.iter().map(|f| vk::Format::from_raw(*f)).collect();
    Pipeline::graphics(
        device,
        layout,
        &stages,
        &color,
        depth.map(vk::Format::from_raw),
        Graphics::default(),
        vk::PipelineCache::null(),
    )
}

/// The raw number of a handle, for a caller that has no `ash`.
pub fn raw_of<H: Handle>(h: H) -> u64 {
    h.as_raw()
}

/// The attachment formats of each pass: `(colour formats, depth format)` for the
/// pass a graphics `BindPipeline` belongs to. A bind before its pass opens (the
/// console binds first) belongs to the next pass; one with no pass after it has none.
pub fn bind_formats(sub: &[super::cmd::CmdRec]) -> Vec<Option<(Vec<i32>, Option<i32>)>> {
    use super::cmd::CmdRec;
    let mut out = vec![None; sub.len()];
    let mut current: Option<(Vec<i32>, Option<i32>)> = None;
    let mut pending: Vec<usize> = Vec::new();
    for (i, c) in sub.iter().enumerate() {
        match c {
            CmdRec::BeginTarget { color, depth, .. } => {
                let f = (color.iter().map(|a| a.2).collect::<Vec<_>>(), depth.map(|a| a.2));
                for p in pending.drain(..) {
                    out[p] = Some(f.clone());
                }
                current = Some(f);
            }
            CmdRec::EndRendering => current = None,
            CmdRec::BindPipeline { compute: false, pipeline, .. } if *pipeline != 0 => match &current {
                Some(f) => out[i] = Some(f.clone()),
                None => pending.push(i),
            },
            _ => {}
        }
    }
    out
}

/// Puts `bytes` (levels concatenated mip-major, as `readback::read_images`
/// answers) into `image`, which ends in `GENERAL` when `general`, else
/// `SHADER_READ_ONLY_OPTIMAL`.
pub fn upload_contents(device: &Device, image: &Image, bytes: &[u8], general: bool) -> Result<(), String> {
    let (levels, _) = super::readback::layout_of(image);
    let total: u64 = levels.iter().map(|l| l.3).sum();
    if total != bytes.len() as u64 {
        return Err(format!("{} bytes of contents for an image that holds {total}", bytes.len()));
    }
    let mut at = 0usize;
    let mut parts = Vec::new();
    for (mip, layer, _, n) in levels {
        parts.push(((mip, layer), &bytes[at..at + n as usize]));
        at += n as usize;
    }
    crate::upload::upload_levels_with_layout(device, image, &parts, general)
}

/// Whether `layout` (raw) is `GENERAL`.
pub fn is_general(layout: i32) -> bool {
    vk::ImageLayout::from_raw(layout) == vk::ImageLayout::GENERAL
}
