//! Making a capture's objects on a device, for a replay: images, views and
//! pipelines from their records. Kept here so the crate that drives a replay
//! needs no `ash`.

use ash::vk::{self, Handle};

use super::model::{ImageRec, PipelineRec, ViewRec};
use crate::device::Device;
use crate::image::{Description, Image, ImageView};
use crate::pipeline::{Graphics, Layout, Pipeline, Stage};

/// The record's name for an image's dimensionality.
pub fn kind_of(d: &Description) -> &'static str {
    match d.image_type {
        vk::ImageType::TYPE_1D => "1d",
        vk::ImageType::TYPE_3D => "3d",
        _ => "2d",
    }
}

/// The image a record describes.
pub fn image(device: &Device, rec: &ImageRec) -> Result<Image, String> {
    let (image_type, depth) = match rec.kind.as_str() {
        "1d" => (vk::ImageType::TYPE_1D, 1),
        "3d" => (vk::ImageType::TYPE_3D, rec.depth.max(1)),
        _ => (vk::ImageType::TYPE_2D, 1),
    };
    Image::new(
        device,
        Description {
            image_type,
            format: vk::Format::from_raw(rec.format),
            width: rec.width,
            height: if image_type == vk::ImageType::TYPE_1D { 1 } else { rec.height },
            depth,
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
        "depth-twin-array" | "depth-twin-slice" | "depth-twin-attachment" => {
            let d = image.description();
            let array = rec.role == "depth-twin-array";
            if !d.is_2d() || d.mip_levels() != 1 || rec.layers == 0
                || rec.base_layer.saturating_add(rec.layers) > d.array_layers()
                || (!array && rec.layers != 1)
            {
                return Err(format!("invalid depth twin range for view {:#x}", rec.handle));
            }
            crate::target_layout::widen_barriers(image.handle(), 1, d.array_layers());
            if rec.role == "depth-twin-attachment" {
                return ImageView::of_subresource(device, image, 0, rec.base_layer, false);
            }
            let range = image.whole().base_array_layer(rec.base_layer).layer_count(rec.layers);
            let ty = if array { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
            ImageView::shaped(device, image, ty, range, vk::Format::from_raw(rec.format), Default::default(), None)
        }
        "whole" => ImageView::new(device, image, image.aspects()),
        "depth" => ImageView::depth_only(device, image),
        "stencil" => ImageView::stencil_only(device, image),
        // Every mip and layer, read as the view's own format (a depth twin's `R16_UINT` read view of its `R16_UNORM` image).
        "cast" => ImageView::with_range(device, image, image.whole(), vk::Format::from_raw(rec.format)),
        // A range the capture does not know (`validate` already called the
        // capture not replayable): the whole image in the view's format, so an
        // `--allow-incomplete` replay runs with this view approximated.
        "other" => {
            tracing::warn!(view = format_args!("{:#x}", rec.handle), "view of unknown range rebuilt as the whole image");
            ImageView::with_range(device, image, image.whole(), vk::Format::from_raw(rec.format))
        }
        other => {
            // "first:<mip>:<plane>": a streamed texture's view starting at its first resident mip.
            let mut parts = other.strip_prefix("first:").map(|r| r.split(':'));
            let mip = parts.as_mut().and_then(|p| p.next()).and_then(|m| m.parse::<u32>().ok());
            let plane = parts.as_mut().and_then(|p| p.next()).unwrap_or("Default");
            let (Some(mip), d) = (mip, image.description()) else {
                return Err(format!("view {:#x}: role {other:?} cannot be rebuilt", rec.handle));
            };
            if mip >= d.mips {
                return Err(format!("view {:#x}: first mip {mip} of an image with {} mips", rec.handle, d.mips));
            }
            if crate::format::has_depth_and_stencil(d.format) {
                if plane == "Stencil" {
                    ImageView::stencil_from_mip(device, image, mip)
                } else {
                    ImageView::depth_from_mip(device, image, mip)
                }
            } else {
                let range = image.whole().base_mip_level(mip).level_count(d.mips - mip);
                ImageView::with_range(device, image, range, d.format)
            }
        }
    }
}

/// Fills every level of `image` with zeros and leaves it in a layout a shader
/// may read (`general`: `GENERAL`, else `SHADER_READ_ONLY_OPTIMAL`).
pub fn zero_fill(device: &Device, image: &Image, general: bool) -> Result<(), String> {
    if !super::restore::plain(image) {
        return super::restore::upload(device, image, None);
    }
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
/// `cache` is the pipeline cache to create it against (`None`: no cache).
pub fn pipeline(
    device: &Device,
    layout: &Layout,
    rec: &PipelineRec,
    spirv: &[Vec<u8>],
    color: &[i32],
    depth: Option<i32>,
    cache: Option<&crate::cache::Cache>,
) -> Result<Pipeline, String> {
    let cache = cache.map_or(vk::PipelineCache::null(), crate::cache::Cache::handle);
    let modules: Vec<_> = rec
        .stages
        .iter()
        .zip(spirv)
        .map(|(s, code)| Ok((stage_flags(&s.stage)?, device.shader_module(code)?)))
        .collect::<Result<_, String>>()?;
    if rec.compute {
        let (_, module) = modules.first().ok_or("a compute pipeline with no stage")?;
        return Pipeline::compute(device, layout, module, cache);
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
        cache,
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
    if !super::restore::plain(image) {
        return super::restore::upload(device, image, Some(bytes));
    }
    let (levels, _) = super::readback::layout_of(image);
    let total = super::levels::packed_bytes(&levels);
    if total != bytes.len() as u64 {
        return Err(format!("{} bytes of contents for an image that holds {total}", bytes.len()));
    }
    let mut at = 0usize;
    let mut parts = Vec::new();
    for l in levels {
        parts.push(((l.mip, l.layer), &bytes[at..at + l.bytes as usize]));
        at += l.bytes as usize;
    }
    crate::upload::upload_levels_with_layout(device, image, &parts, general)
}

/// Whether `layout` (raw) is `GENERAL`.
pub fn is_general(layout: i32) -> bool {
    vk::ImageLayout::from_raw(layout) == vk::ImageLayout::GENERAL
}
