//! `CopyTextureRegion`, texture to texture: one subresource rectangle of one
//! title image into another, outside a rendering pass.
//!
//! The title copies between formats of one texel-block size (a compute pass
//! writes `R32G32B32A32_UINT` blocks, the copy lands them in a BC7 texture):
//! `vkCmdCopyImage` allows that, with the extent in the *source's* texels.
//! Both images are put in `GENERAL` around the copy and left there, which is
//! the layout a title image is sampled in here ([`crate::target_layout`]).

use ash::vk;

use crate::command::{Barrier, CommandBuffer};

/// One rectangle of one subresource, to another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageRegion {
    pub from: vk::Image,
    pub to: vk::Image,
    pub from_format: vk::Format,
    pub to_format: vk::Format,
    /// `(mip, array layer)` of each side.
    pub from_sub: (u32, u32),
    pub to_sub: (u32, u32),
    /// Texel offsets, in each image's own texels.
    pub from_offset: (u32, u32),
    pub to_offset: (u32, u32),
    /// The size copied, in the source's texels.
    pub extent: (u32, u32),
}

/// The `vkCmdCopyImage` region this states.
pub fn region(r: &ImageRegion) -> vk::ImageCopy {
    let layers = |format: vk::Format, (mip, layer): (u32, u32)| vk::ImageSubresourceLayers {
        aspect_mask: crate::format::aspect(format),
        mip_level: mip,
        base_array_layer: layer,
        layer_count: 1,
    };
    let offset = |(x, y): (u32, u32)| vk::Offset3D {
        x: x as i32,
        y: y as i32,
        z: 0,
    };
    vk::ImageCopy::default()
        .src_subresource(layers(r.from_format, r.from_sub))
        .src_offset(offset(r.from_offset))
        .dst_subresource(layers(r.to_format, r.to_sub))
        .dst_offset(offset(r.to_offset))
        .extent(vk::Extent3D {
            width: r.extent.0,
            height: r.extent.1,
            depth: 1,
        })
}

/// Records the copy. A pass must not be open (the stream closes it first).
///
/// The source is taken as written by whatever wrote it last (a compute pass
/// or a pass that ended): its layout is left as it was, and a never-recorded
/// one is treated as `GENERAL` rather than `UNDEFINED`, which would discard
/// it. The destination's first copy moves it out of `UNDEFINED`; later ones
/// (the next mip) find it in `GENERAL` and keep it.
pub fn record(commands: &CommandBuffer<'_>, r: &ImageRegion) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    if commands.pass_is_open() {
        return;
    }
    let (src_was, src_writer) = crate::target_layout::state_of(r.from);
    let (dst_was, dst_writer) = crate::target_layout::state_of(r.to);
    let (src_stage, src_access) = if src_was == L::UNDEFINED {
        // Never-tracked image treated as GENERAL may have been written by compute or prior pass.
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else {
        src_writer.src_scope()
    };
    let (dst_stage, dst_src_access) = dst_writer.src_scope();
    let src_from = if src_was == L::UNDEFINED {
        L::GENERAL
    } else {
        src_was
    };
    let before = [
        Barrier::Image {
            image: r.from,
            aspect: crate::format::aspect(r.from_format),
            from: src_from,
            to: L::GENERAL,
            src: src_stage,
            dst: S::ALL_TRANSFER,
            src_access,
            dst_access: A::TRANSFER_READ,
        },
        Barrier::Image {
            image: r.to,
            aspect: crate::format::aspect(r.to_format),
            from: dst_was,
            to: L::GENERAL,
            src: dst_stage,
            dst: S::ALL_TRANSFER,
            src_access: dst_src_access,
            dst_access: A::TRANSFER_WRITE,
        },
    ];
    commands.barrier(&before);
    commands.copy_image_regions(r.from, r.to, &[region(r)]);
    crate::target_layout::set_writer(
        r.to,
        L::GENERAL,
        crate::target_layout::TargetWriter::TRANSFER,
    );
    let to_aspect = crate::format::aspect(r.to_format);
    let attach_access = if to_aspect.contains(vk::ImageAspectFlags::COLOR) {
        A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE
    } else {
        A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE
    };
    let after = Barrier::Image {
        image: r.to,
        aspect: to_aspect,
        from: L::GENERAL,
        to: L::GENERAL,
        src: S::ALL_TRANSFER,
        dst: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::SHADER_READ
            | A::SHADER_WRITE
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | attach_access,
    };
    commands.barrier(&[after]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn the_region_names_both_subresources_and_the_sources_extent() {
        let r = ImageRegion {
            from: vk::Image::from_raw(1),
            to: vk::Image::from_raw(2),
            from_format: vk::Format::R32G32B32A32_UINT,
            to_format: vk::Format::BC7_UNORM_BLOCK,
            from_sub: (2, 0),
            to_sub: (3, 1),
            from_offset: (4, 8),
            to_offset: (16, 32),
            extent: (64, 32),
        };
        let c = region(&r);
        assert_eq!(
            (c.src_subresource.mip_level, c.dst_subresource.mip_level),
            (2, 3)
        );
        assert_eq!(c.dst_subresource.base_array_layer, 1);
        assert_eq!((c.src_offset.x, c.src_offset.y), (4, 8));
        assert_eq!((c.dst_offset.x, c.dst_offset.y), (16, 32));
        assert_eq!(
            (c.extent.width, c.extent.height, c.extent.depth),
            (64, 32, 1)
        );
        assert_eq!(c.dst_subresource.aspect_mask, vk::ImageAspectFlags::COLOR);
    }
}
