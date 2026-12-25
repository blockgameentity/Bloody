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

/// The texel-block extents `((width, height) of the source, of the destination)` when
/// `vkCmdCopyImage` may copy between the two raw `VkFormat`s: both colour and the same
/// texel-block size in bytes (`R32G32B32A32_UINT` and `BC7`, `R16G16B16A16_UINT` and `BC1`:
/// "size-compatible" formats). `None` otherwise: a copy between colour formats of different
/// block sizes is invalid, which [`crate::format::copy_image_formats_compatible`] does not check.
pub fn size_compatible(from: i32, to: i32) -> Option<((u32, u32), (u32, u32))> {
    let (a, b) = (vk::Format::from_raw(from), vk::Format::from_raw(to));
    let colour = vk::ImageAspectFlags::COLOR;
    if crate::format::aspect(a) != colour || crate::format::aspect(b) != colour {
        return None;
    }
    let (ax, ay, a_bytes) = crate::footprint::block_size(a)?;
    let (bx, by, b_bytes) = crate::footprint::block_size(b)?;
    (a_bytes == b_bytes).then_some(((ax, ay), (bx, by)))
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
    let to_aspect = crate::format::aspect(r.to_format);
    let attach_access = if to_aspect.contains(vk::ImageAspectFlags::COLOR) {
        A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE
    } else {
        A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE
    };
    let dst_stages = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | S::ALL_TRANSFER
        | if commands
            .backend_device()
            .extensions
            .ray_tracing
            .ray_tracing_pipeline
        {
            S::RAY_TRACING_SHADER_KHR
        } else {
            S::NONE
        };
    if r.from == r.to {
        commands.barrier(&[Barrier::Image {
            image: r.from,
            aspect: crate::format::aspect(r.from_format) | to_aspect,
            from: src_from,
            to: L::GENERAL,
            src: src_stage | dst_stage,
            dst: S::COPY,
            src_access: src_access | dst_src_access,
            dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE,
        }]);
        commands.copy_image_regions(r.from, r.to, &[region(r)]);
        crate::target_layout::set_writer(r.to, L::GENERAL, crate::target_layout::TargetWriter::TRANSFER);
        commands.barrier(&[Barrier::Image {
            image: r.to,
            aspect: to_aspect,
            from: L::GENERAL,
            to: L::GENERAL,
            src: S::COPY,
            dst: dst_stages,
            src_access: A::TRANSFER_WRITE,
            dst_access: A::SHADER_READ
                | A::SHADER_WRITE
                | A::TRANSFER_READ
                | A::TRANSFER_WRITE
                | attach_access,
        }]);
        return;
    }
    let before = [
        Barrier::Image {
            image: r.from,
            aspect: crate::format::aspect(r.from_format),
            from: src_from,
            to: L::GENERAL,
            src: src_stage,
            dst: S::COPY,
            src_access,
            dst_access: A::TRANSFER_READ,
        },
        Barrier::Image {
            image: r.to,
            aspect: to_aspect,
            from: dst_was,
            to: L::GENERAL,
            src: dst_stage,
            dst: S::COPY,
            src_access: dst_src_access,
            dst_access: A::TRANSFER_WRITE,
        },
    ];
    commands.barrier(&before);
    commands.copy_image_regions(r.from, r.to, &[region(r)]);
    crate::target_layout::set_writer(r.to, L::GENERAL, crate::target_layout::TargetWriter::TRANSFER);
    let after = Barrier::Image {
        image: r.to,
        aspect: to_aspect,
        from: L::GENERAL,
        to: L::GENERAL,
        src: S::COPY,
        dst: dst_stages,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::SHADER_READ
            | A::SHADER_WRITE
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | attach_access,
    };
    // The source is read by the copy and the title's next work may write it
    // again (the compressor's scratch texture takes the next texture right
    // after): that write must not start before the read ends (write after read).
    // It goes back to the layout it is tracked in.
    let source_after = Barrier::Image {
        image: r.from,
        aspect: crate::format::aspect(r.from_format),
        from: L::GENERAL,
        to: src_from,
        src: S::COPY,
        dst: dst_stages,
        src_access: A::NONE,
        dst_access: A::NONE,
    };
    commands.barrier(&[after, source_after]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn size_compatible_pairs_formats_of_one_block_size() {
        let f = |v: vk::Format| v.as_raw();
        // The title's compressor: 16-byte blocks as RGBA32 texels, 8-byte ones as RGBA16.
        assert_eq!(
            size_compatible(f(vk::Format::R32G32B32A32_UINT), f(vk::Format::BC7_UNORM_BLOCK)),
            Some(((1, 1), (4, 4)))
        );
        assert_eq!(
            size_compatible(f(vk::Format::R16G16B16A16_UINT), f(vk::Format::BC1_RGBA_UNORM_BLOCK)),
            Some(((1, 1), (4, 4)))
        );
        assert_eq!(
            size_compatible(f(vk::Format::BC7_SRGB_BLOCK), f(vk::Format::R32G32B32A32_UINT)),
            Some(((4, 4), (1, 1)))
        );
        // Different block sizes, and depth, are refused.
        let refused = [
            (vk::Format::R32G32B32A32_UINT, vk::Format::BC1_RGBA_UNORM_BLOCK),
            (vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16B16A16_UINT),
            (vk::Format::D32_SFLOAT, vk::Format::R32_UINT),
        ];
        for (a, b) in refused {
            assert_eq!(size_compatible(f(a), f(b)), None, "{a:?} -> {b:?}");
        }
        assert!(size_compatible(f(vk::Format::R8G8B8A8_UNORM), f(vk::Format::R32_UINT)).is_some());
    }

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
