use super::*;
use ash::vk::Handle;

/// The read back's region names the subresource, the rectangle and the
/// buffer's row length in texels, and has no image height (tight).
#[test]
fn the_read_back_region_states_the_rows() {
    let r = ImageToBuffer {
        image: vk::Image::from_raw(1),
        format: vk::Format::R32G32B32A32_SFLOAT,
        sub: (2, 1),
        offset: (3, 4),
        extent: (5, 1),
        buffer: vk::Buffer::from_raw(2),
        buffer_offset: 512,
        row_length: 16,
        grid: (0, 0),
        depth: 1,
        stencil: false,
    };
    let c = region(&r);
    assert_eq!(
        (
            c.image_subresource.mip_level,
            c.image_subresource.base_array_layer
        ),
        (2, 1)
    );
    assert_eq!((c.image_offset.x, c.image_offset.y), (3, 4));
    assert_eq!(
        (
            c.image_extent.width,
            c.image_extent.height,
            c.image_extent.depth
        ),
        (5, 1, 1)
    );
    assert_eq!(
        (c.buffer_offset, c.buffer_row_length, c.buffer_image_height),
        (512, 16, 0)
    );
}

/// A read back behind an unknown history leaves only the transfer to wait
/// for; a known writer is never forgotten, nor is the copy's own read.
#[test]
fn a_read_back_narrows_only_an_unknown_writer() {
    use vk::{ImageLayout as L, PipelineStageFlags2 as S};
    for (was, writer) in [(L::UNDEFINED, TargetWriter::NONE), (L::GENERAL, TargetWriter::ALL)] {
        let next = writer_after_read_back(was, writer);
        assert_eq!(next, TargetWriter::TRANSFER);
        assert_eq!(next.src_scope().0, S::ALL_TRANSFER, "chains on the read back's barrier");
    }
    for known in [TargetWriter::COLOR, TargetWriter::DEPTH_STENCIL, TargetWriter::COMPUTE, TargetWriter::GRAPHICS_SHADER] {
        let next = writer_after_read_back(L::GENERAL, known);
        assert!(next.contains(known) && next.contains(TargetWriter::TRANSFER), "{known:?}");
    }
}

/// A pitch in bytes becomes a row length in texels: 256 bytes of RGBA8
/// is 64 texels, 256 bytes of BC7 blocks is 16 blocks of 4 texels, and
/// a pitch that is not whole blocks, or narrower than the row, is none.
#[test]
fn a_pitch_in_bytes_is_a_row_length_in_texels() {
    assert_eq!(row_length(256, 4, 1, 40), Some(64));
    assert_eq!(row_length(256, 16, 4, 60), Some(64));
    assert_eq!(row_length(250, 4, 1, 10), None, "not whole texels");
    assert_eq!(row_length(256, 4, 1, 65), None, "narrower than the row");
    assert_eq!(row_length(256, 0, 1, 1), None);
}
