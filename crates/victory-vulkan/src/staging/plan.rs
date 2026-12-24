//! What one staged copy looks like in the staging buffer: pure arithmetic, no
//! device, so the rules are tested where a wrong block count cannot fault a
//! card.
//!
//! A `vkCmdCopyBufferToImage` reads rows of texel blocks from a buffer.
//! Three things decide where those bytes go and how the copy names them:
//!
//! * **The offset.** It must be a multiple of the format's block size
//!   (`VUID-vkCmdCopyBufferToImage-dstImage-07975` family) and of 4, and the
//!   device recommends `optimalBufferCopyOffsetAlignment`; [`buffer_align`]
//!   takes the least common multiple of the three.
//! * **The rows.** `bufferRowLength` is in *texels*, a multiple of the block
//!   width, and `0` means tightly packed. A device that asks for
//!   `optimalBufferCopyRowPitchAlignment` > 1 gets rows padded to it
//!   ([`Plan::pitch`]); everything else gets tight rows and one `memcpy`.
//! * **The rectangle.** A compressed image is copied in whole blocks, so a
//!   rectangle that starts or ends inside a block is widened to the block
//!   edges ([`plan`]); the extra texels come from the same title memory, so
//!   they are what the memory holds.

use ash::vk;

/// What the device recommends for buffer-to-image copies
/// (`VkPhysicalDeviceLimits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// `optimalBufferCopyOffsetAlignment`.
    pub offset: u64,
    /// `optimalBufferCopyRowPitchAlignment`.
    pub row_pitch: u64,
}

impl Limits {
    /// The values of a device that has no preference.
    pub const NONE: Limits = Limits {
        offset: 1,
        row_pitch: 1,
    };
}

/// A rectangle of one mip level, in texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    /// The whole of a `width` x `height` level.
    pub fn whole(width: u32, height: u32) -> Rect {
        Rect {
            x: 0,
            y: 0,
            width,
            height,
        }
    }
}

/// Greatest common divisor.
fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Least common multiple; `0` and `1` act as "no requirement".
fn lcm(a: u64, b: u64) -> u64 {
    let (a, b) = (a.max(1), b.max(1));
    a / gcd(a, b) * b
}

/// The alignment of a copy's offset in the staging buffer for a format whose
/// block is `block_bytes` long: a multiple of the block, of 4 and of the
/// device's recommendation.
pub fn buffer_align(limits: Limits, block_bytes: u64) -> u64 {
    lcm(lcm(limits.offset, block_bytes), 4)
}

/// `value` rounded up to a multiple of `to`.
pub fn round_up(value: u64, to: u64) -> u64 {
    let to = to.max(1);
    value.div_ceil(to) * to
}

/// One copy's geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Rows of blocks copied (across all `depth` slices for 3D images).
    pub rows: u64,
    /// Depth slices copied (`1` for 1D/2D images; `(d.depth >> mip).max(1)` for 3D).
    pub depth: u32,
    /// Bytes of one row of blocks, packed (what the source holds).
    pub row_bytes: u64,
    /// Bytes between two rows in the staging buffer: `row_bytes`, or that
    /// rounded up to the device's row pitch recommendation.
    pub pitch: u64,
    /// Bytes the staging range needs: the last row is not padded.
    pub size: u64,
    /// `bufferRowLength` for the copy, in texels; `0` = tight.
    pub row_length: u32,
    /// Where the rectangle's first block is in a source mip stored as tight
    /// rows of the whole level.
    pub src_first: u64,
    /// Bytes between two rows in that source (a whole level's row).
    pub src_pitch: u64,
    /// The rectangle after widening to block edges, in texels.
    pub rect: Rect,
    /// The staging offset's alignment ([`buffer_align`]).
    pub align: u64,
}

impl Plan {
    /// Whether the source rows can be copied with one `memcpy` into the
    /// staging buffer: no padding on either side, and the rectangle starts at
    /// the first byte it reads.
    pub fn is_contiguous(&self) -> bool {
        self.pitch == self.row_bytes && (self.rows <= 1 || self.src_pitch == self.row_bytes)
    }
}

/// The plan for copying `rect` of a `level_width` x `level_height` level of
/// `format` out of a source that holds that level as tight rows of blocks.
///
/// `None` for a format with no block size, a rectangle that is empty or lies
/// outside the level.
pub fn plan(
    format: vk::Format,
    level_width: u32,
    level_height: u32,
    rect: Rect,
    limits: Limits,
) -> Option<Plan> {
    plan_3d(format, level_width, level_height, 1, rect, limits)
}

/// Like [`plan`], for a 3D mip level of `level_depth` tightly-packed depth
/// slices (`level_depth == 1` for 1D and 2D images).
pub fn plan_3d(
    format: vk::Format,
    level_width: u32,
    level_height: u32,
    level_depth: u32,
    rect: Rect,
    limits: Limits,
) -> Option<Plan> {
    let block = crate::footprint::block_size(format)?;
    plan_3d_with_block(block, level_width, level_height, level_depth, rect, limits)
}

/// Like [`plan_3d`], using a pre-fetched `(block_w, block_h, element_bytes)`.
pub(super) fn plan_3d_with_block(
    (bw, bh, element): (u32, u32, u64),
    level_width: u32,
    level_height: u32,
    level_depth: u32,
    rect: Rect,
    limits: Limits,
) -> Option<Plan> {
    let (bw, bh) = (u64::from(bw), u64::from(bh));
    if rect.width == 0 || rect.height == 0 || level_depth == 0 {
        return None;
    }
    let right = u64::from(rect.x) + u64::from(rect.width);
    let bottom = u64::from(rect.y) + u64::from(rect.height);
    if right > u64::from(level_width) || bottom > u64::from(level_height) {
        return None;
    }
    // Widen to block edges; the far edge may stop at the level's own edge
    // (a 5x5 BC1 level is 2x2 blocks and its extent is 5 texels).
    let x0 = u64::from(rect.x) / bw * bw;
    let y0 = u64::from(rect.y) / bh * bh;
    let x1 = round_up(right, bw).min(u64::from(level_width));
    let y1 = round_up(bottom, bh).min(u64::from(level_height));
    let blocks_x = (x1 - x0).div_ceil(bw);
    let rows_per_slice = (y1 - y0).div_ceil(bh);
    let rows = rows_per_slice.checked_mul(u64::from(level_depth))?;
    let row_bytes = blocks_x * element;
    let level_blocks_x = u64::from(level_width).div_ceil(bw);
    let src_pitch = level_blocks_x * element;
    let src_first = (y0 / bh) * src_pitch + (x0 / bw) * element;
    // Padded rows only when the device asks for it and the pitch is still a
    // whole number of blocks (Vulkan can name nothing else).
    let wanted = round_up(row_bytes, lcm(limits.row_pitch, element));
    let (pitch, row_length) = if rows > 1 && wanted != row_bytes {
        (wanted, u32::try_from(wanted / element * bw).ok()?)
    } else {
        (row_bytes, 0)
    };
    let size = pitch * (rows - 1) + row_bytes;
    Some(Plan {
        rows,
        depth: level_depth,
        row_bytes,
        pitch,
        size,
        row_length,
        src_first,
        src_pitch,
        rect: Rect {
            x: x0 as u32,
            y: y0 as u32,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        },
        align: buffer_align(limits, element),
    })
}

/// Copies the planned rows from `src` (a source level stored as tight rows,
/// `src_first` into it) into `dst` (`plan.size` bytes).
///
/// `None` when `src` is too short for the rows, `dst` too small, or the
/// source is not the level's size.
pub fn copy_rows(plan: &Plan, src: &[u8], dst: &mut [u8]) -> Option<()> {
    let size = usize::try_from(plan.size).ok()?;
    let first = usize::try_from(plan.src_first).ok()?;
    if dst.len() < size {
        return None;
    }
    if plan.is_contiguous() {
        victory_core::nt_copy::copy_non_temporal(
            &mut dst[..size],
            src.get(first..first.checked_add(size)?)?,
        );
        return Some(());
    }
    let rows = usize::try_from(plan.rows).ok()?;
    if rows == 0 {
        return Some(());
    }
    let row = usize::try_from(plan.row_bytes).ok()?;
    let pitch = usize::try_from(plan.pitch).ok()?;
    let src_pitch = usize::try_from(plan.src_pitch).ok()?;
    let last_row = rows - 1;
    let src_end = first.checked_add(last_row.checked_mul(src_pitch)?.checked_add(row)?)?;
    if src.len() < src_end {
        return None;
    }
    // `dst.len() >= size == last_row * pitch + row` was verified above, and
    // `src.len() >= src_end` guarantees every row slice is in bounds.
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    for r in 0..rows {
        // SAFETY: `r <= last_row`, so both spans lie inside `src` and `dst`,
        // and Rust aliasing rules guarantee `src` and `dst` do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src_ptr.add(first + r * src_pitch),
                dst_ptr.add(r * pitch),
                row,
            );
        }
    }
    Some(())
}

/// Copies the planned rows from a raw source pointer, for a caller whose
/// source is a snapshot it holds as a pointer (a title's mapped texture).
///
/// # Safety
///
/// `src` must be readable for `src_len` bytes.
pub unsafe fn copy_rows_raw(
    plan: &Plan,
    src: *const u8,
    src_len: usize,
    dst: &mut [u8],
) -> Option<()> {
    // SAFETY: the caller vouches for `src..src + src_len`.
    let src = unsafe { std::slice::from_raw_parts(src, src_len) };
    copy_rows(plan, src, dst)
}

/// The mip level `mip` of a `width` x `height` image: `(width, height)`.
pub fn level_extent(width: u32, height: u32, mip: u32) -> (u32, u32) {
    (
        (width >> mip.min(31)).max(1),
        (height >> mip.min(31)).max(1),
    )
}

/// The mip level `mip` of a `width` x `height` x `depth` image: `(width, height, depth)`.
pub fn level_extent_3d(width: u32, height: u32, depth: u32, mip: u32) -> (u32, u32, u32) {
    let m = mip.min(31);
    ((width >> m).max(1), (height >> m).max(1), (depth >> m).max(1))
}

/// The `VkBufferImageCopy` for a planned copy at `buffer_offset` into
/// `(mip, layer)` of an image of `format`.
pub fn region(
    plan: &Plan,
    buffer_offset: u64,
    format: vk::Format,
    (mip, layer): (u32, u32),
) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(buffer_offset)
        .buffer_row_length(plan.row_length)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: crate::format::aspect(format),
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: plan.rect.x as i32,
            y: plan.rect.y as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: plan.rect.width,
            height: plan.rect.height,
            depth: plan.depth,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BC7: vk::Format = vk::Format::BC7_UNORM_BLOCK;
    const BC1: vk::Format = vk::Format::BC1_RGBA_UNORM_BLOCK;
    const RGBA8: vk::Format = vk::Format::R8G8B8A8_UNORM;

    /// The offset alignment is the least common multiple of the block, 4 and
    /// the device's recommendation, also when the recommendation is not a
    /// power of two.
    #[test]
    fn the_offset_alignment_covers_block_four_and_the_device() {
        assert_eq!(buffer_align(Limits::NONE, 16), 16, "a BC7 block");
        assert_eq!(buffer_align(Limits::NONE, 8), 8, "a BC1 block");
        assert_eq!(
            buffer_align(Limits::NONE, 1),
            4,
            "R8: still a multiple of 4"
        );
        assert_eq!(
            buffer_align(
                Limits {
                    offset: 64,
                    row_pitch: 1
                },
                16
            ),
            64
        );
        assert_eq!(
            buffer_align(
                Limits {
                    offset: 4,
                    row_pitch: 1
                },
                16
            ),
            16
        );
        assert_eq!(
            buffer_align(
                Limits {
                    offset: 24,
                    row_pitch: 1
                },
                16
            ),
            48,
            "lcm(24, 16)"
        );
        assert_eq!(
            buffer_align(
                Limits {
                    offset: 0,
                    row_pitch: 0
                },
                2
            ),
            4,
            "zero is no requirement"
        );
    }

    /// A whole BC7 mip 0 is one tight copy of its blocks: 2048x2048 is 512x512
    /// blocks of 16 bytes, no padding, `bufferRowLength` 0.
    #[test]
    fn a_whole_bc7_level_is_one_contiguous_copy() {
        let p = plan(BC7, 2048, 2048, Rect::whole(2048, 2048), Limits::NONE).unwrap();
        assert_eq!((p.rows, p.row_bytes, p.pitch), (512, 512 * 16, 512 * 16));
        assert_eq!(p.size, 512 * 512 * 16);
        assert_eq!((p.row_length, p.src_first), (0, 0));
        assert!(p.is_contiguous());
        assert_eq!(p.rect, Rect::whole(2048, 2048));
    }

    /// Mips are their own sizes: mip 3 of 2048x2048 BC7 is 256x256 texels =
    /// 64x64 blocks; the 1x1 and 2x2 tail levels are one block each.
    #[test]
    fn mips_are_measured_at_their_own_size() {
        let (w, h) = level_extent(2048, 2048, 3);
        assert_eq!((w, h), (256, 256));
        assert_eq!(
            plan(BC7, w, h, Rect::whole(w, h), Limits::NONE)
                .unwrap()
                .size,
            64 * 64 * 16
        );
        for mip in [10, 11, 12] {
            let (w, h) = level_extent(2048, 2048, mip);
            assert_eq!(
                (w, h),
                (if mip == 10 { 2 } else { 1 }, if mip == 10 { 2 } else { 1 })
            );
            assert_eq!(
                plan(BC7, w, h, Rect::whole(w, h), Limits::NONE)
                    .unwrap()
                    .size,
                16,
                "one block"
            );
        }
        assert_eq!(
            level_extent(4096, 64, 7),
            (32, 1),
            "the short side stops at one texel"
        );
    }

    /// A level whose edge is not a multiple of four still copies whole blocks
    /// and keeps its own texel extent: 5x5 BC1 is 2x2 blocks.
    #[test]
    fn an_odd_edge_copies_a_whole_block_with_its_own_extent() {
        let p = plan(BC1, 5, 5, Rect::whole(5, 5), Limits::NONE).unwrap();
        assert_eq!((p.rows, p.row_bytes, p.size), (2, 16, 32));
        assert_eq!(
            (p.rect.width, p.rect.height),
            (5, 5),
            "Vulkan wants the edge, not 8"
        );
    }

    /// A rectangle inside a BC7 level starts at its block's byte and reads
    /// rows `src_pitch` apart: rows 8..16 of a 64-texel-wide level, columns
    /// 16..48.
    #[test]
    fn a_rectangle_is_found_by_block_row_and_column() {
        let r = Rect {
            x: 16,
            y: 8,
            width: 32,
            height: 8,
        };
        let p = plan(BC7, 64, 64, r, Limits::NONE).unwrap();
        assert_eq!((p.rows, p.row_bytes, p.src_pitch), (2, 8 * 16, 16 * 16));
        assert_eq!(
            p.src_first,
            2 * (16 * 16) + 4 * 16,
            "block row 2, block column 4"
        );
        assert!(
            !p.is_contiguous(),
            "a narrower rectangle skips bytes between its rows"
        );
        assert_eq!(p.rect, r);
    }

    /// A rectangle that starts or ends inside a block is widened to the
    /// block edges (never narrowed): x 5..9 is blocks 1..3 = texels 4..12.
    #[test]
    fn a_rectangle_inside_a_block_is_widened() {
        let p = plan(
            BC1,
            64,
            64,
            Rect {
                x: 5,
                y: 6,
                width: 4,
                height: 1,
            },
            Limits::NONE,
        )
        .unwrap();
        assert_eq!(
            p.rect,
            Rect {
                x: 4,
                y: 4,
                width: 8,
                height: 4
            }
        );
        assert_eq!((p.rows, p.row_bytes), (1, 2 * 8));
    }

    /// An uncompressed format is one texel per block; whole-width rows band
    /// (what a mapped glyph cache refresh sends) are contiguous from their
    /// first row.
    #[test]
    fn a_band_of_whole_rows_is_contiguous_from_its_first_row() {
        let p = plan(
            RGBA8,
            256,
            100,
            Rect {
                x: 0,
                y: 30,
                width: 256,
                height: 12,
            },
            Limits::NONE,
        )
        .unwrap();
        assert_eq!((p.rows, p.row_bytes, p.src_first), (12, 1024, 30 * 1024));
        assert!(p.is_contiguous());
        assert_eq!(p.size, 12 * 1024);
        let a8 = plan(
            vk::Format::A8_UNORM,
            2048,
            2048,
            Rect {
                x: 0,
                y: 7,
                width: 2048,
                height: 3,
            },
            Limits::NONE,
        )
        .unwrap();
        assert_eq!((a8.src_first, a8.size, a8.align), (7 * 2048, 3 * 2048, 4));
    }

    /// A device that wants 256-byte rows gets padded rows named in texels, the
    /// last row unpadded in `size`; one that does not gets tight rows.
    #[test]
    fn a_row_pitch_recommendation_pads_rows_in_whole_blocks() {
        let limits = Limits {
            offset: 1,
            row_pitch: 256,
        };
        let p = plan(RGBA8, 100, 10, Rect::whole(100, 10), limits).unwrap();
        assert_eq!(
            (p.row_bytes, p.pitch, p.row_length),
            (400, 512, 128),
            "128 texels of 4 bytes"
        );
        assert_eq!(p.size, 512 * 9 + 400);
        assert!(!p.is_contiguous());
        let bc7 = plan(
            BC7,
            100,
            100,
            Rect::whole(100, 100),
            Limits {
                offset: 1,
                row_pitch: 64,
            },
        )
        .unwrap();
        assert_eq!(
            (bc7.row_bytes, bc7.pitch, bc7.row_length),
            (25 * 16, 448, 28 * 4),
            "28 blocks of 16 bytes = 112 texels"
        );
        let one = plan(RGBA8, 100, 1, Rect::whole(100, 1), limits).unwrap();
        assert_eq!(
            (one.pitch, one.row_length, one.size),
            (400, 0, 400),
            "one row needs no padding"
        );
        let tight = plan(RGBA8, 128, 10, Rect::whole(128, 10), limits).unwrap();
        assert_eq!(
            (tight.pitch, tight.row_length),
            (512, 0),
            "already a multiple"
        );
    }

    /// Nothing outside the level, nothing empty, no unknown format.
    #[test]
    fn a_bad_rectangle_has_no_plan() {
        assert!(
            plan(
                BC7,
                64,
                64,
                Rect {
                    x: 60,
                    y: 0,
                    width: 8,
                    height: 4
                },
                Limits::NONE
            )
            .is_none()
        );
        assert!(
            plan(
                BC7,
                64,
                64,
                Rect {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 4
                },
                Limits::NONE
            )
            .is_none()
        );
        assert!(
            plan(
                vk::Format::UNDEFINED,
                64,
                64,
                Rect::whole(64, 64),
                Limits::NONE
            )
            .is_none()
        );
    }

    /// The copied bytes are the source's rows, tight or padded.
    #[test]
    fn rows_are_copied_from_the_source_into_the_planned_layout() {
        // 8x4 RGBA8: row r holds the byte r+1, 32 bytes a row.
        let src: Vec<u8> = (0..4u8)
            .flat_map(|r| std::iter::repeat_n(r + 1, 32))
            .collect();
        let whole = plan(RGBA8, 8, 4, Rect::whole(8, 4), Limits::NONE).unwrap();
        let mut dst = vec![0u8; whole.size as usize];
        copy_rows(&whole, &src, &mut dst).unwrap();
        assert_eq!(dst, src);
        // rows 1..3, columns 2..6: 16 bytes of each of rows 2 and 3.
        let part = plan(
            RGBA8,
            8,
            4,
            Rect {
                x: 2,
                y: 1,
                width: 4,
                height: 2,
            },
            Limits::NONE,
        )
        .unwrap();
        let mut dst = vec![0u8; part.size as usize];
        copy_rows(&part, &src, &mut dst).unwrap();
        assert_eq!(&dst[..16], &[2u8; 16]);
        assert_eq!(&dst[16..], &[3u8; 16]);
        // padded to 64-byte rows.
        let padded = plan(
            RGBA8,
            8,
            4,
            Rect::whole(8, 4),
            Limits {
                offset: 1,
                row_pitch: 64,
            },
        )
        .unwrap();
        let mut dst = vec![0xEEu8; padded.size as usize];
        copy_rows(&padded, &src, &mut dst).unwrap();
        assert_eq!(&dst[..32], &[1u8; 32]);
        assert_eq!(&dst[32..64], &[0xEEu8; 32], "the padding is not written");
        assert_eq!(&dst[64..96], &[2u8; 32]);
        assert_eq!(dst.len(), 64 * 3 + 32);
        // a source that is too short, a destination that is too small.
        assert!(copy_rows(&whole, &src[..100], &mut vec![0; 128]).is_none());
        assert!(copy_rows(&whole, &src, &mut vec![0; 8]).is_none());
    }

    /// The region names the subresource, the widened rectangle, the row
    /// length in texels and the staging offset.
    #[test]
    fn the_region_states_the_plan() {
        let p = plan(
            BC7,
            64,
            64,
            Rect {
                x: 16,
                y: 8,
                width: 32,
                height: 8,
            },
            Limits {
                offset: 1,
                row_pitch: 256,
            },
        )
        .unwrap();
        let r = region(&p, 4096, BC7, (3, 1));
        assert_eq!(
            (r.buffer_offset, r.buffer_row_length, r.buffer_image_height),
            (4096, p.row_length, 0)
        );
        assert_eq!(
            (
                r.image_subresource.mip_level,
                r.image_subresource.base_array_layer
            ),
            (3, 1)
        );
        assert_eq!((r.image_offset.x, r.image_offset.y), (16, 8));
        assert_eq!(
            (
                r.image_extent.width,
                r.image_extent.height,
                r.image_extent.depth
            ),
            (32, 8, 1)
        );
        assert_eq!(r.buffer_row_length % 4, 0, "a multiple of the block width");
    }

    /// 3D copy planning handles both tight and row-padded multi-slice volumes
    /// and emits `image_extent.depth == plan.depth` with `layer_count == 1`.
    #[test]
    fn plan_3d_handles_tight_and_padded_volumes() {
        assert_eq!(level_extent_3d(33, 33, 33, 0), (33, 33, 33));
        assert_eq!(level_extent_3d(33, 33, 33, 1), (16, 16, 16));
        assert_eq!(level_extent_3d(33, 33, 33, 5), (1, 1, 1));
        assert!(plan_3d(RGBA8, 4, 4, 0, Rect::whole(4, 4), Limits::NONE).is_none());

        // Tight 4x2x3 RGBA8 volume: 6 rows of 16 bytes = 96 bytes contiguous.
        let tight = plan_3d(RGBA8, 4, 2, 3, Rect::whole(4, 2), Limits::NONE).unwrap();
        assert_eq!((tight.depth, tight.rows, tight.size), (3, 6, 96));
        assert!(tight.is_contiguous());
        let reg = region(&tight, 256, RGBA8, (0, 0));
        assert_eq!(reg.image_extent, vk::Extent3D { width: 4, height: 2, depth: 3 });
        assert_eq!(reg.image_subresource.layer_count, 1);

        // Row-padded 4x2x3 RGBA8 volume (row_pitch = 64): 6 rows, stride 64, last row 16.
        let padded = plan_3d(
            RGBA8,
            4,
            2,
            3,
            Rect::whole(4, 2),
            Limits { offset: 1, row_pitch: 64 },
        )
        .unwrap();
        assert_eq!((padded.depth, padded.rows, padded.pitch, padded.row_length), (3, 6, 64, 16));
        assert_eq!(padded.size, 64 * 5 + 16);
        let src: Vec<u8> = (0..6u8).flat_map(|r| std::iter::repeat_n(r + 1, 16)).collect();
        let mut dst = vec![0xCCu8; padded.size as usize];
        copy_rows(&padded, &src, &mut dst).unwrap();
        for r in 0..6usize {
            assert_eq!(&dst[r * 64..r * 64 + 16], &[(r + 1) as u8; 16]);
        }
    }
}
