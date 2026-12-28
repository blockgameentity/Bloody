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

#[cold]
fn init_blood_pack_rows(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = victory_blood::detile_swizzle::supported()
        && std::env::var_os("VICTORY_BLOOD_DETILE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

#[inline]
fn blood_pack_rows_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_blood_pack_rows(&ON),
    }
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
    if blood_pack_rows_enabled()
        && victory_blood::detile_swizzle::pack_rows(&src[first..src_end], &mut dst[..size], rows, row, src_pitch, pitch)
    {
        return Some(());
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
#[path = "plan_tests.rs"]
mod tests;
