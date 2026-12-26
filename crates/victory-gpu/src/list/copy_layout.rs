//! Where the rows of a buffer-to-texture copy go in a texture's console memory.
//!
//! No device and no title memory here: [`plan`] turns the call's arguments into a [`Region`] of one subresource, in
//! elements (a texel, or a block of a compressed format), and a [`Source`] of pitched rows; [`write`] puts packed rows
//! where [`Layout::offset`] says each element lies, the same function family the detiler reads them back with.

use victory_formats::texture::{Dimension, Layout, Swizzle};

/// Part of one subresource, in elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Region {
    pub(super) mip: u32,
    pub(super) x: u32,
    pub(super) y: u32,
    /// The array layer, or the first depth slice of a 3D texture.
    pub(super) z: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
}

impl Region {
    /// Whether it is all of its mip (of one layer).
    pub(super) fn whole(&self, layout: &Layout) -> bool {
        let is_3d = layout.desc.dimension == Dimension::Tex3d;
        layout.mips.get(self.mip as usize).is_some_and(|m| {
            (self.x, self.y) == (0, 0)
                && (self.width, self.height, self.depth) == (m.width, m.height, m.depth)
                && (!is_3d || self.z == 0)
        })
    }
}

/// The rows of a [`Region`] in the buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Source {
    /// From the start of the footprint to the first element.
    pub(super) start: u64,
    pub(super) row_bytes: u64,
    pub(super) pitch: u64,
    pub(super) slice_pitch: u64,
    pub(super) rows: u64,
    pub(super) slices: u64,
}

impl Source {
    /// Bytes from the first element to the end of the last.
    pub(super) fn span(&self) -> u64 {
        (self.slices - 1) * self.slice_pitch + (self.rows - 1) * self.pitch + self.row_bytes
    }
}

/// What copying `source_box` (texels; all of it without one) of the footprint `(format, width, height, depth, row
/// pitch)` to `at` of subresource `index` moves, or why it cannot be laid out.
pub(super) fn plan(
    layout: &Layout,
    index: u32,
    at: (u32, u32, u32),
    (format, width, height, depth, pitch): (u32, u32, u32, u32, u32),
    source_box: Option<&[u32; 6]>,
) -> Result<(Region, Source), &'static str> {
    if !layout.addressable() || layout.desc.samples != 1 {
        return Err("a swizzle mode with no addressing");
    }
    let is_3d = layout.desc.dimension == Dimension::Tex3d;
    let (mip, layer) = (index % layout.mips.len() as u32, index / layout.mips.len() as u32);
    if layer >= if is_3d { 1 } else { layout.slices } {
        return Err("a destination subresource out of range");
    }
    let m = &layout.mips[mip as usize];
    let (element, block) = crate::resource::element(format).ok_or("a format with no size")?;
    if (element, block) != (u64::from(layout.desc.element_bytes), u64::from(layout.desc.block)) {
        return Err("a footprint of another element size than the texture");
    }
    let block = block as u32;
    let depth = depth.max(1);
    let [left, top, front, right, bottom, back] = source_box.copied().unwrap_or([0, 0, 0, width, height, depth]);
    if right <= left || bottom <= top || back <= front || right > width || bottom > height || back > depth {
        return Err("an empty or outside source box");
    }
    if [at.0, at.1, left, top].iter().any(|v| !v.is_multiple_of(block)) {
        return Err("a corner inside a compressed block");
    }
    let region = Region {
        mip,
        x: at.0 / block,
        y: at.1 / block,
        z: if is_3d { at.2 } else { layer },
        width: (right - left).div_ceil(block),
        height: (bottom - top).div_ceil(block),
        depth: back - front,
    };
    let inside = |at: u32, len: u32, size: u32| at.checked_add(len).is_some_and(|end| end <= size);
    let first_slice = if is_3d { at.2 } else { 0 };
    if (!is_3d && at.2 != 0)
        || !inside(region.x, region.width, m.width)
        || !inside(region.y, region.height, m.height)
        || !inside(first_slice, region.depth, m.depth)
    {
        return Err("the rectangle is outside the destination");
    }
    let (pitch, row_bytes) = (u64::from(pitch), u64::from(region.width) * element);
    if pitch < row_bytes && (region.height > 1 || region.depth > 1) {
        return Err("a row pitch shorter than a row");
    }
    let slice_pitch = pitch * u64::from(height.div_ceil(block));
    let source = Source {
        start: u64::from(front) * slice_pitch + u64::from(top / block) * pitch + u64::from(left / block) * element,
        row_bytes,
        pitch,
        slice_pitch,
        rows: u64::from(region.height),
        slices: u64::from(region.depth),
    };
    Ok((region, source))
}

/// Writes `rows` (packed: `r.width` elements a row, `r.height` rows a slice) into `memory`, the texture from its start
/// to at least [`Layout::bytes_from`] of the mip.
pub(super) fn write(layout: &Layout, memory: &mut [u8], r: &Region, rows: &[u8]) -> Result<(), &'static str> {
    const REFUSED: &str = "the destination layout refused the walk";
    let n = layout.desc.element_bytes as usize;
    let row = r.width as usize * n;
    let offset = |x: u32, y: u32, z: u32| layout.offset(r.mip, x, y, z).map(|o| o as usize).map_err(|_| REFUSED);
    let first = offset(r.x, r.y, r.z)?;
    let linear = layout.desc.swizzle == Swizzle::LINEAR;
    // Without a pipe XOR an address is a part of the row plus a part of the column: one table serves every row.
    let columns: Option<Vec<isize>> = (!linear && !layout.desc.swizzle.xor())
        .then(|| (r.x..r.x + r.width).map(|x| offset(x, r.y, r.z).map(|at| at as isize - first as isize)).collect())
        .transpose()?;
    let mut rows = rows.chunks_exact(row);
    for z in r.z..r.z + r.depth {
        for y in r.y..r.y + r.height {
            let from = rows.next().ok_or("fewer rows than the rectangle has")?;
            let at = offset(r.x, y, z)?;
            if linear {
                memory.get_mut(at..at + row).ok_or(REFUSED)?.copy_from_slice(from);
                continue;
            }
            for (i, element) in from.chunks_exact(n).enumerate() {
                let to = match &columns {
                    Some(c) => at.wrapping_add_signed(c[i]),
                    None => offset(r.x + i as u32, y, z)?,
                };
                memory.get_mut(to..to + n).ok_or(REFUSED)?.copy_from_slice(element);
            }
        }
    }
    Ok(())
}

/// Whether the texture's memory starts with mip 0 of layer 0 as packed rows.
pub(super) fn starts_packed(layout: &Layout) -> bool {
    let m = &layout.mips[0];
    layout.desc.swizzle == Swizzle::LINEAR && (m.offset, m.pitch) == (0, m.width)
}

#[cfg(test)]
#[path = "copy_layout_tests.rs"]
mod tests;
