//! Which rows of a mapped texture's image to write from a copy of its memory ([`super::refresh_mapped`]).
//! No device here: the arithmetic is unit-tested.
//!
//! The console pads a linear row to 256 bytes and stores the smallest mip first; an upload takes packed rows.

use std::borrow::Cow;

use victory_formats::texture::Swizzle;
use victory_vulkan::image::Description;
use victory_vulkan::upload::byte_size;

use crate::resource::ResourceDesc;

/// Rows of one level to write.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Write<'a> {
    /// `(x, y, width, height)` in texels.
    pub(super) rect: (u32, u32, u32, u32),
    /// The whole level, packed.
    pub(super) rows: Cow<'a, [u8]>,
}

/// Where a level's rows lie in the memory.
struct Place {
    start: usize,
    row: usize,
    pitch: usize,
    rows: usize,
}

impl Place {
    fn end(&self) -> usize {
        self.start + self.pitch * (self.rows - 1) + self.row
    }

    fn packed<'a>(&self, memory: &'a [u8]) -> Cow<'a, [u8]> {
        let level = &memory[self.start..self.end()];
        if self.pitch == self.row {
            return Cow::Borrowed(level);
        }
        Cow::Owned(level.chunks(self.pitch).flat_map(|r| &r[..self.row]).copied().collect())
    }
}

/// The level of `d`'s image in memory described by `desc`; `None` when the two do not fit.
fn place(desc: &ResourceDesc, d: &Description) -> Option<Place> {
    let row = usize::try_from(byte_size(d.format, d.width, 1)?).ok().filter(|&r| r > 0)?;
    let rows = byte_size(d.format, d.width, d.height)? as usize / row;
    let Some(texture) = crate::resource::texture_layout(desc) else {
        return Some(Place { start: 0, row, pitch: row, rows });
    };
    let [plane] = texture.planes.as_slice() else { return None };
    let element = plane.layout.desc.element_bytes as usize;
    let m = plane.layout.mips.first()?;
    let fits = plane.layout.desc.swizzle == Swizzle::LINEAR
        && m.width as usize * element == row
        && m.height as usize == rows
        && m.pitch >= m.width;
    fits.then_some(Place { start: m.offset as usize, row, pitch: m.pitch as usize * element, rows })
}

/// What to write of `memory` when its bytes `changed.0..=changed.1` are new (`None`: all are), or
/// `None` when the image cannot take it.
pub(super) fn write<'a>(
    desc: &ResourceDesc,
    d: &Description,
    memory: &'a [u8],
    changed: Option<(usize, usize)>,
) -> Option<Write<'a>> {
    if !d.is_2d() {
        return None;
    }
    let p = place(desc, d).filter(|p| p.rows > 0 && p.end() <= memory.len())?;
    let (first, last) = changed.unwrap_or((p.start, p.end() - 1));
    if first < p.start || last >= p.start + p.pitch * p.rows {
        return None;
    }
    // In rows of blocks, then in texels: a compressed row is 4 texels high.
    let block = d.height.div_ceil(p.rows as u32).max(1);
    let (top, bottom) = (((first - p.start) / p.pitch) as u32, ((last - p.start) / p.pitch) as u32 + 1);
    let y = top * block;
    let rect = (0, y, d.width, ((bottom - top) * block).min(d.height - y));
    Some(Write { rect, rows: p.packed(memory) })
}

#[cfg(test)]
#[path = "mapped_rows_tests.rs"]
mod tests;
