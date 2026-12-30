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
    pub(super) mip: u32,
    pub(super) layer: u32,
    /// `(x, y, width, height)` in texels of the level.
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
        let mut out = vec![0u8; self.row * self.rows];
        super::super::detile::pack_rows(level, &mut out, self.rows, self.row, self.pitch, self.row);
        Cow::Owned(out)
    }
}

/// Mip `mip` of layer `layer` of `d`'s image in memory described by `desc`; `None` when the two do not fit.
fn place(desc: &ResourceDesc, d: &Description, mip: u32, layer: u32) -> Option<Place> {
    let (width, height) = extent(d, mip);
    let row = usize::try_from(byte_size(d.format, width, 1)?).ok().filter(|&r| r > 0)?;
    let rows = byte_size(d.format, width, height)? as usize / row;
    let Some(texture) = crate::resource::texture_layout(desc) else {
        return (mip == 0 && layer == 0).then_some(Place { start: 0, row, pitch: row, rows });
    };
    let [plane] = texture.planes.as_slice() else { return None };
    let element = plane.layout.desc.element_bytes as usize;
    let m = plane.layout.mips.get(mip as usize)?;
    let fits = plane.layout.desc.swizzle == Swizzle::LINEAR
        && m.width as usize * element == row
        && m.height as usize == rows
        && m.pitch >= m.width;
    let start = plane.layout.offset(mip, 0, 0, layer).ok()? as usize;
    fits.then_some(Place { start, row, pitch: m.pitch as usize * element, rows })
}

fn extent(d: &Description, mip: u32) -> (u32, u32) {
    ((d.width >> mip).max(1), (d.height >> mip).max(1))
}

/// What to write of `memory` when its bytes `changed.0..=changed.1` are new (`None`: all are): the
/// levels they reach, none when they are padding. `None` when the image cannot take it.
pub(super) fn writes<'a>(
    desc: &ResourceDesc,
    d: &Description,
    memory: &'a [u8],
    changed: Option<(usize, usize)>,
) -> Option<Vec<Write<'a>>> {
    if !d.is_2d() {
        return None;
    }
    let fitting = |mip, layer| place(desc, d, mip, layer).filter(|p| p.rows > 0 && p.end() <= memory.len());
    fitting(0, 0)?;
    let (first, last) = changed.unwrap_or((0, memory.len().checked_sub(1)?));
    let mut out = Vec::new();
    for layer in 0..d.array_layers() {
        for mip in 0..d.mip_levels() {
            let Some(p) = fitting(mip, layer) else { continue };
            if last < p.start || first >= p.end() {
                continue;
            }
            // In rows of blocks, then in texels: a compressed row is 4 texels high.
            let (width, height) = extent(d, mip);
            let block = block_height(d);
            let top = (first.max(p.start) - p.start) / p.pitch;
            let bottom = (last.min(p.end() - 1) - p.start) / p.pitch + 1;
            let y = top as u32 * block;
            let rect = (0, y, width, ((bottom - top) as u32 * block).min(height - y));
            out.push(Write { mip, layer, rect, rows: p.packed(memory) });
        }
    }
    Some(out)
}

/// Single-mip, single-layer 2D linear padded layout `(rows, row_bytes, pitch)` starting at offset 0.
pub(super) fn single_level_padded(desc: &ResourceDesc, mem_len: usize) -> Option<(usize, usize, usize)> {
    let texture = crate::resource::texture_layout(desc)?;
    let [plane] = texture.planes.as_slice() else { return None };
    let d = &plane.layout.desc;
    if d.dimension != victory_formats::texture::Dimension::Tex2d
        || d.depth != 1
        || d.swizzle != Swizzle::LINEAR
        || plane.layout.mips.len() != 1
    {
        return None;
    }
    let start = plane.layout.offset(0, 0, 0, 0).ok()? as usize;
    if start != 0 {
        return None;
    }
    let m = &plane.layout.mips[0];
    let elem = d.element_bytes as usize;
    let row_bytes = (m.width as usize).checked_mul(elem)?;
    let pitch = (m.pitch as usize).checked_mul(elem)?;
    let rows = m.height as usize;
    if rows == 0 || row_bytes == 0 || pitch <= row_bytes {
        return None;
    }
    let total = (rows - 1).checked_mul(pitch)?.checked_add(row_bytes)?;
    (total <= mem_len).then_some((rows, row_bytes, pitch))
}

/// Fast `mapped_diff_v2` compare+snapshot path (zero-alloc when unchanged, skips row padding
/// on single-level padded linear textures, fused single-pass snapshot on packed/multi-mip textures).
pub(super) fn compare_snapshot_v2(
    desc: &ResourceDesc,
    now: Cow<'_, [u8]>,
    then: &[u8],
) -> Option<(Vec<u8>, (usize, usize))> {
    let len = now.len().min(then.len());
    if let Some((rows, row_bytes, pitch)) = single_level_padded(desc, len) {
        let b = victory_blood::mapped_diff_v2::changed_rows_2d(now.as_ref(), then, rows, row_bytes, pitch)??;
        let span = (b.y_lo * pitch + b.x_lo, b.y_hi * pitch + b.x_hi);
        return Some((now.into_owned(), span));
    }
    match now {
        Cow::Owned(owned) => {
            let span = if victory_blood::mapped_diff_v3::enabled() {
                victory_blood::mapped_diff_v3::changed_span(&owned, then)?
            } else {
                victory_blood::mapped_diff_v2::changed_span(&owned, then)?
            };
            Some((owned, span))
        }
        Cow::Borrowed(raw) => victory_blood::mapped_diff_v2::changed_span_snapshot(raw, then),
    }
}

/// Safe Rust fallback for `changed_span` (used when both Blood diff kernels are disabled).
pub(super) fn changed_span_rust(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
    const BLOCK: usize = 4096;
    let len = now.len().min(then.len());
    let (now, then) = (&now[..len], &then[..len]);
    if now == then {
        return None;
    }
    let first_block = now.chunks(BLOCK).zip(then.chunks(BLOCK)).position(|(a, b)| a != b)?;
    let last_block = now.chunks(BLOCK).zip(then.chunks(BLOCK)).rposition(|(a, b)| a != b)?;
    let within = |block: usize| (block * BLOCK, ((block + 1) * BLOCK).min(len));
    let (lo, hi) = within(first_block);
    let first = lo + now[lo..hi].iter().zip(&then[lo..hi]).position(|(a, b)| a != b)?;
    let (lo, hi) = within(last_block);
    let last = lo + now[lo..hi].iter().zip(&then[lo..hi]).rposition(|(a, b)| a != b)?;
    Some((first, last))
}

/// Texels in the height of a block of the format.
fn block_height(d: &Description) -> u32 {
    victory_vulkan::footprint::block_size(d.format).map_or(1, |(_, h, _)| h)
}

#[cfg(test)]
#[path = "mapped_rows_tests.rs"]
mod tests;
