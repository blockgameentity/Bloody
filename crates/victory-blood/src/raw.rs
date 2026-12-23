//! `blood/kernels/raw.blood` in Rust: one bounds check a row, then raw copies.
use crate::tuned::{runs, xor_offset};
use victory_formats::texture::Layout;

/// # Safety
/// `src + (column ^ flip)` is readable and `out` writable for `N` bytes a column.
unsafe fn row_of<const N: usize>(src: *const u8, out: *mut u8, columns: &[u64], flip: u64) {
    for (i, &column) in columns.iter().enumerate() {
        // SAFETY: the caller's.
        unsafe {
            let chunk = src.add((column ^ flip) as usize).cast::<[u8; N]>().read();
            out.add(i * N).cast::<[u8; N]>().write(chunk);
        }
    }
}

/// [`Layout::detile`] on this thread. False where the chunks are not one size or a row does not
/// fit its slice.
pub fn detile(
    layout: &Layout,
    src: &[u8],
    mip: u32,
    slice: u32,
    dst: &mut [u8],
    row_pitch: usize,
    depth_pitch: usize,
) -> bool {
    let Some((g, masks)) = layout.walk_input(mip, slice) else {
        return false;
    };
    let [px, py, pz] = layout.pattern_tables();
    if g.kind == 0 {
        return false;
    }
    let runs = runs(&g, &masks, px);
    let size = runs[0].1;
    if runs.iter().any(|r| r.1 != size) {
        return false;
    }
    let copy = match size {
        4 => row_of::<4>,
        8 => row_of::<8>,
        16 => row_of::<16>,
        32 => row_of::<32>,
        64 => row_of::<64>,
        _ => return false,
    };
    let columns: Vec<u64> = runs.iter().map(|r| r.0).collect();
    // No column reaches past this, whatever the row flips inside a block.
    let mut furthest = columns.iter().copied().max().unwrap_or(0);
    if g.kind == 2 {
        furthest |= (1 << g.block_log2) - size as u64;
    }
    let blocks = u64::from(g.pitch / g.block_w);
    for z in 0..g.depth {
        let zs = g.first + z;
        let base = u64::from(zs / g.slab) * g.slice_size + g.mip_offset;
        for y in 0..g.height {
            let row = z as usize * depth_pitch + y as usize * row_pitch;
            let ys = y + g.tail_y;
            let mut from = base + ((u64::from(ys / g.block_h) * blocks) << g.block_log2);
            let mut flip = 0;
            if g.kind == 2 {
                flip = xor_offset(&masks, g.block_log2, 0, ys, zs);
            } else {
                from += u64::from(py[(ys % g.block_h) as usize] | pz[(zs % g.slab) as usize]);
            }
            if from + furthest + size as u64 > src.len() as u64 || row + columns.len() * size > dst.len() {
                return false;
            }
            // SAFETY: the furthest column's chunk and the whole row were just checked.
            unsafe { copy(src.as_ptr().add(from as usize), dst.as_mut_ptr().add(row), &columns, flip) };
        }
    }
    true
}
