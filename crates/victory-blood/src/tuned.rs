//! `blood/kernels/tuned.blood` in Rust, line for line: the pair measures the
//! languages, not the algorithm.

use victory_formats::texture::{Layout, WalkInput};

pub(crate) fn xor_offset(masks: &[u32; 48], bits: u32, x: u32, y: u32, z: u32) -> u64 {
    let mut out = 0;
    for (i, m) in masks.as_chunks::<3>().0[..bits as usize].iter().enumerate() {
        let parity = (x & m[0]) ^ (y & m[1]) ^ (z & m[2]);
        out |= u64::from(parity.count_ones() & 1) << i;
    }
    out
}

fn row_of<const N: usize>(src: &[u8], out: &mut [u8], columns: &[u64], from: u64, flip: u64) {
    for (out, &column) in out.as_chunks_mut::<N>().0.iter_mut().zip(columns) {
        let at = (from + (column ^ flip)) as usize;
        out.copy_from_slice(&src[at..at + N]);
    }
}

/// `(column, bytes)` of each copy run of a row.
pub(crate) fn runs(g: &WalkInput, masks: &[u32; 48], px: &[u32]) -> Vec<(u64, usize)> {
    let n = g.element_bytes as usize;
    let mut out: Vec<(u64, usize)> = Vec::new();
    let mut x = 0;
    while x < g.width {
        let xs = x + g.tail_x;
        let block = u64::from(xs / g.block_w) << g.block_log2;
        if g.kind == 2 {
            let len = if xs.is_multiple_of(g.xor_run) && x + g.xor_run <= g.width { g.xor_run } else { 1 };
            out.push((block | xor_offset(masks, g.block_log2, xs, 0, 0), len as usize * n));
            x += len;
        } else {
            let at = block + u64::from(px[(xs % g.block_w) as usize]);
            match out.last_mut() {
                Some((start, len)) if *start + *len as u64 == at => *len += n,
                _ => out.push((at, n)),
            }
            x += 1;
        }
    }
    out
}

/// [`Layout::detile`] on this thread with fixed-size copies in both table
/// modes. False where it does not apply (nothing is written).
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
    let (size, last) = (runs[0].1, runs[runs.len() - 1].1);
    if last > size || runs[..runs.len() - 1].iter().any(|r| r.1 != size) {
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
    let body = if last == size { columns.len() } else { columns.len() - 1 };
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
            let end = row + body * size;
            copy(src, &mut dst[row..end], &columns[..body], from, flip);
            if let Some(&column) = columns.get(body) {
                let at = (from + (column ^ flip)) as usize;
                dst[end..end + last].copy_from_slice(&src[at..at + last]);
            }
        }
    }
    true
}
