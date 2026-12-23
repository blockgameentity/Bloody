//! What a detile kernel outside this crate needs to do what [`Layout::detile`]
//! does for one subresource (the `victory-blood` port).

use super::{Dimension, Layout, Swizzle};

/// One subresource's geometry. `blood/kernels/detile.blood` reads this layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkInput {
    pub slice_size: u64,
    pub mip_offset: u64,
    /// 0 linear, 1 pattern tables, 2 XOR masks.
    pub kind: u32,
    pub element_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub first: u32,
    pub slab: u32,
    pub pitch: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub block_log2: u32,
    pub tail_x: u32,
    pub tail_y: u32,
    /// Elements per copy run of an XOR mode, else 1.
    pub xor_run: u32,
}

impl Layout {
    /// The geometry of mip `mip` of array slice `slice` and its XOR masks
    /// (x, y, z for each address bit in turn). `None` where `detile` fails.
    pub fn walk_input(&self, mip: u32, slice: u32) -> Option<(WalkInput, [u32; 48])> {
        let m = self.mips.get(mip as usize)?;
        let volume = self.desc.dimension == Dimension::Tex3d;
        if slice >= self.slices || (volume && slice != 0) || !self.addressable() {
            return None;
        }
        let mut masks = [0; 48];
        if let Some(pattern) = self.xor {
            for (out, &mask) in masks.iter_mut().zip(pattern.iter().flatten()) {
                *out = u32::from(mask);
            }
        }
        let input = WalkInput {
            slice_size: self.slice_size,
            mip_offset: m.offset,
            kind: match self.xor {
                Some(_) => 2,
                None if self.desc.swizzle == Swizzle::LINEAR => 0,
                None => 1,
            },
            element_bytes: self.desc.element_bytes,
            width: m.width,
            height: m.height,
            depth: m.depth,
            first: slice,
            slab: if self.thick { self.block[2] } else { 1 },
            pitch: m.pitch,
            block_w: self.block[0],
            block_h: self.block[1],
            block_log2: self.alignment.trailing_zeros(),
            tail_x: m.tail.map_or(0, |t| t.x),
            tail_y: m.tail.map_or(0, |t| t.y),
            xor_run: self.xor.map_or(1, |pattern| self.xor_run(pattern)),
        };
        Some((input, masks))
    }
}
