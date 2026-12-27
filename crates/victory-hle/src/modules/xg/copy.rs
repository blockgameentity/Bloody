//! The computer's copies into (slot 0x40) and out of (0x48) a subresource.
//!
//! Blood's `tile_fast` / `detile_fast` do them where they are faster (`VICTORY_BLOOD_XG_TILE=0` =
//! `victory_formats` alone); what they do not serve goes to `Layout::tile` / `Layout::detile`,
//! which also name the error.
use std::sync::LazyLock;

use victory_formats::texture::{Error, Layout};

use super::{Computer, E_INVALIDARG, E_NOTIMPL, HRESULT, S_OK, This, computer};

static BLOOD: LazyLock<bool> = LazyLock::new(|| {
    std::env::var_os("VICTORY_BLOOD_XG_TILE").is_none_or(|v| v != "0") && victory_blood::root_scan::supported()
});

/// The largest copy out Blood's one thread does: `Layout::detile` splits large ones over rayon,
/// and by the medians of `benches/tile_fast.rs` (`BENCH_DETILE=1`) Blood leads up to 2 MiB, not at 4.
/// `Layout::tile` never splits, so copies in have no such limit.
const DETILE_ONE_THREAD: usize = 2 << 20;

fn tile(blood: bool, a: &CopyArgs, tiled: &mut [u8], linear: &[u8], row: usize, depth: usize) -> Result<(), Error> {
    if blood && victory_blood::tile_fast(a.layout, tiled, a.mip, a.slice, linear, row, depth) {
        return Ok(());
    }
    a.layout.tile(tiled, a.mip, a.slice, linear, row, depth)
}

fn detile(blood: bool, a: &CopyArgs, tiled: &[u8], linear: &mut [u8], row: usize, depth: usize) -> Result<(), Error> {
    if blood
        && linear.len() <= DETILE_ONE_THREAD
        // `detile_fast` takes rows that overlap, which `Layout::detile` refuses.
        && victory_blood::tile_fast::pitches_fit(a.layout, a.mip, linear.len(), row, depth)
        && victory_blood::detile_fast(a.layout, tiled, a.mip, a.slice, linear, row, depth)
    {
        return Ok(());
    }
    a.layout.detile(tiled, a.mip, a.slice, linear, row, depth)
}

/// The plane, its mip and array slice for a subresource index, and the
/// tiled bytes and the linear bytes the copy touches.
struct CopyArgs<'a> {
    layout: &'a Layout,
    mip: u32,
    slice: u32,
    tiled: usize,
    linear: usize,
}

fn copy_args(
    c: &Computer,
    plane: u32,
    subresource: u32,
    row: u32,
    depth: u32,
) -> Option<CopyArgs<'_>> {
    let p = c.texture.planes.get(plane as usize)?;
    let l = &p.layout;
    let (mip, slice) = (subresource % c.mips, subresource / c.mips);
    let m = l.mips.get(mip as usize)?;
    let bytes = m.width as usize * l.desc.element_bytes as usize;
    let depths = l.subresource_depth(mip) as usize;
    let linear = (depths - 1) * depth as usize + (m.height as usize - 1) * row as usize + bytes;
    Some(CopyArgs {
        layout: l,
        mip,
        slice,
        tiled: (p.offset + l.size) as usize,
        linear,
    })
}

fn result(r: Result<(), Error>) -> HRESULT {
    match r {
        Ok(()) => S_OK,
        Err(Error::Unsupported) => E_NOTIMPL,
        Err(_) => E_INVALIDARG,
    }
}

/// `(tiled base, plane, subresource, linear, row pitch, depth pitch)`.
pub(super) extern "win64" fn copy_into(
    this: This,
    tiled: *mut u8,
    plane: u32,
    subresource: u32,
    linear: *const u8,
    row: u32,
    depth: u32,
) -> HRESULT {
    let c = computer(this);
    let Some(a) = copy_args(c, plane, subresource, row, depth) else {
        return E_INVALIDARG;
    };
    if tiled.is_null() || linear.is_null() {
        return E_INVALIDARG;
    }
    let offset = c.texture.planes[plane as usize].offset as usize;
    // SAFETY: the title's memory holds the whole texture and its rows.
    let (tiled, linear) = unsafe {
        (
            std::slice::from_raw_parts_mut(tiled.add(offset), a.tiled - offset),
            std::slice::from_raw_parts(linear, a.linear),
        )
    };
    let r = tile(*BLOOD, &a, tiled, linear, row as usize, depth as usize);
    if r.is_err() {
        tracing::warn!(?r, desc = ?c.desc, subresource, "copy into a texture failed");
    }
    result(r)
}

/// `(linear, plane, subresource, sample, tiled base, row pitch, depth
/// pitch)`.
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn copy_from(
    this: This,
    linear: *mut u8,
    plane: u32,
    subresource: u32,
    _sample: u32,
    tiled: *const u8,
    row: u32,
    depth: u32,
) -> HRESULT {
    let c = computer(this);
    let Some(a) = copy_args(c, plane, subresource, row, depth) else {
        return E_INVALIDARG;
    };
    if tiled.is_null() || linear.is_null() {
        return E_INVALIDARG;
    }
    let offset = c.texture.planes[plane as usize].offset as usize;
    // SAFETY: the title's memory holds the whole texture and its rows.
    let (tiled, linear) = unsafe {
        (
            std::slice::from_raw_parts(tiled.add(offset), a.tiled - offset),
            std::slice::from_raw_parts_mut(linear, a.linear),
        )
    };
    let r = detile(*BLOOD, &a, tiled, linear, row as usize, depth as usize);
    if r.is_err() {
        tracing::warn!(?r, desc = ?c.desc, subresource, "copy out of a texture failed");
    }
    result(r)
}

#[cfg(test)]
mod tests {
    use victory_formats::texture::{Desc, Dimension, PipeConfig, Swizzle};

    use super::*;

    /// Both ways give the same bytes and the same answer, for good and for bad pitches.
    #[test]
    fn blood_and_rust_copies_agree() {
        for (swizzle, side) in
            [(Swizzle::LINEAR, 256), (Swizzle::SW_4KB_S, 300), (Swizzle::SW_64KB_D, 1024), (Swizzle::SW_64KB_R_X, 300)]
        {
            for (dimension, d) in [(Dimension::Tex2d, 1), (Dimension::Tex3d, 5)] {
                let desc = Desc { dimension, width: side, height: side, depth: d, mips: 5, element_bytes: 4, block: 1, samples: 1, swizzle };
                let Ok(mut layout) = Layout::new(&desc) else { continue };
                layout.configure_xor(PipeConfig::Pipes32Packers8);
                for (mip, m) in layout.mips.iter().enumerate() {
                    let bytes = m.width as usize * 4;
                    let plane = bytes * m.height as usize;
                    let a = CopyArgs { layout: &layout, mip: mip as u32, slice: 0, tiled: layout.size as usize, linear: 0 };
                    for (row, depth) in [(bytes, plane), (bytes + 12, plane + 12 * m.height as usize), (bytes - 1, plane), (0, 0), (bytes, plane - 1)] {
                        let len = depth * (m.depth as usize - 1) + row * (m.height as usize - 1) + bytes;
                        let rows: Vec<u8> = (0..len).map(|i| (i ^ (i >> 8) ^ mip) as u8).collect();
                        let [on, off] = [true, false].map(|blood| {
                            let mut tiled = vec![0u8; a.tiled];
                            let into = tile(blood, &a, &mut tiled, &rows, row, depth);
                            let mut back = vec![0u8; len];
                            let from = detile(blood, &a, &tiled, &mut back, row, depth);
                            (into, from, tiled, back)
                        });
                        assert!(on == off, "{swizzle:?} {dimension:?} mip {mip} row {row} depth {depth}");
                        assert_eq!(on.0.is_ok(), row >= bytes && (m.depth == 1 || depth >= row * (m.height as usize - 1) + bytes));
                    }
                }
            }
        }
    }
}
