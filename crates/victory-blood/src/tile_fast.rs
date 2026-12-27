//! `blood/kernels/tile_fast.blood`: [`Layout::tile`] in Blood, on this thread.
use victory_formats::texture::{Layout, WalkInput};

unsafe extern "C" {
    /// Slices are a pointer and a length.
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_tile_fast(
        g: *const WalkInput,
        masks: *const u32,
        masks_len: usize,
        px: *const u32,
        px_len: usize,
        py: *const u32,
        py_len: usize,
        pz: *const u32,
        pz_len: usize,
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        cols: *mut u64,
        cols_len: usize,
        row_pitch: u64,
        depth_pitch: u64,
    ) -> i32;
}

/// Whether the pitches and the linear slice pass the checks of [`Layout::tile`] and
/// [`Layout::detile`]. The Blood kernels only check that nothing is read or written outside a
/// slice, so overlapping rows would pass there.
pub fn pitches_fit(layout: &Layout, mip: u32, linear_len: usize, row_pitch: usize, depth_pitch: usize) -> bool {
    let Some(m) = layout.mips.get(mip as usize) else {
        return false;
    };
    let bytes = m.width as usize * layout.desc.element_bytes as usize;
    let plane = (m.height as usize - 1).checked_mul(row_pitch).and_then(|n| n.checked_add(bytes));
    let need = plane.and_then(|p| (m.depth as usize - 1).checked_mul(depth_pitch)?.checked_add(p));
    row_pitch >= bytes
        && (m.depth == 1 || plane.is_some_and(|p| depth_pitch >= p))
        && need.is_some_and(|n| linear_len >= n)
}

/// [`Layout::tile`] by the zero-trap Blood kernel. False, with nothing written, where
/// [`Layout::tile`] fails or the row's copy runs are not one size of 4 to 64 bytes: ask
/// [`Layout::tile`] then.
pub fn tile_fast(
    layout: &Layout,
    tiled: &mut [u8],
    mip: u32,
    slice: u32,
    linear: &[u8],
    row_pitch: usize,
    depth_pitch: usize,
) -> bool {
    if (tiled.len() as u64) < layout.size || !pitches_fit(layout, mip, linear.len(), row_pitch, depth_pitch) {
        return false;
    }
    let Some((input, masks)) = layout.walk_input(mip, slice) else {
        return false;
    };
    let [px, py, pz] = layout.pattern_tables();
    let need_cols = input.width as usize + 1;
    crate::COLS_SCRATCH.with(|cell| {
        let mut cols = cell.borrow_mut();
        if cols.len() < need_cols {
            cols.resize(need_cols.max(512), 0);
        }
        // SAFETY: every pointer is a live slice with its own length, `tiled` and `cols` are
        // exclusive, and `WalkInput` is `repr(C)` with the fields of `Geometry`. Blood checks
        // each row against both slices before it copies.
        unsafe {
            victory_blood_tile_fast(
                &input,
                masks.as_ptr(),
                masks.len(),
                px.as_ptr(),
                px.len(),
                py.as_ptr(),
                py.len(),
                pz.as_ptr(),
                pz.len(),
                linear.as_ptr(),
                linear.len(),
                tiled.as_mut_ptr(),
                tiled.len(),
                cols.as_mut_ptr(),
                cols.len(),
                row_pitch as u64,
                depth_pitch as u64,
            ) == 1
        }
    })
}
