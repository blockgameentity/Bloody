//! Kernels written in [Blood](https://blood-lang.org), beside the Rust ones
//! they are measured against.

pub mod raw;
pub mod tuned;
pub mod win64;
pub mod view_memo;

use victory_formats::texture::{Layout, WalkInput};

unsafe extern "C" {
    /// `blood/kernels/detile.blood`. Slices are a pointer and a length.
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_detile(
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
        row_pitch: u64,
        depth_pitch: u64,
    ) -> i32;
    /// `blood/kernels/tuned.blood`. Slices are a pointer and a length.
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_detile_tuned(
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
        row_pitch: u64,
        depth_pitch: u64,
    ) -> i32;
    /// `blood/kernels/raw.blood`. Slices are a pointer and a length.
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_detile_raw(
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
        row_pitch: u64,
        depth_pitch: u64,
    ) -> i32;
}

/// [`Layout::detile`] on this thread, in Blood. False where the layout cannot
/// be detiled or a slice is too short (`dst` may then be partly written).
pub fn detile(
    layout: &Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    linear: &mut [u8],
    row_pitch: usize,
    depth_pitch: usize,
) -> bool {
    let Some((input, masks)) = layout.walk_input(mip, slice) else {
        return false;
    };
    let [px, py, pz] = layout.pattern_tables();
    // SAFETY: every pointer is a live slice with its own length, `linear` is
    // exclusive, and `WalkInput` is `repr(C)` with the fields of `Geometry`.
    // Blood checks its indices and returns 0 on a trap.
    unsafe {
        victory_blood_detile(
            &input,
            masks.as_ptr(),
            masks.len(),
            px.as_ptr(),
            px.len(),
            py.as_ptr(),
            py.len(),
            pz.as_ptr(),
            pz.len(),
            tiled.as_ptr(),
            tiled.len(),
            linear.as_mut_ptr(),
            linear.len(),
            row_pitch as u64,
            depth_pitch as u64,
        ) == 1
    }
}

/// [`Layout::detile`] on this thread, in Blood, with fixed-size copies. False where the layout cannot
/// be detiled or a slice is too short (`dst` may then be partly written).
pub fn detile_tuned(
    layout: &Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    linear: &mut [u8],
    row_pitch: usize,
    depth_pitch: usize,
) -> bool {
    let Some((input, masks)) = layout.walk_input(mip, slice) else {
        return false;
    };
    let [px, py, pz] = layout.pattern_tables();
    // SAFETY: every pointer is a live slice with its own length, `linear` is
    // exclusive, and `WalkInput` is `repr(C)` with the fields of `Geometry`.
    // Blood checks its indices and returns 0 on a trap.
    unsafe {
        victory_blood_detile_tuned(
            &input,
            masks.as_ptr(),
            masks.len(),
            px.as_ptr(),
            px.len(),
            py.as_ptr(),
            py.len(),
            pz.as_ptr(),
            pz.len(),
            tiled.as_ptr(),
            tiled.len(),
            linear.as_mut_ptr(),
            linear.len(),
            row_pitch as u64,
            depth_pitch as u64,
        ) == 1
    }
}

/// [`Layout::detile`] on this thread, in Blood, with one bounds check a row. False where the layout cannot
/// be detiled or a slice is too short (`dst` may then be partly written).
pub fn detile_raw(
    layout: &Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    linear: &mut [u8],
    row_pitch: usize,
    depth_pitch: usize,
) -> bool {
    let Some((input, masks)) = layout.walk_input(mip, slice) else {
        return false;
    };
    let [px, py, pz] = layout.pattern_tables();
    // SAFETY: every pointer is a live slice with its own length, `linear` is
    // exclusive, and `WalkInput` is `repr(C)` with the fields of `Geometry`.
    // Blood checks its indices and returns 0 on a trap.
    unsafe {
        victory_blood_detile_raw(
            &input,
            masks.as_ptr(),
            masks.len(),
            px.as_ptr(),
            px.len(),
            py.as_ptr(),
            py.len(),
            pz.as_ptr(),
            pz.len(),
            tiled.as_ptr(),
            tiled.len(),
            linear.as_mut_ptr(),
            linear.len(),
            row_pitch as u64,
            depth_pitch as u64,
        ) == 1
    }
}
