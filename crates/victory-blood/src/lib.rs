//! Kernels written in [Blood](https://blood-lang.org), beside the Rust ones
//! they are measured against.

#![feature(portable_simd)]

pub mod content_hash;
pub mod detile_swizzle;
pub mod detile_v2;
pub mod detile_v3;
pub mod probe_reduce;
pub mod raw;
pub mod range_scan;
pub mod table_hash;
pub mod tuned;
pub mod win64;
pub mod view_memo;
pub mod stamp_memo;
pub mod stamp_hot;
pub mod stamp_v3;
pub mod stamp_v4;
pub mod stamp_v5;
pub mod stamp_v6;
pub mod stamp_v7;
pub mod table_shared;
pub mod table_shared_ops;
pub mod low_stamp;
pub mod walk_memo;
pub mod taint_tail;
pub mod taint_scan;
pub mod heap_scan;
pub mod bitmap_scan;
pub mod root_scan;
pub mod bcn_decode;
pub mod span_flips;
pub mod bc6h_decode;
pub mod gfx10_decode;
pub mod rgba_scan;
pub mod bc7_decode;
pub mod tile_fast;
pub mod pixel_conv;
pub mod spirv_cost;
pub mod vk_sanitize;
pub mod bcpack;
pub mod bcpack_blocks;
pub mod spirv_dce;
pub mod spirv_opt;
pub mod spirv_opt_v2;
pub mod spirv_opt_v3;
pub mod spirv_opt_v4;
pub mod spirv_opt_v5;
pub mod spirv_opt_v6;
pub mod spirv_opt_v7;
pub mod spirv_opt_v8;
pub mod spirv_opt_v9;
pub mod spirv_opt_v10;
pub mod core_fast;
pub mod spirv_scan;
pub mod mapped_diff;
pub mod mapped_diff_v2;
pub mod mapped_diff_v3;
pub mod dirty_fold;
pub mod devmem_ops;
pub mod hazard_scan;
pub mod xma;
pub mod barrier_plan;
pub mod indirect_plan;
pub mod cmd_replay;
pub mod root_args;
pub mod hooks_fast;
pub mod record_fast;
pub mod taint_fast;
pub mod stream_dsp;
pub mod roots_flush_v2;
pub mod vk_replay_v2;
pub mod barrier_v2;
pub mod placed_fast;
pub mod table_scan_v2;
pub mod table_scan_v3;
pub mod dxr_fast;
pub mod target_layout_v2;
pub mod stream_opt_v2;
pub mod heap_scan_v2;
pub mod xxh3_fast;
pub mod table_shared_v2;
pub mod barrier_fast_v3;
pub mod devmem_v2;
pub mod dstorage_fast;
pub mod bcn_decode_v2;
pub mod bcn_decode_v3;
pub mod table_store_v2;
pub mod vk_replay_v3;
pub mod spirv_opt_v11;
pub mod pixel_pack_v2;
pub mod indirect_fast_v2;
pub mod audio_dsp_v2;
pub mod audio_dsp_v3;
pub mod taint_fast_v2;
pub mod dxr_fast_v2;
pub mod heap_scan_v3;
pub mod spirv_opt_v12;
pub mod root_args_v2;
pub mod rgba_scan_v2;

pub use tile_fast::tile_fast;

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
    /// `blood/kernels/raw.blood`. Zero-`setjmp` 100%-safe AVX2/SSE detile.
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_detile_fast(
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

thread_local! {
    static COLS_SCRATCH: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`Layout::detile`] on this thread via the zero-`setjmp` 100%-safe AVX2/SSE Blood kernel.
/// False where the layout cannot be detiled by the fast path or a slice is too short.
pub fn detile_fast(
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
    let need_cols = input.width as usize + 1;
    COLS_SCRATCH.with(|cell| {
        let mut cols = cell.borrow_mut();
        if cols.len() < need_cols {
            cols.resize(need_cols.max(512), 0);
        }
        // SAFETY: every pointer is a live slice with its own length, `linear` and `cols` are
        // exclusive, `WalkInput` is `repr(C)` matching `Geometry`, and Blood validates all
        // bounds upfront (no `setjmp`, no `std.Unsafe`).
        unsafe {
            victory_blood_detile_fast(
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
                cols.as_mut_ptr(),
                cols.len(),
                row_pitch as u64,
                depth_pitch as u64,
            ) == 1
        }
    })
}
