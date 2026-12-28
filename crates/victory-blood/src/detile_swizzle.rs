//! `blood/kernels/detile_swizzle.blood`: 100%-safe, zero-trap, zero-`ud2` AVX2
//! texture detile, Xbox 64KiB/4KiB XOR swizzle, and staging row-pack kernels.
use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_formats::texture::{Layout, WalkInput};

const LUT_WORDS: usize = 192;

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_detile_swizzle(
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
        luts: *mut u32,
        luts_len: usize,
        cols: *mut u32,
        cols_len: usize,
        row_pitch: u64,
        depth_pitch: u64,
    ) -> i32;

    fn victory_blood_pack_rows(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        rows: u64,
        row_bytes: u64,
        src_pitch: u64,
        dst_pitch: u64,
    ) -> i32;
}

thread_local! {
    static SCRATCH_U32: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

#[cold]
fn init_avx2(slot: &AtomicU8) -> bool {
    #[cfg(target_arch = "x86_64")]
    let ok = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let ok = false;
    slot.store(if ok { 2 } else { 1 }, Relaxed);
    ok
}

/// Whether the host CPU supports AVX2 for the Blood detile/swizzle/row-pack kernels.
#[inline]
pub fn supported() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_avx2(&STATE),
    }
}

/// [`Layout::detile`] on this thread via the zero-trap, zero-`ud2` AVX2 Blood kernel.
/// Returns `false` when unsupported (or when pitches/slices do not fit) so the caller
/// can fall back to [`Layout::detile`].
pub fn detile(
    layout: &Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    linear: &mut [u8],
    row_pitch: usize,
    depth_pitch: usize,
) -> bool {
    if !crate::tile_fast::pitches_fit(layout, mip, linear.len(), row_pitch, depth_pitch) {
        return false;
    }
    let Some((input, masks)) = layout.walk_input(mip, slice) else {
        return false;
    };
    let [px, py, pz] = layout.pattern_tables();
    let need = LUT_WORDS + input.width as usize + 1;
    SCRATCH_U32.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < need {
            scratch.resize(need.max(LUT_WORDS + 512), 0);
        }
        let (luts, cols) = scratch.split_at_mut(LUT_WORDS);
        // SAFETY: every pointer is a live slice with its own length, `linear`, `luts`, and `cols`
        // are exclusive, `WalkInput` is `repr(C)` matching `Geometry`, and Blood validates all
        // bounds upfront (no `setjmp`, no `std.Unsafe`, 0 `ud2`, 0 `__blood_trap*`).
        unsafe {
            victory_blood_detile_swizzle(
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
                luts.as_mut_ptr(),
                luts.len(),
                cols.as_mut_ptr(),
                cols.len(),
                row_pitch as u64,
                depth_pitch as u64,
            ) == 1
        }
    })
}

/// Copies `rows` rows of `row_bytes` bytes from `src` (stride `src_pitch`) into
/// `dst` (stride `dst_pitch`) via the zero-trap, zero-`ud2` AVX2 Blood kernel.
/// Returns `false` if slices are too short or strides overflow.
#[inline]
pub fn pack_rows(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    row_bytes: usize,
    src_pitch: usize,
    dst_pitch: usize,
) -> bool {
    // SAFETY: live disjoint slices with explicit lengths; Blood validates bounds and overflow.
    unsafe {
        victory_blood_pack_rows(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
            rows as u64,
            row_bytes as u64,
            src_pitch as u64,
            dst_pitch as u64,
        ) == 1
    }
}
