//! `blood/kernels/detile_v2.blood`: 100%-safe, zero-trap, zero-`ud2` AVX2
//! multi-row micro-tile texture detile covering all RDNA2 swizzle modes,
//! mixed-run mip tails, odd dimensions, arbitrary chunk sizes, and 64-bit offsets.
//!
//! Default ON when AVX2 + BMI1 + BMI2 are present; `VICTORY_BLOOD_DETILE_V2=0|off|false` disables.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_formats::texture::{Layout, WalkInput};

const LUT_WORDS: usize = 192;

unsafe extern "C" {
    fn victory_blood_detile_v2_anchor() -> u64;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_detile_v2(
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

    fn victory_blood_detile_v2_pack_rows(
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

/// Ensures the linker retains all `detile_v2` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory side effects.
    unsafe { victory_blood_detile_v2_anchor() }
}

#[cold]
fn init_supported(slot: &AtomicU8) -> bool {
    #[cfg(target_arch = "x86_64")]
    let ok = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2");
    #[cfg(not(target_arch = "x86_64"))]
    let ok = false;
    slot.store(if ok { 2 } else { 1 }, Relaxed);
    ok
}

/// Whether the host CPU supports AVX2 + BMI1 + BMI2 required by `detile_v2.blood`.
#[inline]
pub fn supported() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_supported(&STATE),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let env_off = std::env::var("VICTORY_BLOOD_DETILE_V2")
        .ok()
        .is_some_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "OFF" | "FALSE"));
    let on = supported() && !env_off;
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `detile_v2` is enabled (AVX2+BMI1+BMI2 gated, escape hatch `VICTORY_BLOOD_DETILE_V2=0|off|false`).
#[inline]
pub fn enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&STATE),
    }
}

/// [`Layout::detile`] on this thread via the zero-trap, zero-`ud2` AVX2 multi-row
/// micro-tile Blood kernel (`detile_v2.blood`). Returns `false` when pitches/slices
/// do not fit or the layout is unsupported, leaving fallback to the caller.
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
            victory_blood_detile_v2(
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

/// Detiles a sub-rectangle `(x0, y0, w, h)` of mip `mip` / slice `slice` using
/// `detile_v2.blood` (shifting `tail_x`/`tail_y` by `(x0, y0)` with zero extra copies).
#[allow(clippy::too_many_arguments)]
pub fn detile_subrect(
    layout: &Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    linear: &mut [u8],
    row_pitch: usize,
    depth_pitch: usize,
) -> bool {
    let Some((mut input, masks)) = layout.walk_input(mip, slice) else {
        return false;
    };
    if x0.saturating_add(w) > input.width || y0.saturating_add(h) > input.height {
        return false;
    }
    if w == 0 || h == 0 || input.depth == 0 {
        return true;
    }
    if input.kind == 0 {
        // Adjust mip_offset directly for linear subrect.
        let byte_off = (u64::from(y0) * u64::from(input.pitch) + u64::from(x0))
            * u64::from(input.element_bytes);
        let Some(new_off) = input.mip_offset.checked_add(byte_off) else {
            return false;
        };
        input.mip_offset = new_off;
    } else {
        input.tail_x = input.tail_x.saturating_add(x0);
        input.tail_y = input.tail_y.saturating_add(y0);
    }
    input.width = w;
    input.height = h;
    let bytes = w as usize * input.element_bytes as usize;
    let Some(plane) = (h as usize - 1).checked_mul(row_pitch).and_then(|n| n.checked_add(bytes)) else {
        return false;
    };
    let Some(need_dst) = (input.depth as usize - 1)
        .checked_mul(depth_pitch)
        .and_then(|n| n.checked_add(plane))
    else {
        return false;
    };
    if row_pitch < bytes || (input.depth > 1 && depth_pitch < plane) || linear.len() < need_dst {
        return false;
    }
    let [px, py, pz] = layout.pattern_tables();
    let need = LUT_WORDS + w as usize + 1;
    SCRATCH_U32.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < need {
            scratch.resize(need.max(LUT_WORDS + 512), 0);
        }
        let (luts, cols) = scratch.split_at_mut(LUT_WORDS);
        // SAFETY: live disjoint slices with explicit lengths; Blood checks bounds upfront.
        unsafe {
            victory_blood_detile_v2(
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

/// Safe AVX2 strided row packer (`rows` of `row_bytes`, `src_pitch` -> `dst_pitch`).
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
        victory_blood_detile_v2_pack_rows(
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
