//! Native 4K (3840x2160 1:1 scene + output) patch for the Series X retail image.
//!
//! Stock Series X already outputs at 3840x2160 with 4K UI and 16:9 cameras, but
//! sets `SCENE_SCALE` (`0x28f1e78`) to `2/3` (2560x1440 scene upscaled to 4K).
//! Patching `SCENE_SCALE` to `1.0` requires enlarging the render-target heap
//! (`TARGET_HEAP`, stock 2199 MiB) and the per-frame 64 KiB target page pool
//! (`PAGE_POOL` + `PAGE_ARRAY`, stock `0x2c60` = 710 MiB) while keeping the
//! heap below the title's 32-bit `0xfff0_0000` (4095 MiB) ceiling.
//!
//! Because ~760 MiB of the stock 2199 MiB heap holds resolution-independent
//! shadow maps, probe volumes, cubemaps, and already-4K UI targets, sizing the
//! heap to 4032 MiB (`0xfc00_0000`) gives the scene targets >2.25x headroom
//! while staying safely under 4 GiB.

use super::asm::{Asm, rel32};
use super::sites::{PAGE_ARRAY, PAGE_POOL, SCENE_SCALE, Site, TARGET_HEAP};

/// Enlarged render-target heap for native 3840x2160 1:1 rendering (3200 MiB, < 4 GiB 32-bit cap;
/// measured peak at 3840x2160 1:1 is ~2749 MiB).
pub const NATIVE_4K_HEAP: u64 = 3200 << 20;

/// Per-frame target page pool count (64 KiB pages): `0x2c60 * 9 / 4 = 0x63d8` (1597.5 MiB).
pub const NATIVE_4K_PAGES: u32 = 0x63d8;

/// All sites patched by [`apply_native_4k`].
pub fn sites() -> [Site; 7] {
    [
        SCENE_SCALE,
        TARGET_HEAP,
        PAGE_POOL,
        PAGE_ARRAY[0],
        PAGE_ARRAY[1],
        PAGE_ARRAY[2],
        PAGE_ARRAY[3],
    ]
}

/// Applies the native 4K (3840x2160 1:1) patch to a mapped Series X retail image.
///
/// # Safety
/// The image is mapped at `base` for `size` bytes, stays mapped, and no thread runs its code yet.
#[cfg(any(windows, target_os = "linux"))]
pub unsafe fn apply_native_4k(base: usize, size: usize) -> Result<super::Applied, String> {
    use crate::code::{matches, write};

    let checked = sites();
    let differ: Vec<String> = checked
        .iter()
        // SAFETY: caller's image.
        .filter(|s| unsafe { matches(base, size, s.at, s.len, s.hash) }.is_err())
        .map(|s| format!("+{:#x}", s.at))
        .collect();
    if !differ.is_empty() {
        return Err(format!(
            "{} of {} native-4K places are not the bytes expected (another build?), nothing changed: {}",
            differ.len(),
            checked.len(),
            differ.join(", ")
        ));
    }

    let page_bytes = NATIVE_4K_PAGES as usize * 8;
    let near = super::near::Near::reserve(base, size, super::plan::FIXED + page_bytes)
        .ok_or("no free memory within reach of the title's image for native 4K page pool")?;
    let block = near.base() - base;
    let array_off = block + super::plan::FIXED;

    // 1. SCENE_SCALE: `mov dword [rcx+90h], 1.0f`
    let mut scale = Asm::new(SCENE_SCALE.at);
    scale.hex("c78190000000").u32(1.0f32.to_bits());
    let mut edits: Vec<(usize, Vec<u8>)> = vec![
        (SCENE_SCALE.at, scale.code().to_vec()),
        (TARGET_HEAP.at, NATIVE_4K_HEAP.to_le_bytes().to_vec()),
    ];

    // 2. PAGE_POOL: reserve `NATIVE_4K_PAGES` 64 KiB pages.
    const RESERVE: usize = 0x5eb_2780;
    let mut pool = Asm::new(PAGE_POOL.at);
    pool.bytes(&[0x90; 7]);
    pool.hex("be").u32(NATIVE_4K_PAGES); // mov esi, NATIVE_4K_PAGES
    pool.hex("4889f1").hex("48c1e110"); // mov rcx, rsi ; shl rcx, 16
    pool.to("e8", RESERVE);
    edits.push((PAGE_POOL.at, pool.code().to_vec()));

    if let Err(why) = near.fill(&[], &[]) {
        near.release();
        return Err(format!("{why}, nothing changed"));
    }

    // 3. Redirect all 4 `PAGE_ARRAY` RIP-relative `lea`s to `array_off`.
    for site in PAGE_ARRAY {
        // SAFETY: `site` was hash-checked inside the image above.
        let mut bytes =
            unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.len) }.to_vec();
        let disp = rel32(array_off, site.at + site.len);
        bytes[site.len - 4..].copy_from_slice(&disp);
        edits.push((site.at, bytes));
    }

    let mut written: Vec<(usize, Vec<u8>)> = Vec::new();
    for (rel, bytes) in &edits {
        let at = base + *rel;
        // SAFETY: checked site, no title threads running.
        let old = unsafe { std::slice::from_raw_parts(at as *const u8, bytes.len()) }.to_vec();
        // SAFETY: as above.
        if let Err(why) = unsafe { write(at, bytes) } {
            for (prev_at, prev_old) in &written {
                // SAFETY: rollback.
                let _ = unsafe { write(*prev_at, prev_old) };
            }
            near.release();
            return Err(format!("+{:#x}: {why}, nothing changed", rel));
        }
        written.push((at, old));
    }

    Ok(super::Applied {
        sites: edits.len(),
        block: near.base(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_4k_heap_stays_below_32_bit_title_cap() {
        const { assert!(NATIVE_4K_HEAP < 0xfff0_0000) };
        const { assert!(NATIVE_4K_HEAP > (2199 << 20)) };
        const { assert!(NATIVE_4K_PAGES == 0x63d8) };
        assert_eq!(sites().len(), 7);
        // `rel32(target, next)` must yield a positive displacement to a block above the image.
        let array_off = 0x1000_0000usize;
        for site in PAGE_ARRAY {
            let disp = i32::from_le_bytes(rel32(array_off, site.at + site.len));
            assert!(disp > 0, "PAGE_ARRAY +{:#x} disp must point forward: {disp}", site.at);
            assert_eq!((site.at + site.len) as i64 + i64::from(disp), array_off as i64);
        }
    }
}
