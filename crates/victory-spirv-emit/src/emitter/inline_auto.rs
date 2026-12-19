//! `VICTORY_GUARD_INLINE=auto`: mesh programs get `Inline` guard/load helpers
//! (as the default), compute programs get them only when the module is small
//! (`VICTORY_GUARD_INLINE_MAX_KIB`, default 512), so the giant culling kernels
//! (1-22 MB) keep `DontInline` and the driver's compile time stays bounded.
//! Inlining roughly halves the sort/scan kernels on the GPU (replay of
//! `wcap-10`: `CS_SortRayTiles` 1041 -> 454 ms per bind, frame -38 %).
//!
//! The decision needs the module's size, so compute is emitted with
//! `DontInline` (the only functions declared so are the helpers) and the
//! control word of each `OpFunction` is rewritten afterwards.

use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};

const OP_FUNCTION: u32 = 54;

pub(crate) fn is_auto() -> bool {
    // Unset/`auto`/`gfx` inlines small/medium compute modules up to `max_bytes()`; `mesh`/`0`/`1` opt out.
    matches!(std::env::var("VICTORY_GUARD_INLINE").as_deref(), Err(_) | Ok("" | "auto" | "gfx"))
}

/// `VICTORY_GUARD_INLINE=gfx`: `auto`, and pixel and vertex programs too (up to
/// [`gfx_max_bytes`]). `auto` leaves them `DontInline`: `PS_Textured_Eight`
/// (`bb2eec6d462ddbbc`, 38 ms per bind in lw4b, 427 KiB of SPIR-V) makes 357
/// serial guard/load calls per pixel, each a call boundary the driver cannot
/// schedule loads across.
pub(crate) fn is_gfx() -> bool {
    std::env::var("VICTORY_GUARD_INLINE").as_deref() == Ok("gfx")
}

/// Pixel/vertex modules up to this many bytes get inlined helpers under `gfx`
/// (`VICTORY_GUARD_INLINE_GFX_MAX_KIB`, default 1024).
pub(crate) fn gfx_max_bytes() -> usize {
    std::env::var("VICTORY_GUARD_INLINE_GFX_MAX_KIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024) << 10
}

/// Modules up to this many bytes get inlined helpers under `auto`.
pub(crate) fn max_bytes() -> usize {
    std::env::var("VICTORY_GUARD_INLINE_MAX_KIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256) << 10
}

/// Ids of the functions that stay `DontInline` whatever the module's size: the guard's one `ptr_check_search`
/// (the table's binary-search loop; pinned when `VICTORY_GUARD_SPLIT_SEARCH=1` or when unset and
/// `VICTORY_COMPUTE_OPT=1` on a compute module, unless `VICTORY_GUARD_SPLIT_SEARCH=0`). Found by `OpName`.
pub(crate) fn pinned_ids(spirv: &[u8]) -> std::collections::HashSet<u32> {
    let mut out = std::collections::HashSet::new();
    let pin = match std::env::var("VICTORY_GUARD_SPLIT_SEARCH").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => super::compute_opt::enabled() && super::compute_opt::is_compute(spirv),
    };
    let pin_reach = super::ptr_reach::split_enabled();
    if !pin && !pin_reach {
        return out;
    }
    let mut at = 20;
    while at + 8 <= spirv.len() {
        let word = |i: usize| u32::from_le_bytes(spirv[i..i + 4].try_into().unwrap());
        let first = word(at);
        let (count, op) = ((first >> 16) as usize, first & 0xffff);
        if count == 0 || at + count * 4 > spirv.len() {
            break;
        }
        if op == 5 {
            let name = &spirv[at + 8..at + count * 4];
            // `VICTORY_REACH_SPLIT`: the reach's range search stays out of line too (`ptr_reach.rs`).
            if (pin && name.starts_with(b"ptr_check_search\0")) || (pin_reach && name.starts_with(b"ptr_check_reach_search\0")) {
                out.insert(word(at + 4));
            }
        }
        at += count * 4;
    }
    out
}

/// Rewrites every `DontInline` function of `spirv` to `Inline`; answers how many.
pub(crate) fn inline_helpers(spirv: &mut [u8]) -> usize {
    let mut n = 0;
    let pinned = pinned_ids(spirv);
    let mut at = 20; // after the header
    while at + 4 <= spirv.len() {
        let word = |i: usize| u32::from_le_bytes(spirv[i..i + 4].try_into().unwrap());
        let first = word(at);
        let (count, op) = ((first >> 16) as usize, first & 0xffff);
        if count == 0 {
            break;
        }
        if op == OP_FUNCTION && count >= 5 && word(at + 12) == DONT_INLINE && !pinned.contains(&word(at + 8)) {
            spirv[at + 12..at + 16].copy_from_slice(&INLINE.to_le_bytes());
            n += 1;
        }
        at += count * 4;
    }
    n
}

/// The `auto` rule for a finished module of `stage`.
///
/// Answers `true` when a compute module stayed above the cap under `auto`: those get the
/// loop-only inlining of [`super::inline_loops`] (`VICTORY_GUARD_INLINE_ABOVE_LOOPS=0` = off).
pub(crate) fn apply(stage: crate::module::Stage, spirv: &mut [u8]) -> bool {
    use crate::module::Stage;
    let cap = match stage {
        Stage::Compute if is_auto() => max_bytes(),
        Stage::Pixel | Stage::Vertex if is_gfx() => gfx_max_bytes(),
        _ => return false,
    };
    // `VICTORY_GUARD_INLINE_BUDGET` (compute): the expanded instruction count decides, not the bytes.
    let fits = match (stage, super::inline_budget::fits(spirv)) {
        (Stage::Compute, Some(fits)) => fits,
        _ => spirv.len() <= cap,
    };
    if fits {
        inline_helpers(spirv);
        return false;
    }
    stage == crate::module::Stage::Compute && above_loops()
}

/// `VICTORY_GUARD_INLINE_ABOVE_LOOPS` (default on): modules above the `auto` cap inline only the calls in loops.
pub(crate) fn above_loops() -> bool {
    std::env::var("VICTORY_GUARD_INLINE_ABOVE_LOOPS").as_deref() != Ok("0")
}
