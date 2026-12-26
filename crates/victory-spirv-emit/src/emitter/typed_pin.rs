//! `VICTORY_TYPED_COLD_PIN` (default on, `=0` = the old inlining; keyed): the converting body of a typed
//! access stays one `DontInline` function in the giant compute modules.
//!
//! A typed MUBUF access is `if (code != 0) { typed_ld(...) } else { plain 32-bit access }`
//! ([`super::typed_format`]); the title's typed views are overwhelmingly code 0 (32-bit channels), so the
//! `typed_ld` / `typed_st` body (the generic format decode or encode: ~100 instructions per load,
//! ~700 per store, every format's arm computed and selected) is cold. `inline_loops` and `inline_expand`
//! copy it into every loop site anyway, because they treat every `DontInline` helper alike: in
//! `CS_ScreenProbes_ActivateRays` (`19f092b5`, 1,889 typed loads in its unrolled loops) the copies are
//! ~75 % of a 2.1 M-word module that takes 20 GB and 15-21 minutes to compile, and a hot loop's
//! instruction footprint with it.
//!
//! The switch adds `typed_ld` and `typed_st` to [`super::inline_auto::pinned_ids`] for a compute module whose
//! entry point expands to more than `VICTORY_TYPED_COLD_PIN_MIN_KINSTR` thousand instructions (default 60;
//! [`super::inline_budget::expanded`]): they keep their `DontInline` control word, the loop pass leaves their
//! call sites alone, and the budget walk counts a call as one instruction. Only control words and the
//! presence of copies change; the call and the copy compute the same bits. The finished module's calls are handed to
//! the driver to inline ([`super::call_free`]) when the module still fits its budget. Smaller modules, pixel and
//! vertex modules (whose per-pixel typed accesses are the work, see `VICTORY_GUARD_INLINE_GFX_BUDGET`) and
//! mesh modules are untouched.

/// Whether the switch is on (`VICTORY_TYPED_COLD_PIN`, default on; `=0` off).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_TYPED_COLD_PIN").is_none_or(|v| v != "0")
}

/// The expanded size (instructions) above which a compute module pins its typed bodies
/// (`VICTORY_TYPED_COLD_PIN_MIN_KINSTR`, default 60).
pub(crate) fn min_instructions() -> usize {
    std::env::var("VICTORY_TYPED_COLD_PIN_MIN_KINSTR")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(60)
        .saturating_mul(1000)
}

/// Whether `name` (an `OpName` literal, NUL included) is one of the pinned typed bodies.
pub(crate) fn is_typed_body(name: &[u8]) -> bool {
    name.starts_with(b"typed_ld\0") || name.starts_with(b"typed_ld_once\0") || name.starts_with(b"typed_st\0")
}

/// Whether `spirv` is a compute module big enough to pin its typed bodies.
pub(crate) fn applies(spirv: &[u8]) -> bool {
    enabled()
        && super::compute_opt::is_compute(spirv)
        && super::inline_budget::expanded_raw(spirv).is_some_and(|n| n > min_instructions())
}
