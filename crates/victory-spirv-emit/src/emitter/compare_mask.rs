//! `VICTORY_COMPARE_MASK` (default on, `0` = the old select chain): the S# depth-compare function of a
//! shadow tap as three flags, not a seven-way select.
//!
//! The title's `image_sample_c*` compares the reference with each texel by the S#'s function (word 0, bits
//! 12-14: 0 never, 1 less, 2 equal, 3 less-equal, 4 greater, 5 not-equal, 6 greater-equal, 7 always). The
//! old `compare_by_func` evaluated all six ordered comparisons and a seven-deep `OpSelect` chain over
//! `func == k` for every texel (4 per PCF tap, 68 taps in `CS_GenerateShadowMasks_Checkerboard_NoHair`:
//! ~5.4k of its 35k instructions). The function codes are a bit set over the three outcomes: bit 0 =
//! `dref < texel`, bit 1 = `dref == texel`, bit 2 = `dref > texel`, so
//!
//! ```text
//! pass = (func == 7) | (b0 & lt) | (b1 & eq) | (b2 & gt)
//! ```
//!
//! with the three flags taken from `func` once per tap (it is uniform) and three ordered compares per texel.
//! It is the same predicate for every input, NaN included (every ordered compare is false, so only `never`
//! and `always` differ from the rest and `always` is the `func == 7` term; `not-equal` is `lt | gt`, false for
//! NaN, as `OpFOrdNotEqual`). `tests_compare_mask` runs both forms through the simulator over all 8 functions
//! and a value grid with NaN, infinities and signed zeros.

use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::Emitter;

/// `VICTORY_COMPARE_MASK=0` keeps the select chain (translation-keyed).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_COMPARE_MASK").map_or(true, |v| v.trim() != "0"))
}

/// The tap-wide part of a compare: the function itself when the program fixed it (one `OpFOrd*` per texel is the
/// least a compare can be, and what the old chain folded to), else which outcomes pass (bools, uniform for a tap).
#[derive(Clone, Copy)]
pub(super) enum CompareFlags {
    Fixed(u32),
    Runtime { less: Id, equal: Id, greater: Id, always: Id },
}

impl Emitter<'_> {
    /// The flags of the S# compare function `func` (`i32`, 0..=7).
    pub(super) fn compare_flags(&mut self, b: &mut Builder, func: Id) -> CompareFlags {
        if let Some(f) = b.int32_value(func) {
            return CompareFlags::Fixed(f & 7);
        }
        let (ty, bool_) = (self.types.i32_, self.types.bool_);
        let zero = b.constant_i32(0);
        let mut bit = |b: &mut Builder, mask: i32| {
            let m = b.constant_i32(mask);
            let and = b.bitwise_and(ty, func, m);
            b.inotequal(bool_, and, zero)
        };
        let (less, equal, greater) = (bit(b, 1), bit(b, 2), bit(b, 4));
        let seven = b.constant_i32(7);
        let all = b.bitwise_and(ty, func, seven);
        let always = b.iequal(bool_, all, seven);
        CompareFlags::Runtime { less, equal, greater, always }
    }

    /// `dref <func> texel` as a `bool`, from the flags of [`Self::compare_flags`].
    pub(super) fn compare_with(&mut self, b: &mut Builder, dref: Id, texel: Id, f: CompareFlags) -> Id {
        let bool_ = self.types.bool_;
        let (less, equal, greater, always) = match f {
            CompareFlags::Fixed(func) => {
                return match func {
                    0 => b.constant_bool(false),
                    1 => b.ford_less_than(bool_, dref, texel),
                    2 => b.ford_equal(bool_, dref, texel),
                    3 => b.ford_less_than_equal(bool_, dref, texel),
                    4 => b.ford_greater_than(bool_, dref, texel),
                    5 => b.ford_not_equal(bool_, dref, texel),
                    6 => b.ford_greater_than_equal(bool_, dref, texel),
                    _ => b.constant_bool(true),
                };
            }
            CompareFlags::Runtime { less, equal, greater, always } => (less, equal, greater, always),
        };
        let lt = b.ford_less_than(bool_, dref, texel);
        let eq = b.ford_equal(bool_, dref, texel);
        let gt = b.ford_greater_than(bool_, dref, texel);
        let lt = b.logical_and(bool_, less, lt);
        let eq = b.logical_and(bool_, equal, eq);
        let gt = b.logical_and(bool_, greater, gt);
        let any = b.logical_or(bool_, lt, eq);
        let any = b.logical_or(bool_, any, gt);
        b.logical_or(bool_, any, always)
    }
}
