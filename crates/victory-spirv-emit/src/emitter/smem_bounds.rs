//! `VICTORY_SMEM_BOUNDS`: `s_buffer_load_*` through a table view reads 0 past the view's
//! stamped byte length, as the console's scalar loads read 0 past `NUM_RECORDS`
//! (`victory_isa_ref::buffer::s_buffer_in_range`).
//!
//! Titles end loops on it. `PS_AlphaPrepass` (and the `PS_Textured_Eight` /
//! `PS_AlphaTransmission` forward-lighting variants) search shadow cascades with
//!
//! ```text
//! do { i++; c = cb[0x4b0 + 16 i]; w = cb[0x50c + 16 i]; p = (c.w v + c.x, c.w v + c.y, w v + c.z) }
//! while (any lane: any |p| > 1 && cb[0x72c] - 1 >u i)
//! ```
//!
//! A count of 0 never ends the unsigned compare; on the console the array read past the
//! view gives `p = 0`, every lane is in range, and the loop ends at the first record past
//! the end. Unchecked, the translation read the bytes behind the view (its neighbour in the
//! upload ring) and ran for up to `VICTORY_LOOP_LIMIT` (65,535) iterations per invocation,
//! two guarded SMEM reads each (`archdiff/tests_cascade_oob.rs` reproduces it: the console
//! leaves at `i = 53`, the unchecked translation at the loop limit).
//!
//! Modes:
//! - **`whole`** (default): one condition for the whole access, `(o & !3) + 4n <= len`,
//!   folded into the view's base (a null base reads 0 through the existing null guard): one
//!   compare (constant offset) or an add and two compares (SGPR offset) and one select per
//!   load, no per-dword masks. It differs from the hardware only for a multi-dword load that
//!   straddles the view's end (its in-range dwords read 0 too): a view whose length is a
//!   multiple of the access size (every CBV: 256-byte multiples) with an access aligned to its
//!   size never straddles.
//! - **`exact`**: the per-dword rule (`load_bounds.rs`' SMEM path, what `VICTORY_LOAD_BOUNDS=1`
//!   also does).
//! - **`0`**: unchecked (the old translation; `VICTORY_VIEW_BOUNDED_LOADS=1` then bounds it
//!   coarsely through its own resolve).
//!
//! Cost (`archdiff/smem_bounds_census.rs`, all 26,698 programs of `shaders.rpf`'s 26,503
//! containers, 2026-12-12): SPIR-V instructions in function bodies off 224.05M, `whole` 230.64M
//! (+2.94%: Cs +2.60, Gs +1.08, Ms +3.83, Ps +2.78, Vs +3.64), `exact` 234.81M (+4.80%); no
//! program refused or newly translated by either mode. With `VICTORY_VIEW_BOUNDED_LOADS=1` as
//! the baseline (every 8th program) `whole` costs +0.91%. 1,398,861 `s_buffer_load`
//! sites (table views: 839,114 constant offset, 514,506 SGPR offset); 11,868 constant multi-dword loads
//! cross a 256-byte boundary (the only constant-offset loads where `whole` may differ from
//! `exact`, and only when the view ends inside them). V#s built in registers (45,241 sites) are
//! root CBVs with `NUM_RECORDS` 0xffffffff: nothing to check.

use std::cell::Cell;

use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::Emitter;
use super::load_bounds::{FIELD_LIM4, TableView};
use super::memory_guard::DWORD;

/// How `s_buffer_load_*` through a table view is range-checked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SmemMode {
    #[default]
    Off,
    Whole,
    Exact,
}

/// `VICTORY_SMEM_WHOLE=1` (default off, keyed): `s_buffer_load_*` through a table view uses the
/// whole-access check (`SmemMode::Whole`) even while `VICTORY_LOAD_BOUNDS` is on, which otherwise
/// forces the per-dword `Exact` rule. `lightAtlas_Sprite` (`5b5e531f`) makes 85 such loads per
/// light iteration; each `Exact` load is ~12 SPIR-V instructions and a branch diamond.
pub(crate) fn whole_under_bounds() -> bool {
    std::env::var_os("VICTORY_SMEM_WHOLE").is_some_and(|v| v == "1")
}

/// The mode when `VICTORY_SMEM_BOUNDS` is unset.
const DEFAULT: SmemMode = SmemMode::Whole;

thread_local! {
    static FORCE: Cell<Option<SmemMode>> = const { Cell::new(None) };
}

/// Tests set the mode without touching the process environment.
#[cfg(test)]
pub(crate) fn force(mode: Option<SmemMode>) {
    FORCE.with(|f| f.set(mode));
}

/// `VICTORY_SMEM_BOUNDS`: `0` off, `exact` per dword, anything else the whole access.
pub(crate) fn mode() -> SmemMode {
    FORCE.with(Cell::get).unwrap_or_else(|| match std::env::var("VICTORY_SMEM_BOUNDS").as_deref() {
        Ok("0") => SmemMode::Off,
        Ok("exact") => SmemMode::Exact,
        Ok(_) => SmemMode::Whole,
        Err(_) => DEFAULT,
    })
}

impl<'a> Emitter<'a> {
    /// Whether every dword of an `n`-dword `s_buffer_load` at byte offset `at` (`.1` when a
    /// constant) lies inside `view`. The hardware drops the offset's low two bits; with
    /// `lim4 = len & !3`, `(o & !3) + 4n <= lim4` exactly when `o + 4(n - 1) < lim4`, and `o <
    /// lim4` keeps an offset whose sum wraps out.
    pub(super) fn smem_whole_ok(&mut self, b: &mut Builder, view: TableView, at: (Id, Option<u32>), n: u8) -> Id {
        let bool_ = self.types.bool_;
        let lim4 = self.view_field(b, view, FIELD_LIM4);
        let tail = DWORD * (u32::from(n) - 1);
        match at {
            (_, Some(c)) => match (c & !3).checked_add(tail) {
                Some(last) => {
                    let last = b.constant_u32(last);
                    b.ult(bool_, last, lim4)
                }
                None => b.constant_bool(false),
            },
            (o, None) => {
                let in0 = b.ult(bool_, o, lim4);
                if tail == 0 {
                    return in0;
                }
                let k = b.constant_u32(tail);
                let last = b.iadd(self.types.u32_, o, k);
                let fits = b.ult(bool_, last, lim4);
                b.logical_and(bool_, in0, fits)
            }
        }
    }
}
