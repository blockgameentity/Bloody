//! EXEC handling: which lanes an instruction affects, and how its results land
//! in a register file.
//!
//! A vector instruction only affects the lanes EXEC selects. Scalar
//! instructions are uniform and ignore it; vector instructions keep the old
//! value in the lanes it clears; the `v_cmpx_*` forms AND their per-lane result
//! into EXEC, and that narrowing is what a control-flow construct is built from.

use crate::reg::{Lanes, Mask, WAVE_LANES};

/// Whether `lane` executes under `exec`.
pub fn active(exec: Mask, lane: usize) -> bool {
    lane < WAVE_LANES && exec >> lane & 1 != 0
}

/// A vector instruction's per-lane results applied to a register file line: the
/// lanes outside `exec` keep `before`, because they did not execute.
pub fn merge(exec: Mask, before: &Lanes, after: &Lanes) -> Lanes {
    let mut out = *before;
    for lane in 0..WAVE_LANES {
        if active(exec, lane) {
            out[lane] = after[lane];
        }
    }
    out
}
