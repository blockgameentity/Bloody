//! A mesh record is one dimension (`VICTORY_MESH_ONE_DIM`, opt-in: `1`).
//!
//! Console semantics: a mesh dispatch has one dimension. The indirect signature is one 12-byte
//! mesh argument, a direct call is always `(x, 1, 1)`, and the console's mesh programs read the
//! group's x alone, so a record `(x, a, b)` means `x` groups whatever `a` and `b` hold. On the
//! host the same 12 bytes are the three counts of `vkCmdDrawMeshTasksIndirectEXT` (`x * a * b`
//! groups): a program that writes `(x, 0, 0)` (vodka's `CS_CalcChunkOffsets` finding, patched
//! per program in `victory-shader/src/code_patch.rs`) draws nothing.
//!
//! With the switch, the clamp pass is given limits with `lim_y == lim_z == 0` for mesh records
//! (no real limit is 0): it rewrites every mesh record to `(x, 1, 1)` and checks `x` alone
//! against the x limit and the total (garbage in the unused words no longer zeroes the draw).
//! Dispatch limits are never marked, so dispatch records are unchanged. Vodka writes
//! one-dimension mesh records the same way (`larp-gpu` mesh signature, `DispatchMesh(x, 1, 1)`).

use super::{Limits, Verdict};

/// `VICTORY_MESH_ONE_DIM` (off unless `1`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_MESH_ONE_DIM").is_some_and(|v| v == "1")
}

impl Limits {
    /// These limits with the one-dimension marker (`axis[1] == axis[2] == 0`): x keeps its limit.
    #[must_use]
    pub fn one_dimension(self) -> Limits {
        Limits { axis: [self.axis[0], 0, 0], total: self.total }
    }

    /// Whether the limits carry the one-dimension marker.
    pub fn is_one_dimension(&self) -> bool {
        self.axis[1] == 0 && self.axis[2] == 0
    }
}

/// The rule the shader implements, one record at a time. A record over the
/// device limits is invalid, and cutting it to the limit would still launch
/// a huge grid (the limit itself is millions of workgroups), so it is not
/// clamped: it is **zeroed** (draw or dispatch nothing) when any axis is over
/// its limit, the product is over the total limit, or any word has its high
/// bit set (a negative or uninitialised value, never a real count).
pub fn clamp_record(record: [u32; 3], limits: &Limits) -> ([u32; 3], Verdict) {
    let one = limits.is_one_dimension();
    let [x, y, z] = if one { [record[0], 1, 1] } else { record };
    let record = [x, y, z];
    let absurd = (x | y | z) & 0x8000_0000 != 0;
    let mut over = x > limits.axis[0] || (!one && (y > limits.axis[1] || z > limits.axis[2]));
    if !over && !absurd && limits.total != u64::MAX && z != 0 {
        over = u64::from(x) * u64::from(y) > limits.total / u64::from(z);
    }
    if over || absurd {
        ([0; 3], Verdict::Zeroed)
    } else {
        (record, Verdict::Kept)
    }
}
