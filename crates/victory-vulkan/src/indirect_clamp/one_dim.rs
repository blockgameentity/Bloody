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

use super::Limits;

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
