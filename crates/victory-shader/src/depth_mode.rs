//! Conservative depth: what a pixel program says about the depth it exports.
//!
//! `DB_SHADER_CONTROL` (GFX10) states it in `CONSERVATIVE_Z_EXPORT`, bits 13-14, meaningful only with
//! `Z_EXPORT_ENABLE` (bit 0): 0 `EXPORT_ANY_Z`, 1 `EXPORT_LESS_THAN_Z` ("less than source Z": the exported
//! depth is never greater than the rasterised fragment's own), 2 `EXPORT_GREATER_THAN_Z`, 3 reserved. It is the
//! hardware spelling of D3D12's `SV_DepthLessEqual` / `SV_DepthGreaterEqual`. SPIR-V's `DepthLess` /
//! `DepthGreater` execution modes say the same thing ("less than or equal to the interpolated depth"), in the
//! same space: both depths are the post-viewport value in `[minDepth, maxDepth]`, which `victory-vulkan` hands
//! over as stated (an inverted reversed-Z range included, `raster::depth_range`), and the title's compare
//! function is not part of the statement. With the mode, a driver keeps early depth tests and Hi-Z for a
//! program that writes depth (`docs/status/conservative-depth-2026-12-21.md`).
//!
//! `VICTORY_CONSERVATIVE_DEPTH=0` leaves out the mode (a translator switch, keyed in both caches).

/// `DB_SHADER_CONTROL.Z_EXPORT_ENABLE`.
pub const DB_Z_EXPORT_ENABLE: u32 = 1;

/// The written depth's relation to the fragment's own depth, as the SPIR-V execution mode says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthMode {
    /// `DepthLess`: the program writes a depth `<=` the fragment's.
    Less,
    /// `DepthGreater`: the program writes a depth `>=` the fragment's.
    Greater,
}

/// `CONSERVATIVE_Z_EXPORT` of a `DB_SHADER_CONTROL`.
pub fn conservative_z_export(db_shader_control: u32) -> u32 {
    (db_shader_control >> 13) & 3
}

/// The conservative depth mode `db_shader_control` states, `None` for "any" (and for the reserved value
/// and for a program that does not export depth at all).
pub fn mode(db_shader_control: u32) -> Option<DepthMode> {
    if db_shader_control & DB_Z_EXPORT_ENABLE == 0 {
        return None;
    }
    match conservative_z_export(db_shader_control) {
        1 => Some(DepthMode::Less),
        2 => Some(DepthMode::Greater),
        _ => None,
    }
}

/// `VICTORY_CONSERVATIVE_DEPTH=0` turns the mode off.
pub fn enabled() -> bool {
    std::env::var("VICTORY_CONSERVATIVE_DEPTH").map_or(true, |v| v.trim() != "0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_register_values_map_to_modes() {
        let db = |z: u32, c: u32| z | (c << 13);
        assert_eq!(mode(db(1, 0)), None, "any");
        assert_eq!(mode(db(1, 1)), Some(DepthMode::Less));
        assert_eq!(mode(db(1, 2)), Some(DepthMode::Greater));
        assert_eq!(mode(db(1, 3)), None, "reserved");
        assert_eq!(mode(db(0, 1)), None, "no Z export: the field means nothing");
        // Other fields do not disturb it: Z_ORDER 1, KILL_ENABLE, DEPTH_BEFORE_SHADER, POPS.
        assert_eq!(mode(db(1, 2) | 1 << 4 | 1 << 6 | 1 << 12 | 1 << 16), Some(DepthMode::Greater));
    }
}
