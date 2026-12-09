//! The range probe's pass list (`VICTORY_RANGE_PROBE`).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::{PassRecord, passes, pipelines};

/// Where the range probe's pass list goes (`VICTORY_RANGE_PROBE`), or `None`.
///
/// The switch carries the path the way `VICTORY_FRAME_DUMP` does: `1` alone
/// turns the probe on but names no file, and a report with no file has no
/// section. `victory-soak` passes its own path here.
pub(super) fn probe_path() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let raw = std::env::var_os(crate::range_probe::SWITCH)?;
        if raw.is_empty() || raw == "0" {
            return None;
        }
        Some(PathBuf::from(raw))
    })
    .as_ref()
}

/// Writes the pass list a range-probe table is built from (`VICTORY_RANGE_PROBE`).
///
/// One line per pass of the presented frame, in the columns
/// [`victory_formats::range_probe::Report`]'s table needs: index, the pixel
/// shader that wrote it, its extent and its destination's format number (the
/// depth format for a pass with no colour target). Nothing is reduced — the
/// device half is [`crate::range_probe`]'s and answers `None` — so every row of
/// the report built from this reads `not probed`.
pub(super) fn write_probe_list(path: &Path, passes: &[PassRecord]) {
    let pipes = pipelines().lock();
    let mut list = String::new();
    for (index, pass) in passes.iter().enumerate() {
        list.push_str(&format!(
            "{index}|{}|{}|{}|{}\n",
            passes::pixel_shader(pass, &pipes).unwrap_or_else(|| format!("pass_{index}")),
            pass.extent.0,
            pass.extent.1,
            pass.formats.first().copied().or(pass.depth_format.map(|d| d.0)).unwrap_or(0),
        ));
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, list);
}
