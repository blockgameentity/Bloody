//! Per-run captures for a `--repeat` batch.

use crate::cli::Options;

/// `options` for one run of a batch: with `--screenshot` and no
/// `--screenshot-dir`, each run captures into `<out>/shot-<n>/`. Runs of a
/// batch shared one `current.png` (parallel ones overwrote it), so a picture
/// that differed between runs could not be seen.
pub(super) fn own_shots(options: &Options, attempt: u64) -> std::borrow::Cow<'_, Options> {
    if options.screenshot.is_none() || options.screenshot_dir.is_some() {
        return std::borrow::Cow::Borrowed(options);
    }
    let dir = options.out.join(format!("shot-{attempt}"));
    let _ = std::fs::create_dir_all(&dir);
    let mut own = options.clone();
    own.screenshot_dir = Some(dir.to_string_lossy().into_owned());
    std::borrow::Cow::Owned(own)
}
