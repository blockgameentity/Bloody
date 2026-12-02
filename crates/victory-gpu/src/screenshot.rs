//! `VICTORY_SCREENSHOT`: the picture a run's status is read from.
//!
//! A soak report counts frames and cannot show one -- a frame cleared to the
//! wrong colour presents, and so does geometry built from a vertex buffer read
//! at the wrong stride. Both are green numbers over a black screen. So when a
//! run asks for a frame, the pixels are read back and written.
//!
//! The file is `current.png`, in `VICTORY_SCREENSHOT_DIR` when one is given
//! and in the working directory otherwise. One name on purpose: the picture
//! worth looking at is the current one, and a folder of numbered frames is a
//! folder nobody opens twice. A later frame replaces the earlier, so a run
//! that asks for frame 900 has frame 900, and one that asks for `all` has the
//! last frame it presented.
//!
//! `VICTORY_SCREENSHOT` is the harness's `--screenshot`, in the forms it takes:
//! `all`, one frame number, `every:N`, or empty for none.

use std::path::PathBuf;
use std::sync::OnceLock;

/// Which frames to write and where, or `None` when the run asked for none.
fn policy() -> Option<(String, PathBuf)> {
    static POLICY: OnceLock<Option<(String, PathBuf)>> = OnceLock::new();
    POLICY
        .get_or_init(|| {
            let which = std::env::var("VICTORY_SCREENSHOT").ok()?.trim().to_owned();
            if which.is_empty() {
                return None;
            }
            let path = match std::env::var_os("VICTORY_SCREENSHOT_DIR") {
                Some(dir) => PathBuf::from(dir),
                None => PathBuf::from("."),
            };
            Some((which, path.join("current.png")))
        })
        .clone()
}

/// Whether frame `number` is one the run asked for.
fn wants(which: &str, number: u64) -> bool {
    if which.eq_ignore_ascii_case("all") {
        return true;
    }
    if let Some(every) = which.strip_prefix("every:") {
        return every.parse::<u64>().is_ok_and(|n| n != 0 && number.is_multiple_of(n));
    }
    which.parse::<u64>() == Ok(number)
}

/// Writes frame `number` if the run asked for it, and says nothing if it did
/// not.
///
/// Called from the title's `Present`, which is where a frame is final. A
/// write that fails is logged rather than propagated: a screenshot is a
/// diagnostic, and a run whose picture could not be written still has its
/// numbers.
pub(crate) fn capture_frame(number: u64) {
    let Some((which, path)) = policy() else {
        return;
    };
    if !wants(&which, number) {
        return;
    }
    let Some(queue) = crate::record::shared() else {
        return;
    };
    let result = {
        let recorder = queue.lock();
        crate::target::write_png(recorder.device(), &path)
    };
    match result {
        Ok((width, height)) => tracing::info!(
            frame = number,
            path = %path.display(),
            width,
            height,
            "a screenshot was written"
        ),
        Err(why) => tracing::warn!(
            frame = number,
            path = %path.display(),
            %why,
            "a screenshot could not be written"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_wanted_by_number_all_and_every() {
        assert!(wants("all", 1));
        assert!(wants("900", 900));
        assert!(!wants("900", 899));
        assert!(wants("every:4", 8));
        assert!(!wants("every:4", 9));
        // `every:0` would divide by zero; it is refused, not interpreted.
        assert!(!wants("every:0", 1));
        assert!(!wants("", 1));
    }
}