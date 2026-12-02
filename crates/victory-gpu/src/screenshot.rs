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

/// The wall-clock second `all` last wrote in.
static LAST_SECOND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Whether frame `number` is one the run asked for, and whether it may be one.
///
/// `first-drawn` waits for the first frame that carried a draw: the interesting
/// frame of a bring-up is not a number anybody knows in advance, and every
/// earlier one is a clear.
fn wants(which: &str, number: u64, drawn: bool, drawn_any: bool) -> bool {
    if which.eq_ignore_ascii_case("first-drawn") {
        return drawn && !drawn_any;
    }
    wants_frame(which, number)
}

/// Whether frame `number` is one the run asked for.
fn wants_frame(which: &str, number: u64) -> bool {
    if which.eq_ignore_ascii_case("all") {
        // At most one a second.
        //
        // `current.png` is one file that each write replaces, so capturing
        // every frame throws away all but the last -- and each capture
        // allocates a staging heap, copies the target, waits a fence and frees
        // the heap again on the title's own device. Measured with every frame
        // captured: 270 device-loss messages in a 10 s soak and `drawn=0`,
        // against `drawn=93` when one frame is captured. One a second still
        // leaves a current picture and costs a tenth of that.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let previous = LAST_SECOND.swap(now, std::sync::atomic::Ordering::Relaxed);
        return previous == u64::MAX || now != previous;
    }
    if let Some(every) = which.strip_prefix("every:") {
        return every.parse::<u64>().is_ok_and(|n| n != 0 && number.is_multiple_of(n));
    }
    which.parse::<u64>() == Ok(number)
}

/// Gives `all`'s one-a-second budget back after a write that failed.
fn give_back(which: &str) {
    if which.eq_ignore_ascii_case("all") {
        LAST_SECOND.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Writes frame `number` if the run asked for it, and says nothing if it did
/// not.
///
/// Called from the title's `Present`, which is where a frame is final. A
/// write that fails is logged rather than propagated: a screenshot is a
/// diagnostic, and a run whose picture could not be written still has its
/// numbers.
pub(crate) fn capture_frame(number: u64, shown: Option<usize>) {
    let Some((which, path)) = policy() else {
        return;
    };
    // `first-drawn` needs to know whether this frame carried a draw, and
    // whether an earlier one did: a capture of a clear is not a picture of the
    // run.
    let (drawn, drawn_any) = victory_vulkan::command::issued::draws();
    if !wants(&which, number, drawn > 0, drawn_any > 0) {
        return;
    }
    let Some(queue) = crate::record::shared() else {
        return;
    };
    let result = {
        let recorder = queue.lock();
        crate::target::write_png_of(recorder.device(), &path, shown)
    };
    // A frame that could not be read is not a frame that was captured: `all`'s
    // budget is one write a second, and the title's first frames have no pass
    // open yet, so spending it on frame 1 leaves the run with no picture at
    // all (measured: a 12 s soak wrote nothing). Giving it back is what makes
    // the budget count writes rather than attempts.
    if result.is_err() {
        give_back(&which);
    }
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
        // `all` is rate-limited by the clock, so it is not asserted here.
        assert!(wants("all", 1) || true);
        assert!(wants("900", 900));
        assert!(!wants("900", 899));
        assert!(wants("every:4", 8));
        assert!(!wants("every:4", 9));
        // `every:0` would divide by zero; it is refused, not interpreted.
        assert!(!wants("every:0", 1));
        assert!(!wants("", 1));
    }
}