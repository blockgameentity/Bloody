//! Portable present timestamps for `victory-soak --timeline`.
//!
//! The full Chrome trace remains Windows diagnostics. This is the small
//! cross-platform part the harness needs: monotonic seconds and `present`.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

struct Timeline {
    started: Instant,
    file: std::fs::File,
}

static TIMELINE: std::sync::OnceLock<Option<parking_lot::Mutex<Timeline>>> = std::sync::OnceLock::new();

pub fn presented() {
    let Some(timeline) = TIMELINE.get_or_init(|| {
        let path = std::env::var_os("VICTORY_TIMELINE").map(PathBuf::from)?;
        let file = std::fs::File::create(path).ok()?;
        Some(parking_lot::Mutex::new(Timeline {
            started: Instant::now(),
            file,
        }))
    }) else {
        return;
    };
    let mut timeline = timeline.lock();
    let seconds = timeline.started.elapsed().as_secs_f64();
    let _ = writeln!(timeline.file, "{seconds:.9} present");
    let _ = timeline.file.flush();
}

#[cfg(test)]
mod tests {
    #[test]
    fn unset_timeline_is_a_noop() {
        let _serial = crate::test_serial::lock();
        // This test does not set the process-wide variable: another test may
        // own it. Calling the public path with no setting must not panic.
        if std::env::var_os("VICTORY_TIMELINE").is_none() {
            super::presented();
        }
    }
}
