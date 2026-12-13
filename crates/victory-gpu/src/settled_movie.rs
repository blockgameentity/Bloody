//! Movie frames and world frames for `VICTORY_DUMP_AT`: a dump taken on a Bink movie frame (the
//! skipped movie's undecoded planes, `modules/bink.rs`) holds no world (b23d at-75: G-buffer 0 %,
//! "lit 64 %" was the movie). A timed dump waits for the next non-movie frame (up to a cap) and
//! `VICTORY_DUMP_AT=world` waits for the first frame whose G-buffer pass ran.

use std::sync::atomic::{AtomicBool, Ordering};

/// Per frame: a `PS_Bink*` pixel program was bound / a `PS_Deferred*` one (the G-buffer ran).
static BINK_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static DEFERRED_THIS_FRAME: AtomicBool = AtomicBool::new(false);

fn tracking() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DUMP_AT").is_some())
}

/// `(is a Bink program, is a deferred G-buffer program)` by name.
pub(crate) fn name_kind(name: &str) -> (bool, bool) {
    (name.starts_with("PS_Bink"), name.starts_with("PS_Deferred"))
}

/// Called at every graphics bind; free unless `VICTORY_DUMP_AT` is set.
pub(crate) fn note_bind_for_movie<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>) {
    if !tracking() {
        return;
    }
    for (stage, hash) in shaders {
        if stage != "pixel" {
            continue;
        }
        if let Some((bink, deferred)) = victory_shaders::names::name_of(hash).map(|n| name_kind(&n)) {
            if bink {
                BINK_THIS_FRAME.store(true, Ordering::Relaxed);
            }
            if deferred {
                DEFERRED_THIS_FRAME.store(true, Ordering::Relaxed);
            }
        }
    }
}

/// The two flags of the frame that just ended, cleared for the next: `(movie, g-buffer drawn)`.
pub(crate) fn take_frame_kind() -> (bool, bool) {
    (BINK_THIS_FRAME.swap(false, Ordering::Relaxed), DEFERRED_THIS_FRAME.swap(false, Ordering::Relaxed))
}

/// How long a timed dump waits for a non-movie frame (`VICTORY_DUMP_AT_MOVIE_CAP_S`, default 20).
pub(crate) fn movie_cap_s() -> f64 {
    std::env::var("VICTORY_DUMP_AT_MOVIE_CAP_S").ok().and_then(|v| v.parse().ok()).unwrap_or(20.0)
}

/// Whether a timed dump due at `due` may be taken at `now` on this kind of frame: a movie frame
/// waits (the next present asks again) until the cap, past which the dump is taken anyway.
pub(crate) fn timed_may_dump(movie: bool, due: f64, now: f64, cap: f64) -> bool {
    !movie || now >= due + cap
}

/// `VICTORY_DUMP_AT=world`: a world-sized frame whose G-buffer ran and that is no movie frame (a
/// proxy for "G-buffer >= 20 % non-zero": the dump's `passes.md` gives the real percentage).
pub(crate) fn world_ready(frame_work: u64, min_work: u64, movie: bool, deferred: bool) -> bool {
    !movie && deferred && frame_work >= min_work
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_movie_frame_waits_until_the_cap_and_a_world_frame_needs_its_gbuffer() {
        assert_eq!(name_kind("PS_BinkNoAlpha"), (true, false));
        assert_eq!(name_kind("PS_DeferredTextured_X"), (false, true));
        assert!(timed_may_dump(false, 75.0, 75.1, 20.0));
        assert!(!timed_may_dump(true, 75.0, 80.0, 20.0));
        assert!(timed_may_dump(true, 75.0, 95.0, 20.0));
        assert!(world_ready(300, 200, false, true));
        assert!(!world_ready(300, 200, true, true));
        assert!(!world_ready(300, 200, false, false));
        assert!(!world_ready(100, 200, false, true));
    }
}
