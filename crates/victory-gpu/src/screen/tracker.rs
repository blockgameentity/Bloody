//! The start-screen decision as a pure state machine over presented frames.
//!
//! A frame's pixel shaders alone cannot tell the start screen from a loading
//! screen: both are a flat page whose only content is Scaleform prompts drawn
//! with the vertex-colour shaders (`FVertexCxformEAlpha`) and the composite,
//! and the loading screen's spinner is a prompt-style shape too. So the
//! shader signature is only the precondition, and three facts of the title's
//! own state decide:
//!
//! 1. **It must hold.** The signature has to be on screen for
//!    [`ENTER_FRAMES`] presented frames and [`ENTER_MS`] of wall time in a row
//!    (any other frame restarts the count), so a screen that shows it for a
//!    moment between other draws never reads as the start screen.
//! 2. **The title must not be loading.** A loading screen is the title
//!    streaming a level: DirectStorage moves hundreds of MiB/s while it is up
//!    (`ov2`: 1.3 -> 4.8 GiB in 6 s). Above [`LOADING_MIB_S`] over the last
//!    [`IO_WINDOW_MS`] no frame is the start screen.
//! 3. **The start screen ends when the player engages.** It is the screen
//!    that waits for PLAYER (A): a confirm press delivered to the title while
//!    it is shown records the screen's draw-count fingerprint (the range of
//!    draws per frame it showed). From then on a frame is the start screen
//!    only if its draw count is inside that range, so the loading screen the
//!    press leads to (other prompts, a spinner) stays hidden even when it binds
//!    the very same shaders, while a press the title dropped (prompts still
//!    fading in) leaves the start screen as it was.
//!
//! Exit is fast ([`EXIT_FRAMES`] other frames). A frame that bound no pixel
//! shader at all (the title re-presented without re-binding) changes nothing.

use super::Screen;

/// Consecutive presented frames with the start-screen signature before it shows.
pub const ENTER_FRAMES: u32 = 20;
/// ... and wall time they must span.
pub const ENTER_MS: u64 = 400;
/// Consecutive frames without it before it is gone.
pub const EXIT_FRAMES: u32 = 3;
/// DirectStorage output above this many MiB/s means the title is loading.
pub const LOADING_MIB_S: u64 = 48;
/// Window the read rate is measured over.
pub const IO_WINDOW_MS: u64 = 1000;
/// Frames of draw counts kept for the start screen's fingerprint.
const FINGERPRINT_FRAMES: usize = 32;

/// What one presented frame showed, as the recorder and the HLE saw it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameObs {
    /// Milliseconds since some fixed start (monotonic).
    pub t_ms: u64,
    /// Any pixel shader was bound.
    pub bound: bool,
    /// The frame has the start-screen signature (prompt shaders, nothing foreign).
    pub title_sig: bool,
    /// The frame bound a pixel shader only the escape menu draws.
    pub pause_sig: bool,
    /// Draws recorded in the frame.
    pub draws: u64,
    /// Running total of bytes DirectStorage wrote into title memory.
    pub io_bytes: u64,
    /// Confirm presses (A, Enter) the title received since the previous frame.
    pub confirms: u32,
}

/// Why the tracker shows what it shows (for `VICTORY_SCREEN_LOG` and tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    None,
    Holding,
    Loading,
    NotFingerprint,
    Title,
    Pause,
}

#[derive(Debug, Default)]
pub struct Tracker {
    shown: Option<Screen>,
    run_frames: u32,
    run_start_ms: u64,
    other_frames: u32,
    /// Draw counts of the current signature run (newest last).
    recent: Vec<u64>,
    /// `(min, max)` draws of the start screen the player engaged on.
    engaged: Option<(u64, u64)>,
    /// `(t_ms, io_bytes)` samples, oldest first.
    io: Vec<(u64, u64)>,
    pub reason: Option<Reason>,
}

impl Tracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// The screen currently shown.
    pub fn shown(&self) -> Option<Screen> {
        self.shown
    }

    /// The engaged start screen's draw range, once the player pressed confirm on it.
    pub fn engaged(&self) -> Option<(u64, u64)> {
        self.engaged
    }

    /// MiB/s DirectStorage wrote over the last [`IO_WINDOW_MS`].
    pub fn io_mib_s(&self) -> u64 {
        let (Some(first), Some(last)) = (self.io.first(), self.io.last()) else {
            return 0;
        };
        let dt = last.0.saturating_sub(first.0).max(1);
        let bytes = last.1.saturating_sub(first.1);
        // Less than a quarter window of samples: scale over the full window so
        // one early burst does not read as a huge rate.
        (bytes.saturating_mul(1000) / dt.max(IO_WINDOW_MS / 4)) >> 20
    }

    fn note_io(&mut self, t: u64, bytes: u64) {
        self.io.push((t, bytes));
        let keep_from = t.saturating_sub(IO_WINDOW_MS);
        let first_kept = self.io.iter().position(|s| s.0 >= keep_from).unwrap_or(0);
        // Keep one sample at or before the window start so the rate spans it.
        self.io.drain(..first_kept.saturating_sub(1));
    }

    fn fingerprint_holds(&self, draws: u64) -> bool {
        self.engaged.is_none_or(|(lo, hi)| (lo..=hi).contains(&draws))
    }

    /// Folds one presented frame in; returns the screen now shown.
    pub fn frame(&mut self, f: FrameObs) -> Option<Screen> {
        self.note_io(f.t_ms, f.io_bytes);
        // A confirm on the start screen: remember what it looked like.
        if f.confirms > 0 && self.shown == Some(Screen::Title) && self.engaged.is_none() {
            let lo = self.recent.iter().copied().min().unwrap_or(f.draws);
            let hi = self.recent.iter().copied().max().unwrap_or(f.draws);
            self.engaged = Some((lo.min(f.draws), hi.max(f.draws)));
        }
        if f.pause_sig {
            self.other_frames = 0;
            self.shown = Some(Screen::Pause);
            self.reason = Some(Reason::Pause);
            return self.shown;
        }
        if !f.bound {
            return self.shown;
        }
        let loading = self.io_mib_s() >= LOADING_MIB_S;
        let candidate = f.title_sig && !loading && self.fingerprint_holds(f.draws);
        if candidate {
            if self.run_frames == 0 {
                self.run_start_ms = f.t_ms;
                self.recent.clear();
            }
            self.run_frames = self.run_frames.saturating_add(1);
            self.recent.push(f.draws);
            if self.recent.len() > FINGERPRINT_FRAMES {
                self.recent.remove(0);
            }
            self.other_frames = 0;
            let held = self.run_frames >= ENTER_FRAMES && f.t_ms.saturating_sub(self.run_start_ms) >= ENTER_MS;
            if held || self.shown == Some(Screen::Title) {
                self.shown = Some(Screen::Title);
                self.reason = Some(Reason::Title);
            } else {
                self.reason = Some(Reason::Holding);
            }
        } else {
            self.run_frames = 0;
            self.other_frames = self.other_frames.saturating_add(1);
            self.reason = Some(if !f.title_sig {
                Reason::None
            } else if loading {
                Reason::Loading
            } else {
                Reason::NotFingerprint
            });
            // Loading or a different screen behind the same shaders: at once.
            let at_once = f.title_sig;
            if at_once || self.other_frames >= EXIT_FRAMES {
                self.shown = None;
            }
        }
        self.shown
    }
}

#[cfg(test)]
#[path = "tracker_tests.rs"]
mod tests;
