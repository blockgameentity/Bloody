//! Recorded-style frame sequences through the start-screen tracker.
//!
//! The sequences follow the title's flows as the soak saw them (`ov2`,
//! `b91ad4f6`'s `vb-title`): black boot frames (composite only), the intro
//! movie (`PS_BinkNoAlpha`: foreign), the start screen (prompt shaders, a
//! steady draw count, DirectStorage quiet), the player's A, a black fade, the
//! loading screen (prompt shaders again, other draw count, the title streaming
//! 300-500 MiB/s) and the world (foreign).

use super::*;

const MIB: u64 = 1 << 20;

/// Frame kinds of a scripted sequence.
#[derive(Clone, Copy)]
enum K {
    /// Black: composite and blit only (no signature, but shaders bound).
    Black,
    /// A foreign pixel shader (Bink, legal panels, world).
    Foreign,
    /// The start-screen signature with this many draws.
    Sig(u64),
    /// Nothing bound at all (a re-present).
    Quiet,
}

struct Run {
    tr: Tracker,
    t: u64,
    io: u64,
}

impl Run {
    fn new() -> Self {
        Self { tr: Tracker::new(), t: 0, io: 0 }
    }

    /// `n` frames of `k` at 60 fps with the title streaming `mib_s`; returns what each showed.
    fn frames(&mut self, n: usize, k: K, mib_s: u64) -> Vec<Option<Screen>> {
        (0..n).map(|_| self.one(k, mib_s, 0)).collect()
    }

    fn one(&mut self, k: K, mib_s: u64, confirms: u32) -> Option<Screen> {
        self.t += 16;
        self.io += mib_s * MIB * 16 / 1000;
        let (bound, title_sig, draws) = match k {
            K::Black => (true, false, 2),
            K::Foreign => (true, false, 400),
            K::Sig(d) => (true, true, d),
            K::Quiet => (false, false, 0),
        };
        self.tr.frame(FrameObs {
            t_ms: self.t,
            bound,
            title_sig,
            pause_sig: false,
            draws,
            io_bytes: self.io,
            confirms,
        })
    }
}

fn never_title(v: &[Option<Screen>]) -> bool {
    v.iter().all(|s| *s != Some(Screen::Title))
}

#[test]
fn saved_profile_boot_shows_the_start_screen_and_never_the_loading_screen() {
    let mut r = Run::new();
    assert!(never_title(&r.frames(60, K::Black, 200)));
    assert!(never_title(&r.frames(300, K::Foreign, 120))); // intro movie
    assert!(never_title(&r.frames(20, K::Black, 0)));
    // The start screen fades in: shown once it held 20 frames / 400 ms.
    let start = r.frames(120, K::Sig(14), 1);
    assert!(never_title(&start[..ENTER_FRAMES as usize]));
    assert_eq!(start.last(), Some(&Some(Screen::Title)));
    // The player presses A; the title fades to black, then the loading screen.
    assert_eq!(r.one(K::Sig(14), 1, 1), Some(Screen::Title));
    assert_eq!(r.tr.engaged(), Some((14, 14)));
    let fade = r.frames(EXIT_FRAMES as usize, K::Black, 30);
    assert_eq!(fade.last(), Some(&None));
    // Loading screen: same shaders, different draws, quiet *or* streaming.
    assert!(never_title(&r.frames(600, K::Sig(9), 0)));
    assert!(never_title(&r.frames(600, K::Sig(9), 400)));
    assert_eq!(r.tr.reason, Some(Reason::Loading));
    assert!(never_title(&r.frames(600, K::Foreign, 300))); // world
}

#[test]
fn a_loading_screen_before_any_engagement_is_vetoed_by_streaming() {
    let mut r = Run::new();
    let v = r.frames(900, K::Sig(9), 350);
    assert!(never_title(&v));
    assert_eq!(r.tr.reason, Some(Reason::Loading));
    // A short lull inside a load (a slow read batch) does not let it in either:
    // the window still holds the burst.
    assert!(never_title(&r.frames(30, K::Sig(9), 0)));
}

#[test]
fn a_press_the_title_dropped_keeps_the_start_screen() {
    let mut r = Run::new();
    r.frames(60, K::Sig(14), 0);
    assert_eq!(r.tr.shown(), Some(Screen::Title));
    // Draw counts that jitter inside the learned range stay the start screen.
    r.frames(10, K::Sig(15), 0);
    assert_eq!(r.one(K::Sig(15), 0, 1), Some(Screen::Title));
    assert_eq!(r.tr.engaged(), Some((14, 15)));
    let after = r.frames(200, K::Sig(14), 0);
    assert!(after.iter().all(|s| *s == Some(Screen::Title)));
}

#[test]
fn signature_flashing_between_other_frames_never_enters() {
    let mut r = Run::new();
    for _ in 0..200 {
        let a = r.frames(12, K::Sig(9), 0);
        let b = r.frames(2, K::Foreign, 0);
        assert!(never_title(&a) && never_title(&b));
    }
}

#[test]
fn quiet_frames_neither_enter_nor_leave() {
    let mut r = Run::new();
    r.frames(40, K::Sig(14), 0);
    assert_eq!(r.tr.shown(), Some(Screen::Title));
    let q = r.frames(50, K::Quiet, 0);
    assert!(q.iter().all(|s| *s == Some(Screen::Title)));
    // Another screen takes EXIT_FRAMES frames to clear the start screen.
    let gone = r.frames(EXIT_FRAMES as usize, K::Foreign, 0);
    assert_eq!(gone[..EXIT_FRAMES as usize - 1], vec![Some(Screen::Title); EXIT_FRAMES as usize - 1][..]);
    assert_eq!(gone.last(), Some(&None));
}

#[test]
fn entry_needs_wall_time_as_well_as_frames() {
    let mut r = Run::new();
    // 20 frames 1 ms apart: frames enough, time not.
    for _ in 0..ENTER_FRAMES {
        r.t = r.t.saturating_sub(15);
        assert_ne!(r.one(K::Sig(14), 0, 0), Some(Screen::Title));
    }
    let more = r.frames(30, K::Sig(14), 0);
    assert_eq!(more.last(), Some(&Some(Screen::Title)));
}

#[test]
fn back_on_the_engaged_start_screen_after_other_screens_shows_it_again() {
    let mut r = Run::new();
    r.frames(60, K::Sig(14), 0);
    r.one(K::Sig(14), 0, 1);
    r.frames(600, K::Foreign, 300); // a load and the world
    r.frames(120, K::Sig(9), 0); // another loading screen: hidden
    assert_eq!(r.tr.shown(), None);
    // Quit to the start screen: the same fingerprint again.
    let back = r.frames(60, K::Sig(14), 0);
    assert_eq!(back.last(), Some(&Some(Screen::Title)));
}

#[test]
fn read_rate_spans_the_window() {
    let mut r = Run::new();
    r.frames(120, K::Black, 100);
    let rate = r.tr.io_mib_s();
    assert!((90..=110).contains(&rate), "{rate}");
    r.frames(120, K::Black, 0);
    assert_eq!(r.tr.io_mib_s(), 0);
}
