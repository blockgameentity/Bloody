//! Which of the title's screens is on show, from the shaders its frame bound.
//!
//! The PC-port overlay offers a "Video Settings" button only on the title's
//! start screen and in its escape menu. The start screen (black, then a flat
//! dark page whose only content is the bottom-right prompts ACCOUNT PICKER (Y),
//! SCREEN NARRATION (X), PLAYER (A)) draws nothing but the Scaleform text
//! shaders and the composite/blit: a frame that binds a text shader and *no*
//! pixel shader outside that small set is the start screen. Legal, first-run,
//! loading art and gameplay frames bind other pixel shaders (panels, art, world)
//! and are not. Each graphics bind costs binary searches of a handful of
//! strings, each present one atomic swap. `VICTORY_SCREEN_LOG=1` logs the
//! (vertex, pixel) hashes of every presented frame whose set changed, the way
//! the tables were found.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use parking_lot::Mutex;

/// The screen kinds the overlay cares about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    /// Legal, first-run setup, loading art, black frames, live gameplay.
    Other,
    /// The title's start screen.
    Title,
    /// The in-game escape / pause menu.
    Pause,
}

/// Scaleform text pixel shaders (`FVertexCxformEAlpha`, two permutations): the
/// start screen's prompts. Sorted.
pub const TITLE_TEXT_PIXEL: &[&str] = &["5983e7a1cb6cacb2", "697ba77d524272e7"];
/// Every pixel shader a start-screen frame may bind (text, `default_ps_tex`
/// composite, `PS_BlitColour`, the blit's unnamed twin). Sorted.
pub const TITLE_ALLOWED_PIXEL: &[&str] = &[
    "331104cb50a9654b",
    "5983e7a1cb6cacb2",
    "697ba77d524272e7",
    "7ab8b6968e97cdd5",
    "a65d3d1c7388e353",
];
/// Sorted pixel-shader hashes only the pause menu draws.
pub const PAUSE_PIXEL: &[&str] = &[];

/// A start-screen text shader was bound.
const SEEN_TITLE: u8 = 1;
const SEEN_PAUSE: u8 = 2;
/// A pixel shader outside [`TITLE_ALLOWED_PIXEL`] was bound.
const SEEN_FOREIGN: u8 = 4;
/// Presented frames without the signal before a screen is considered gone
/// (a frame that rebinds nothing must not make the button flicker).
const HOLD_FRAMES: u8 = 6;

static THIS_FRAME: AtomicU8 = AtomicU8::new(0);
static SHOWN: AtomicU8 = AtomicU8::new(0);
static MISSED: AtomicU8 = AtomicU8::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);
static LOG: Mutex<Option<Log>> = Mutex::new(None);

#[derive(Default)]
struct Log {
    on: bool,
    ps: std::collections::BTreeSet<String>,
    vs: std::collections::BTreeSet<String>,
    last: String,
}

fn log_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCREEN_LOG").is_ok_and(|v| v != "0"))
}

fn listed(table: &[&str], hash: &str) -> bool {
    table.binary_search(&hash).is_ok()
}

/// Flag bits for one bound pixel-shader hash.
pub fn bits_of(hash: &str) -> u8 {
    let mut bits = 0;
    if listed(TITLE_TEXT_PIXEL, hash) {
        bits |= SEEN_TITLE;
    }
    if !listed(TITLE_ALLOWED_PIXEL, hash) {
        bits |= SEEN_FOREIGN;
    }
    if listed(PAUSE_PIXEL, hash) {
        bits |= SEEN_PAUSE;
    }
    bits
}

/// A draw was recorded.
pub fn note_draw() {
    DRAWS.fetch_add(1, Ordering::Relaxed);
}

/// A graphics pipeline with these (stage, hash) shaders was bound.
pub fn note_bind<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>) {
    let log = log_enabled();
    for (stage, hash) in shaders {
        match stage {
            "pixel" => {
                let bits = bits_of(hash);
                if bits != 0 {
                    THIS_FRAME.fetch_or(bits, Ordering::Relaxed);
                }
                if log {
                    LOG.lock().get_or_insert_with(|| Log { on: true, ..Log::default() }).ps.insert(hash.to_owned());
                }
            }
            "vertex" if log => {
                LOG.lock().get_or_insert_with(|| Log { on: true, ..Log::default() }).vs.insert(hash.to_owned());
            }
            _ => {}
        }
    }
}

/// The decision: which screen, given the frame's flag bits (pause wins: the
/// escape menu is drawn over the start-screen-like backdrop shaders).
pub fn decide(bits: u8) -> Option<Screen> {
    if bits & SEEN_PAUSE != 0 {
        Some(Screen::Pause)
    } else if bits & SEEN_TITLE != 0 && bits & SEEN_FOREIGN == 0 {
        Some(Screen::Title)
    } else {
        None
    }
}

/// Folds a finished frame's bits into the shown state; returns it.
pub fn step(shown: Option<Screen>, missed: &mut u8, bits: u8) -> Option<Screen> {
    match decide(bits) {
        Some(s) => {
            *missed = 0;
            Some(s)
        }
        None => {
            *missed = missed.saturating_add(1);
            if *missed >= HOLD_FRAMES { None } else { shown }
        }
    }
}

fn code(s: Option<Screen>) -> u8 {
    match s {
        None => 0,
        Some(Screen::Title) => 1,
        Some(Screen::Pause) => 2,
        Some(Screen::Other) => 0,
    }
}

/// The title presented a frame.
pub fn presented() {
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed);
    let bits = THIS_FRAME.swap(0, Ordering::Relaxed);
    let draws = DRAWS.swap(0, Ordering::Relaxed);
    let prev = match SHOWN.load(Ordering::Relaxed) {
        1 => Some(Screen::Title),
        2 => Some(Screen::Pause),
        _ => None,
    };
    let mut missed = MISSED.load(Ordering::Relaxed);
    let next = step(prev, &mut missed, bits);
    MISSED.store(missed, Ordering::Relaxed);
    SHOWN.store(code(next), Ordering::Relaxed);
    if log_enabled() {
        let mut guard = LOG.lock();
        if let Some(l) = guard.as_mut().filter(|l| l.on) {
            let line = format!("ps={:?} vs={:?}", l.ps, l.vs);
            if line != l.last {
                tracing::info!(frame, draws, shown = ?next, "screen frame: {line}");
                l.last = line;
            }
            l.ps.clear();
            l.vs.clear();
        }
    }
}

/// The screen the last presented frames showed.
pub fn current() -> Screen {
    match SHOWN.load(Ordering::Relaxed) {
        1 => Screen::Title,
        2 => Screen::Pause,
        _ => Screen::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_sorted_for_binary_search() {
        let _serial = crate::test_serial::lock();
        assert!(TITLE_TEXT_PIXEL.windows(2).all(|w| w[0] < w[1]));
        assert!(TITLE_ALLOWED_PIXEL.windows(2).all(|w| w[0] < w[1]));
        assert!(TITLE_TEXT_PIXEL.iter().all(|h| listed(TITLE_ALLOWED_PIXEL, h)));
        assert!(PAUSE_PIXEL.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn pause_outranks_title() {
        let _serial = crate::test_serial::lock();
        assert_eq!(decide(0), None);
        assert_eq!(decide(SEEN_TITLE), Some(Screen::Title));
        assert_eq!(decide(SEEN_TITLE | SEEN_PAUSE), Some(Screen::Pause));
        assert_eq!(decide(SEEN_TITLE | SEEN_FOREIGN), None);
    }

    #[test]
    fn a_screen_is_held_across_quiet_frames_then_dropped() {
        let _serial = crate::test_serial::lock();
        let mut missed = 0;
        let mut shown = step(None, &mut missed, SEEN_TITLE);
        assert_eq!(shown, Some(Screen::Title));
        for _ in 0..HOLD_FRAMES - 1 {
            shown = step(shown, &mut missed, 0);
            assert_eq!(shown, Some(Screen::Title));
        }
        shown = step(shown, &mut missed, 0);
        assert_eq!(shown, None);
        // The signal coming back resets the count.
        shown = step(shown, &mut missed, SEEN_PAUSE);
        assert_eq!(shown, Some(Screen::Pause));
        assert_eq!(missed, 0);
    }

    #[test]
    fn start_screen_is_text_shaders_without_foreign_ones() {
        let _serial = crate::test_serial::lock();
        let frame = |hashes: &[&str]| hashes.iter().fold(0, |b, h| b | bits_of(h));
        // Text + composite + blit: the start screen.
        let start = frame(&["331104cb50a9654b", "5983e7a1cb6cacb2", "697ba77d524272e7", "7ab8b6968e97cdd5"]);
        assert_eq!(decide(start), Some(Screen::Title));
        // Composite and blit alone (black loading frames): not the start screen.
        assert_eq!(decide(frame(&["331104cb50a9654b", "7ab8b6968e97cdd5"])), None);
        // The same text next to any other pixel shader (legal panels, art, world): not it.
        assert_eq!(decide(frame(&["5983e7a1cb6cacb2", "6403c419fd4a4a1b"])), None);
    }

    #[test]
    fn unlisted_hashes_are_foreign_and_not_text() {
        let _serial = crate::test_serial::lock();
        assert_eq!(bits_of("0000000000000000"), SEEN_FOREIGN);
    }
}
