//! Which of the title's screens is on show, from what its frames bound and what
//! the title itself is doing.
//!
//! The PC-port overlay offers a "Video Settings" button only on the title's
//! start screen and in its escape menu. The start screen (black, then a flat
//! dark page whose only content is the bottom-right prompts ACCOUNT PICKER (Y),
//! SCREEN NARRATION (X), PLAYER (A)) draws nothing but the Scaleform
//! vertex-colour shaders and the composite/blit: a frame that binds one of them
//! and *no* pixel shader outside that small set has the start-screen
//! signature. Loading screens have it too (a flat page, a prompt, a spinner),
//! so the signature is only the precondition: [`tracker`] decides from how long
//! it holds, whether the title is streaming (DirectStorage bytes, counted by
//! [`note_title_io`]) and whether the player already engaged the start screen
//! (confirm presses the title received, [`note_confirm`]).
//!
//! Per graphics bind a binary search of a handful of strings, per present one
//! short lock. `VICTORY_SCREEN_LOG=1` logs every presented frame whose shader
//! set or decision changed, with the draw count, read rate and reason.

pub mod tracker;

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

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

/// Scaleform vertex-colour pixel shaders (`FVertexCxformEAlpha`, two
/// permutations): the start screen's prompts. Sorted.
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
/// Any pixel shader was bound.
const SEEN_ANY: u8 = 8;

static THIS_FRAME: AtomicU8 = AtomicU8::new(0);
static SHOWN: AtomicU8 = AtomicU8::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);
static IO_BYTES: AtomicU64 = AtomicU64::new(0);
static CONFIRMS: AtomicU32 = AtomicU32::new(0);
static TRACKER: Mutex<Option<(Instant, tracker::Tracker)>> = Mutex::new(None);
static LOG: Mutex<Option<Log>> = Mutex::new(None);

#[derive(Default)]
struct Log {
    ps: std::collections::BTreeSet<String>,
    vs: std::collections::BTreeSet<String>,
    last: String,
}

pub(crate) fn log_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCREEN_LOG").is_ok_and(|v| v != "0"))
}

fn listed(table: &[&str], hash: &str) -> bool {
    table.binary_search(&hash).is_ok()
}

/// Flag bits for one bound pixel-shader hash.
pub fn bits_of(hash: &str) -> u8 {
    let mut bits = SEEN_ANY;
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

/// Whether a frame's bits are the start-screen signature (prompt shaders, nothing else).
pub fn title_signature(bits: u8) -> bool {
    bits & SEEN_TITLE != 0 && bits & SEEN_FOREIGN == 0
}

/// A draw was recorded.
pub fn note_draw() {
    DRAWS.fetch_add(1, Ordering::Relaxed);
}

/// DirectStorage wrote `bytes` into title memory (the title is streaming).
pub fn note_title_io(bytes: u64) {
    IO_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// The title received a confirm press (A on a pad, Enter on the keyboard's stand-in pad).
pub fn note_confirm() {
    CONFIRMS.fetch_add(1, Ordering::Relaxed);
}

/// Records precomputed pixel-shader flag bits for this frame without iterating shaders
/// or writing the shared atomic once all bits are already set.
#[inline]
pub(crate) fn note_bind_bits(bits: u8) {
    if bits != 0 && (THIS_FRAME.load(Ordering::Relaxed) & bits) != bits {
        THIS_FRAME.fetch_or(bits, Ordering::Relaxed);
    }
}

/// A graphics pipeline with these (stage, hash) shaders was bound.
pub fn note_bind<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>) {
    let log = log_enabled();
    for (stage, hash) in shaders {
        match stage {
            "pixel" => {
                note_bind_bits(bits_of(hash));
                if log {
                    LOG.lock().get_or_insert_with(Log::default).ps.insert(hash.to_owned());
                }
            }
            "vertex" if log => {
                LOG.lock().get_or_insert_with(Log::default).vs.insert(hash.to_owned());
            }
            _ => {}
        }
    }
}

fn code(s: Option<Screen>) -> u8 {
    match s {
        Some(Screen::Title) => 1,
        Some(Screen::Pause) => 2,
        None | Some(Screen::Other) => 0,
    }
}

/// The title presented a frame.
pub fn presented() {
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed);
    let bits = THIS_FRAME.swap(0, Ordering::Relaxed);
    let draws = DRAWS.swap(0, Ordering::Relaxed);
    let confirms = CONFIRMS.swap(0, Ordering::Relaxed);
    let mut guard = TRACKER.lock();
    let (start, tr) = guard.get_or_insert_with(|| (Instant::now(), tracker::Tracker::new()));
    let before = tr.shown();
    let obs = tracker::FrameObs {
        t_ms: start.elapsed().as_millis() as u64,
        bound: bits & SEEN_ANY != 0,
        title_sig: title_signature(bits),
        pause_sig: bits & SEEN_PAUSE != 0,
        draws,
        io_bytes: IO_BYTES.load(Ordering::Relaxed),
        confirms,
    };
    let next = tr.frame(obs);
    SHOWN.store(code(next), Ordering::Relaxed);
    if next != before {
        tracing::info!(
            frame,
            draws,
            io_mib_s = tr.io_mib_s(),
            engaged = ?tr.engaged(),
            reason = ?tr.reason,
            "screen: {before:?} -> {next:?}"
        );
    }
    if log_enabled() {
        let mut lg = LOG.lock();
        let l = lg.get_or_insert_with(Log::default);
        let line = format!("ps={:?} vs={:?} reason={:?}", l.ps, l.vs, tr.reason);
        if line != l.last {
            tracing::info!(frame, draws, confirms, io_mib_s = tr.io_mib_s(), shown = ?next, "screen frame: {line}");
            l.last = line;
        }
        l.ps.clear();
        l.vs.clear();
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
    fn start_screen_signature_is_text_shaders_without_foreign_ones() {
        let _serial = crate::test_serial::lock();
        let frame = |hashes: &[&str]| hashes.iter().fold(0, |b, h| b | bits_of(h));
        // Text + composite + blit: the start screen's signature.
        let start = frame(&["331104cb50a9654b", "5983e7a1cb6cacb2", "697ba77d524272e7", "7ab8b6968e97cdd5"]);
        assert!(title_signature(start));
        // Composite and blit alone (black loading frames): not it.
        assert!(!title_signature(frame(&["331104cb50a9654b", "7ab8b6968e97cdd5"])));
        // The same text next to any other pixel shader (legal panels, art, Bink, world): not it.
        assert!(!title_signature(frame(&["5983e7a1cb6cacb2", "6403c419fd4a4a1b"])));
        assert!(!title_signature(frame(&["5983e7a1cb6cacb2", "ed7294cf31bed49a"])));
        assert_eq!(bits_of("0000000000000000"), SEEN_FOREIGN | SEEN_ANY);
        assert!(!title_signature(0));
    }
}
