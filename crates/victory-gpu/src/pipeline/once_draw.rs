//! `VICTORY_ONCE_DRAW_WAIT` (default on, `=0` = old; runtime, no warm): a draw the title makes once waits for its pipeline as a compute bind does.
//!
//! **The loss.** Submissions wait for graphics pipelines out of one small share a frame (`draw_wait`, 50 ms). w382 used it up and dropped 16 draws. A
//! draw of the scene is made again a frame later; one that bakes a texture (skin, decorations, a cached shadow map) is not. `bind_wait` knows
//! the decoration bakes by name; the target tells the others.
//!
//! **The rule.** A pass draws "once" when its target is not shaped like the output (the scene and its half, quarter ... sizes are) and has not been
//! drawn into for [`STEADY`] frames in a row. A pipeline missing in such a pass is waited for up to `VICTORY_COMPUTE_BIND_WAIT_MS`, warm book or
//! not, with a budget of its own for waits that brought nothing (`bind_wait::wait_drawn`, counters `once_draw_wait.*`). A target that every
//! frame draws counts as "once" for its first [`STEADY`] frames too: nothing tells the two apart that early, so a load waits there.
//!
//! **What is still lost is named:** the first [`NAMED`] binds whose draws ran without a pipeline are logged, and kept as
//! `lost_draw.at.<programs>.<w>x<h>.f<frame>.<once|again>` = draws (the soak's `lost draws` line). `lost_draw.{once,again}` count all draws.

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk::Handle as _;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_vulkan::stream::Command;

use super::draw_state::Shaders;
use crate::compute_hooks::Switch;

/// Frames in a row after which a target is one every frame draws. A character's bakes go through one scratch target for some frames.
const STEADY: u64 = 120;
/// Frames a target may be left out and still count as drawn in a row (`frame::current` counts the title's waits, not its frames).
const GAP: u64 = 8;
/// Targets remembered before the old ones go.
const MOST: usize = 4096;
const NAMED: usize = 32;

pub(super) static ON: Switch = Switch::new("VICTORY_ONCE_DRAW_WAIT", None);

/// The pass a draw is in.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Pass {
    size: (u32, u32),
    pub(super) once: bool,
}

#[derive(Clone, Copy)]
struct Seen {
    first: u64,
    last: u64,
}

#[derive(Default)]
struct Book(FxHashMap<u64, Seen>);

impl Book {
    /// `image` is drawn into in `frame`: whether it is not one every frame draws.
    fn opened(&mut self, image: u64, frame: u64) -> bool {
        if self.0.len() >= MOST && !self.0.contains_key(&image) {
            self.0.retain(|_, s| s.last + GAP >= frame);
        }
        let s = self.0.entry(image).or_insert(Seen { first: frame, last: frame });
        if frame > s.last + GAP {
            s.first = frame;
        }
        s.last = s.last.max(frame);
        s.last - s.first < STEADY
    }
}

/// Whether `size` has the output's shape, to a pixel: the scene's targets and their smaller copies.
fn output_shaped((w, h): (u32, u32), (out_w, out_h): (u32, u32)) -> bool {
    let (a, b) = (u64::from(w) * u64::from(out_h), u64::from(h) * u64::from(out_w));
    w.min(h) >= 16 && a.abs_diff(b) <= u64::from(out_w.max(out_h))
}

/// The pass `command` opens on the submitting thread.
pub(super) fn opened(command: &Command) -> Option<Pass> {
    static BOOK: Mutex<Option<Book>> = Mutex::new(None);
    let Command::BeginTarget { color, depth, extent, .. } = command else { return None };
    let size = (extent.width, extent.height);
    let image = color.first().or(depth.as_ref()).map_or(0, |(image, ..)| image.as_raw());
    let output = victory_core::output::asked().unwrap_or((3840, 2160));
    let once = ON.on()
        && image != 0
        && !output_shaped(size, output)
        && BOOK.lock().get_or_insert_default().opened(image, crate::frame::current());
    Some(Pass { size, once })
}

/// A bind that came to no pipeline, and the draws recorded under it; filed when it ends.
pub(super) struct Lost {
    shaders: Shaders,
    pass: Pass,
    draws: u64,
}

impl Lost {
    /// `None` for programs a switch leaves out.
    pub(super) fn new(shaders: &Shaders, pass: Option<Pass>) -> Option<Lost> {
        super::skipped_among(shaders).is_none().then(|| Lost { shaders: shaders.clone(), pass: pass.unwrap_or_default(), draws: 0 })
    }

    pub(super) fn saw(&mut self, command: &Command) {
        self.draws += u64::from(super::inject::edges::is_draw(command));
    }
}

impl Drop for Lost {
    fn drop(&mut self) {
        if self.draws != 0 {
            let programs: Vec<&str> = self.shaders.iter().map(|s| s.hash()).collect();
            file(&programs, self.pass, crate::frame::current(), self.draws);
        }
    }
}

static ONCE: AtomicU64 = AtomicU64::new(0);
static AGAIN: AtomicU64 = AtomicU64::new(0);
static AT: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

fn file(programs: &[&str], pass: Pass, frame: u64, draws: u64) {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| crate::counters::register_provider(fields));
    let (total, how) = if pass.once { (&ONCE, "once") } else { (&AGAIN, "again") };
    total.fetch_add(draws, Relaxed);
    let (w, h) = pass.size;
    let mut at = AT.lock();
    if at.len() >= NAMED {
        return;
    }
    let key = format!("{}.{w}x{h}.f{frame}.{how}", programs.join("+"));
    match at.iter_mut().find(|(k, _)| *k == key) {
        Some((_, n)) => *n += draws,
        None => at.push((key, draws)),
    }
    drop(at);
    let programs: Vec<String> = programs.iter().map(|h| victory_shaders::names::label(h)).collect();
    tracing::warn!(?programs, target_size = format_args!("{w}x{h}"), frame, draws, how, "draws are lost: their pipeline was not made in time");
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("lost_draw.once".into(), ONCE.load(Relaxed)));
    out.push(("lost_draw.again".into(), AGAIN.load(Relaxed)));
    out.extend(AT.lock().iter().map(|(k, n)| (format!("lost_draw.at.{k}"), *n)));
}

#[cfg(test)]
pub(super) fn test_named() -> Vec<(String, u64)> {
    let mut out = Vec::new();
    fields(&mut out);
    out
}

#[cfg(test)]
pub(super) fn test_forget() {
    AT.lock().clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scenes_sizes_are_known_by_their_shape() {
        let out = (3840, 2160);
        for size in [(3840, 2160), (2560, 1440), (1280, 720), (320, 180), (80, 45), (60, 34)] {
            assert!(output_shaped(size, out), "{size:?}");
        }
        for size in [(512, 512), (2048, 2048), (1024, 512), (128, 64), (1, 1), (2, 1)] {
            assert!(!output_shaped(size, out), "{size:?}");
        }
        assert!(output_shaped((1720, 720), (3440, 1440)) && !output_shaped((1280, 720), (3440, 1440)));
    }

    #[test]
    fn a_target_every_frame_draws_stops_being_one_drawn_once() {
        let mut b = Book::default();
        assert!((0..STEADY).all(|f| b.opened(1, 1000 + f)));
        assert!(!b.opened(1, 1000 + STEADY));
        assert!(!b.opened(1, 1000 + STEADY + GAP), "a frame or two left out");
        assert!(!b.opened(1, 1000), "a thread that lags");
        assert!(b.opened(2, 1000 + STEADY), "another target");
        assert!(b.opened(1, 1001 + STEADY + 2 * GAP), "left alone for a while: drawn anew");
    }

    #[test]
    fn a_full_book_keeps_the_steady_targets() {
        let mut b = Book::default();
        for f in 0..=STEADY {
            b.opened(7, f);
        }
        for i in 0..MOST as u64 {
            b.opened(100 + i, STEADY - GAP - 1);
        }
        b.opened(99, STEADY);
        assert!(b.0.len() < 10 && !b.opened(7, STEADY));
    }
}
