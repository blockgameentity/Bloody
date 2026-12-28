//! Movie frames and world frames for `VICTORY_DUMP_AT`: a dump taken on a Bink movie frame (the
//! skipped movie's undecoded planes, `modules/bink.rs`) holds no world (b23d at-75: G-buffer 0 %,
//! "lit 64 %" was the movie). A timed dump waits for the next non-movie frame (up to a cap) and
//! `VICTORY_DUMP_AT=world` waits for the first frame whose G-buffer pass ran.

use std::sync::atomic::{AtomicBool, Ordering};
use victory_vulkan::stream::{ClearValue, Command, handles};

/// Per frame: a `PS_Bink*` pixel program was bound / a `PS_Deferred*` one (the G-buffer ran).
static BINK_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static DEFERRED_THIS_FRAME: AtomicBool = AtomicBool::new(false);

// Only the player knows whether decoding was disabled. A skipped movie
// still submits its conversion draw with uninitialized Y/U/V planes.
// Never suppress a mixed playlist, where a looping movie can still play.
static SKIP_ALL_MOVIES: AtomicBool = AtomicBool::new(false);

/// Set by the Bink player wrappers when they select the process-wide policy.
pub fn set_skip_all_movies(all: bool) {
    SKIP_ALL_MOVIES.store(all, Ordering::Relaxed);
}

/// Whether the process-wide skip-all-movies policy is enabled.
pub fn skip_all_movies() -> bool {
    SKIP_ALL_MOVIES.load(Ordering::Relaxed)
}

fn skip_conversion(all: bool, stage: &str, name: Option<&str>) -> bool {
    all && stage == "pixel" && name.is_some_and(|s| name_kind(s).0)
}

pub(crate) fn skipped_movie(shaders: &[std::sync::Arc<crate::pipeline::Shader>]) -> Option<&str> {
    let all = SKIP_ALL_MOVIES.load(Ordering::Relaxed);
    if !all { return None; }
    shaders.iter().find(|s| s.stage == "pixel" &&
        skip_conversion(all, s.stage, victory_shaders::names::short_ref(s.hash())))
        .map(|s| s.hash())
}

/// A skipped conversion leaves the movie surface uninitialized (or opaque black)
/// instead of decoded video. Clear single-RT, depthless movie conversion surfaces
/// (both `R8G8B8A8_SRGB` and `R8G8B8A8_UNORM`, downscaled or upscaled) to
/// transparent black `[0.0; 4]` so RGB is solid black behind credits (no raw VRAM
/// garbage) and alpha is 0 so later UI overlays never cover the 3D scene.
pub(crate) fn after_quad(this: crate::object::This, count: u32, instances: u32) {
    if !SKIP_ALL_MOVIES.load(Ordering::Relaxed) || instances != 1 || !matches!(count, 3 | 4 | 6) {
        return;
    }
    let draw = crate::pipeline::draw_state::snapshot(this);
    let Some((_, shaders)) = &draw.bind else { return };
    if skipped_movie(shaders).is_none() {
        return;
    }
    // The movie conversion table has its three planar SRVs in slots 1..=3.
    let table = crate::list::roots::parameters_in(this, false)
        .into_iter().find(|&(root, _)| root == 0).map(|(_, addr)| addr);
    let planes = table.map_or([None; 3], |table| {
        [1, 2, 3].map(|slot| {
            use crate::descriptor::View;
            let (view, texture) = crate::descriptor::live::view_and_texture(table.checked_add(slot * 32)?)?;
            let desc = match view {
                View::Placed(false, words, _) => crate::resource::ResourceDesc::from_words(words),
                View::Shader(..) => texture?.1,
                _ => return None,
            };
            let (dim, fmt, width, height, _, _) = desc.shape_summary();
            (dim == 3 && matches!(fmt, 60 | 61)).then_some((width, height))
        })
    });
    let Some(mut list) = crate::list::vulkan(this) else { return };
    if let Some(clear) = movie_clear(list.stream().commands(), planes) {
        list.stream_mut().push(clear);
    } else {
        static MISSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = MISSED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let opening = list.stream().commands().iter().rev().find(|c| matches!(c,
                Command::BeginTarget { .. } | Command::BeginRendering { .. } | Command::EndRendering
            )).map(|c| match c {
                Command::BeginTarget { color, depth, extent, .. } => format!(
                    "BeginTarget(colors={} fmt={:?} depth={} {}x{})",
                    color.len(),
                    color.first().map(|(_, _, f)| handles::format_bits(*f)),
                    depth.is_some(),
                    extent.width,
                    extent.height
                ),
                Command::BeginRendering { .. } => "BeginRendering".to_owned(),
                Command::EndRendering => "EndRendering".to_owned(),
                _ => String::new(),
            });
            tracing::warn!(
                n, count, has_table = table.is_some(), ?planes, ?opening,
                "skipped movie conversion draw did not match clearable target"
            );
        }
    }
}

fn is_movie_target_format(fmt: i32) -> bool {
    fmt == victory_vulkan::format::numbers::r8g8b8a8_srgb()
        || fmt == victory_vulkan::format::numbers::r8g8b8a8_unorm()
}

fn movie_clear(commands: &[Command], planes: [Option<(u64, u32)>; 3]) -> Option<Command> {
    let opening = commands.iter().rev().find(|c| matches!(c,
        Command::BeginTarget { .. } | Command::BeginRendering { .. } | Command::EndRendering
    ))?;
    let Command::BeginTarget { color, depth: None, .. } = opening else { return None };
    let &[(image, _, format)] = color.as_slice() else { return None };
    if !is_movie_target_format(handles::format_bits(format)) {
        return None;
    }
    // b77 frame 6298 scales 1440p video into a square 512px intermediate;
    // smaller movies can also upscale into a 2560x1440 target.
    // Validate the 4:2:0 layout against luma, independently of output scaling.
    let [Some(u), Some((width, height)), Some(v)] = planes else { return None };
    let half = (width.div_ceil(2), height.div_ceil(2));
    if u != half || v != half {
        return None;
    }
    Some(Command::ClearTarget { image, format, value: ClearValue::Color([0.0; 4]), area: None })
}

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
        if let Some((bink, deferred)) = victory_shaders::names::short_ref(hash).map(name_kind) {
            // Even when conversion is skipped, a movie-only frame is unsuitable for a world dump.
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
    fn skipped_conversion_clears_only_the_open_movie_surface() {
        let begin = |fmt| Command::BeginTarget {
            color: vec![(handles::image(17), handles::image_view(18), handles::format(fmt))],
            depth: None,
            extent: handles::extent(1280, 720),
            clear: [0., 0., 0., 1.],
        };
        let planes = [Some((640, 360)), Some((1280, 720)), Some((640, 360))];
        let Some(Command::ClearTarget { image, value: ClearValue::Color(color), .. }) =
            movie_clear(&[begin(43)], planes) else { panic!("missing movie clear") };
        assert_eq!(handles::image_raw(image), 17);
        assert_eq!(color, [0.; 4]);
        let scaled = [Some((1280, 720)), Some((2560, 1440)), Some((1280, 720))];
        let mut square = begin(43);
        if let Command::BeginTarget { extent, .. } = &mut square {
            *extent = handles::extent(512, 512);
        }
        assert!(movie_clear(&[square], scaled).is_some());
        // R8G8B8A8_UNORM (37) movie targets (e.g. PS_BinkNoAlpha in bink-diag) must clear too.
        let Some(Command::ClearTarget { image, value: ClearValue::Color(color), .. }) =
            movie_clear(&[begin(37)], planes) else { panic!("missing UNORM movie clear") };
        assert_eq!(handles::image_raw(image), 17);
        assert_eq!(color, [0.; 4]);
        // Upscaled 4:2:0 movies (e.g. 640x360 -> 1280x720) must clear too.
        assert!(movie_clear(&[begin(43)], [Some((320, 180)), Some((640, 360)), Some((320, 180))]).is_some());
        assert!(movie_clear(&[begin(37)], [Some((960, 540)), Some((1920, 1080)), Some((960, 540))]).is_some());
        let mut multiple = begin(43);
        if let Command::BeginTarget { color, .. } = &mut multiple {
            color.push((handles::image(19), handles::image_view(20), handles::format(43)));
        }
        assert!(movie_clear(&[multiple], planes).is_none());
        let mut with_depth = begin(43);
        if let Command::BeginTarget { depth, .. } = &mut with_depth {
            *depth = Some((handles::image(21), handles::image_view(22), handles::format(126)));
        }
        assert!(movie_clear(&[with_depth], planes).is_none());
        assert!(movie_clear(&[begin(97)], planes).is_none());
        assert!(movie_clear(&[begin(43), Command::EndRendering], planes).is_none());
        assert!(movie_clear(&[begin(43)], [None, planes[1], planes[2]]).is_none());
        assert!(movie_clear(&[begin(43)], [Some((1920, 1080)), planes[0], planes[2]]).is_none());
    }

    #[test]
    fn only_undecoded_movie_conversions_are_suppressed() {
        let movie = Some("PS_BinkNoAlpha");
        assert!(skip_conversion(true, "pixel", movie));
        assert!(!skip_conversion(false, "pixel", movie));
        assert!(!skip_conversion(true, "vertex", movie));
        assert!(!skip_conversion(true, "pixel", None));
        assert!(!skip_conversion(true, "pixel", Some("PS_DeferredTextured")));
    }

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
