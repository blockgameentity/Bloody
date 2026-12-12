//! The title's own controller glyphs for the overlay, rendered from its
//! `platform_xbsx/input_icons.gfx` (exports `platform_xbsx.input_icons.Main_Button_N`).
//!
//! The movie comes from the user's cache (`<cache>/ui-font/movies/`, written by
//! `victory ui-font` from a `VICTORY_UI_FONT_CAPTURE=1` run, see `title_font`);
//! the game's archives are encrypted RPF9 that only the title itself opens, so
//! the captured copy is the source. Nothing here is committed: without the
//! cache the overlay keeps the CC0 set in `assets/input-prompts/`.

use std::path::Path;

use super::swf_movie::{self, Movie};
use super::swf_render::{self, Image};

/// Export-name stem of the icons.
const STEM: &str = "input_icons.Main_Button_";

/// `Main_Button_N` -> the overlay's sprite name (`xbox/<name>`), from rendering
/// every symbol and reading it (contact sheet `target/overlay-renders/
/// input_icons.png`, see the test). The title's own table (ActionScript in the
/// prompt widget) is not decoded; this is the evidence-based mapping.
pub const XBOX_MAP: &[(u32, &str)] = &[
    // Row 1 of the sheet: the d-pad, the highlighted arm in white.
    (4, "dpad_up"),
    (5, "dpad_down"),
    (6, "dpad_left"),
    (7, "dpad_right"),
    (8, "dpad"),
    (9, "dpad_all"),
    (10, "dpad_up_down"),
    (11, "dpad_left_right"),
    // Left stick: an L disc with the direction arrows; 16 is the pressed (click) form.
    (12, "left_stick_up"),
    (13, "left_stick_down"),
    (14, "left_stick_left"),
    (15, "left_stick_right"),
    (16, "left_stick_click"),
    (17, "left_stick"),
    (18, "left_stick_up_down"),
    (19, "left_stick_left_right"),
    (20, "left_stick_rotate"),
    // Right stick, same order.
    (21, "right_stick_up"),
    (22, "right_stick_down"),
    (23, "right_stick_left"),
    (24, "right_stick_right"),
    (25, "right_stick_click"),
    (26, "right_stick"),
    (27, "right_stick_up_down"),
    (28, "right_stick_left_right"),
    (29, "right_stick_rotate"),
    // Face buttons (white disc, black letter), bumpers and triggers (letter tabs), Menu, View.
    (30, "a"),
    (31, "b"),
    (32, "x"),
    (33, "y"),
    (34, "lb"),
    (35, "lt"),
    (36, "rb"),
    (37, "rt"),
    (38, "menu"),
    (39, "view"),
    // 58 / 59: the sticks with the ring arrow drawn from the other end (20 / 29).
    (58, "left_stick_rotate_alt"),
    (59, "right_stick_rotate_alt"),
];

/// Finds the converted movie that holds the input icons in `movies` (a directory of `.gfx`).
pub fn find_movie(movies: &Path) -> Option<Movie> {
    let mut files: Vec<_> = std::fs::read_dir(movies).ok()?.flatten().map(|e| e.path()).collect();
    files.sort();
    files.into_iter().find_map(|f| {
        let bytes = std::fs::read(&f).ok()?;
        // Cheap test before a full parse.
        bytes.windows(STEM.len()).any(|w| w == STEM.as_bytes()).then_some(())?;
        let m = swf_movie::parse(&bytes)?;
        m.exports.iter().any(|(_, n)| n.contains(STEM)).then_some(m)
    })
}

/// Every `Main_Button_N` of `movie`, sorted by N.
pub fn buttons(movie: &Movie) -> Vec<(u32, u16)> {
    let mut v: Vec<(u32, u16)> = movie
        .exports
        .iter()
        .filter_map(|(id, n)| Some((n.split(STEM).nth(1)?.parse().ok()?, *id)))
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Renders button `n` with its longer side `size` px.
pub fn render_button(movie: &Movie, n: u32, size: u32) -> Option<Image> {
    let id = buttons(movie).into_iter().find(|b| b.0 == n)?.1;
    swf_render::render(movie, id, size, 1)
}

/// The mapped glyphs as `(sprite name, image)`, e.g. `("xbox/a", ..)`.
pub fn sprites(movie: &Movie, size: u32) -> Vec<(String, Image)> {
    XBOX_MAP
        .iter()
        .filter_map(|&(n, name)| Some((format!("xbox/{name}"), render_button(movie, n, size)?)))
        .collect()
}

/// Bumped when rendering changes, so stale cached PNGs are not reused.
const RENDER_VERSION: u32 = 1;

/// The title's glyphs at `size` px from `<ui_font_dir>/glyphs-<size>-v<N>/xbox/*.png`,
/// rendered from the captured movie (and written there) on first use. Empty when
/// the user's cache holds no `input_icons` movie.
pub fn cached_sprites(ui_font_dir: &Path, size: u32) -> Vec<(String, Image)> {
    let dir = ui_font_dir.join(format!("glyphs-{size}-v{RENDER_VERSION}"));
    let stamp = dir.join("complete");
    if stamp.exists() {
        let read: Vec<_> = XBOX_MAP
            .iter()
            .filter_map(|&(_, name)| {
                let img = super::cpu_ref::read_png_rgba(&dir.join("xbox").join(format!("{name}.png")))?;
                Some((format!("xbox/{name}"), img))
            })
            .collect();
        if read.len() == XBOX_MAP.len() {
            return read;
        }
    }
    let Some(movie) = find_movie(&super::title_font::movies_dir(ui_font_dir)) else {
        return Vec::new();
    };
    let all = sprites(&movie, size);
    let mut ok = true;
    for (name, img) in &all {
        let path = dir.join(format!("{name}.png"));
        ok &= super::cpu_ref::write_png(&path, img.width, img.height, &img.rgba).is_ok();
    }
    if ok && all.len() == XBOX_MAP.len() {
        let _ = std::fs::write(&stamp, b"");
    }
    all
}

#[cfg(test)]
#[path = "title_glyphs_tests.rs"]
mod tests;
