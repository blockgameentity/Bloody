//! The overlay's image sprites: controller diagrams and button glyphs.
//!
//! Xbox glyphs: the title's own, rendered from its `input_icons.gfx` captured in
//! the user's cache (`victory_vulkan::overlay::title_glyphs`), when present.
//! Committed fallback (and the PlayStation style): the CC0 Xbox Series / PS5 set in
//! `assets/input-prompts/` (see its README), embedded in the binary.
//! Preferred when present and local-only (never committed): PNGs the user
//! extracted from the title, in `<cache>/victory/ui-glyphs/<set>/<name>.png`
//! (`xbox/a.png`, `ps5/diagram.png`, ...), which override the embedded ones
//! name by name.

use std::path::PathBuf;

use victory_vulkan::overlay::{SpriteImage, SpriteSheet, install_sprites, title_glyphs};

macro_rules! embed {
    ($set:literal: $($n:literal),* $(,)?) => {
        &[$(
            (concat!($set, "/", $n), include_bytes!(concat!("../../../assets/input-prompts/", $set, "/", $n, ".png")) as &[u8])
        ),*]
    };
}

const XBOX: &[(&str, &[u8])] = embed!("xbox": "a", "b", "x", "y", "lb", "rb", "lt", "rt", "left_stick_click", "right_stick_click",
    "dpad", "dpad_up", "dpad_down", "dpad_left", "dpad_right", "menu", "view", "share", "diagram");
const PS5: &[(&str, &[u8])] = embed!("ps5": "cross", "circle", "square", "triangle", "l1", "r1", "l2", "r2", "left_stick_click",
    "right_stick_click", "dpad", "dpad_up", "dpad_down", "dpad_left", "dpad_right", "options", "share", "touch_pad", "diagram");

struct Decoded {
    name: String,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

fn decode(name: &str, bytes: &[u8]) -> Option<Decoded> {
    let mut dec = png::Decoder::new(bytes);
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = dec.read_info().ok()?;
    let mut buf = vec![0; r.output_buffer_size()];
    let info = r.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => buf.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf.as_chunks::<2>().0.iter().flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::Indexed => return None,
    };
    Some(Decoded { name: name.to_string(), w: info.width, h: info.height, rgba })
}

/// Size the title's glyphs are rendered at (longer side, px): a 4K prompt is ~64 px.
const TITLE_GLYPH_PX: u32 = 96;

/// `<cache>/ui-font` (the captured movies), as `title_font` finds it.
fn title_glyph_dir() -> Option<PathBuf> {
    victory_vulkan::overlay::title_font::default_dir()
}

fn glyph_dir() -> Option<PathBuf> {
    Some(crate::ui_font::user_base()?.join("ui-glyphs"))
}

/// Decodes the embedded set, lets local files override it, packs and installs
/// the sheet. Returns how many sprites came from the local directory.
pub fn install() -> usize {
    let mut all: Vec<Decoded> = XBOX.iter().chain(PS5).filter_map(|(n, b)| decode(n, b)).collect();
    // The title's own Xbox glyphs (rendered from its captured `input_icons.gfx`) replace the CC0 ones.
    let title = title_glyph_dir().map(|d| title_glyphs::cached_sprites(&d, TITLE_GLYPH_PX)).unwrap_or_default();
    if !title.is_empty() {
        tracing::info!(count = title.len(), "overlay: the title's own controller glyphs (input_icons.gfx)");
    }
    for (name, img) in title {
        all.retain(|x| x.name != name);
        all.push(Decoded { name, w: img.width, h: img.height, rgba: img.rgba });
    }
    let mut local = 0;
    if let Some(dir) = glyph_dir() {
        for set in ["xbox", "ps5"] {
            let Ok(rd) = std::fs::read_dir(dir.join(set)) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                let (Some(stem), Some("png")) = (p.file_stem().and_then(|s| s.to_str()), p.extension().and_then(|s| s.to_str())) else {
                    continue;
                };
                let name = format!("{set}/{stem}");
                if let Some(d) = std::fs::read(&p).ok().and_then(|b| decode(&name, &b)) {
                    all.retain(|x| x.name != name);
                    all.push(d);
                    local += 1;
                }
            }
        }
    }
    let imgs: Vec<SpriteImage<'_>> = all
        .iter()
        .map(|d| SpriteImage { name: d.name.clone(), width: d.w, height: d.h, rgba: &d.rgba })
        .collect();
    install_sprites(SpriteSheet::pack(&imgs));
    local
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_embedded_image_decodes_and_the_sheet_holds_them_all() {
        let all: Vec<_> = XBOX.iter().chain(PS5).map(|(n, b)| (n, decode(n, b))).collect();
        for (n, d) in &all {
            let d = d.as_ref().unwrap_or_else(|| panic!("{n} does not decode"));
            assert_eq!(d.rgba.len(), (d.w * d.h * 4) as usize, "{n}");
        }
        let imgs: Vec<_> = all
            .iter()
            .map(|(_, d)| d.as_ref().unwrap())
            .map(|d| SpriteImage { name: d.name.clone(), width: d.w, height: d.h, rgba: &d.rgba })
            .collect();
        let s = SpriteSheet::pack(&imgs);
        assert_eq!(s.len(), XBOX.len() + PS5.len());
        assert!(s.get("xbox/diagram").is_some() && s.get("ps5/cross").is_some());
    }
}
