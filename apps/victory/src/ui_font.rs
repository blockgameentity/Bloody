//! `victory ui-font [dir]`: turns a `VICTORY_UI_FONT_CAPTURE=1` run's `stream.tee` into the
//! title's Scaleform movies under `<dir>/movies/` and lists the fonts in them.
//! `<dir>` defaults to `<cache>/ui-font`. The overlay picks the font up from there.

use std::path::PathBuf;

use anyhow::{Context, Result};
use victory_vulkan::overlay::title_font;

pub fn run(dir: Option<PathBuf>) -> Result<()> {
    let dir = dir
        .or_else(title_font::default_dir)
        .context("no cache directory configured")?;
    let names =
        title_font::convert_dir(&dir).with_context(|| format!("{}/stream.tee", dir.display()))?;
    println!(
        "{} movie(s) written to {}",
        names.len(),
        title_font::movies_dir(&dir).display()
    );
    let fonts = title_font::fonts_in(&dir);
    for (movie, f) in &fonts {
        println!(
            "  {movie}: font {:?} glyphs {} em {} bold {} italic {} kerning {}",
            f.name,
            f.glyphs.len(),
            f.em,
            f.bold,
            f.italic,
            f.kerning.len()
        );
    }
    match title_font::choose(&fonts) {
        Some(f) => println!("overlay font: {:?}", f.name),
        None => println!("no font with ASCII outlines (overlay keeps its built-in face)"),
    }
    Ok(())
}
