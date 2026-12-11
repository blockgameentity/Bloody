//! The one place the overlay's typeface is chosen. Text everywhere goes
//! through the `GlyphAtlas` built here, so swapping the face is a file path:
//!
//! 1. `VICTORY_UI_FONT=<file.ttf>`
//! 2. `~/.cache/victory/fonts/ui.ttf` (where the title's own face is put)
//! 3. a clean neutral sans found on the machine (Inter, Liberation Sans,
//!    DejaVu Sans), else the built-in stroke face.

use std::path::{Path, PathBuf};

use victory_vulkan::overlay::{DEFAULT_PIXEL_HEIGHT, GlyphAtlas, font_ttf};

/// Our own folder for per-user files: `VICTORY_HOME` or `%LOCALAPPDATA%\victory` on Windows, the
/// XDG or home cache's `victory` elsewhere (what `Config` puts its `cache`/`data` below).
pub fn user_base() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        victory_core::config::home_override()
            .or_else(|| std::env::var_os("LOCALAPPDATA").map(|b| PathBuf::from(b).join("victory")))
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .map(|b| b.join("victory"))
    }
}

fn cache_base() -> Option<PathBuf> {
    user_base()
}

/// Fonts Windows ships (Segoe UI is the system UI face), searched after the user's own.
#[cfg(windows)]
fn system_fonts() -> Vec<PathBuf> {
    let root = std::env::var_os("WINDIR")
        .or_else(|| std::env::var_os("SystemRoot"))
        .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    ["segoeui.ttf", "arial.ttf", "tahoma.ttf"]
        .iter()
        .map(|f| root.join("Fonts").join(f))
        .collect()
}

#[cfg(not(windows))]
fn system_fonts() -> Vec<PathBuf> {
    Vec::new()
}

/// Looks for `<store>/*<dir_part>*/<rel>` among the immediate children of `/nix/store`.
fn nix_font(dir_part: &str, rel: &str) -> Option<PathBuf> {
    std::fs::read_dir("/nix/store")
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().contains(dir_part))
        .map(|e| e.path().join(rel))
        .find(|p| p.is_file())
}

/// The font file the overlay will use, if any.
pub fn find_font() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VICTORY_UI_FONT").map(PathBuf::from)
        && p.is_file()
    {
        return Some(p);
    }
    if let Some(p) = cache_base().map(|b| b.join("fonts").join("ui.ttf"))
        && p.is_file()
    {
        return Some(p);
    }
    for p in [
        "/usr/share/fonts/truetype/inter/InterVariable.ttf",
        "/usr/share/fonts/TTF/Inter-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ] {
        if Path::new(p).is_file() {
            return Some(p.into());
        }
    }
    if let Some(p) = system_fonts().into_iter().find(|p| p.is_file()) {
        return Some(p);
    }
    nix_font("-inter-", "share/fonts/truetype/InterVariable.ttf")
        .or_else(|| nix_font("liberation-fonts-", "share/fonts/truetype/LiberationSans-Regular.ttf"))
        .or_else(|| nix_font("dejavu-fonts-", "share/fonts/truetype/DejaVuSans.ttf"))
}

fn stamp(font: &Path) -> String {
    let meta = std::fs::metadata(font).ok();
    let len = meta.as_ref().map_or(0, |m| m.len());
    let mtime = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    // FNV-1a over path + size + mtime: a changed font or path misses the cache.
    let mut h = 0xcbf29ce484222325u64;
    for b in font.to_string_lossy().bytes().chain(len.to_le_bytes()).chain(mtime.to_le_bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// The overlay atlas: the chosen font, cached on disk, else the built-in face.
pub fn load_overlay_atlas() -> GlyphAtlas {
    let dir = cache_base().map(|b| b.join("overlay"));
    // The title's own face (`victory ui-font` after a `VICTORY_UI_FONT_CAPTURE=1`
    // run) beats any TTF stand-in, unless `VICTORY_UI_FONT` names a file.
    if std::env::var_os("VICTORY_UI_FONT").is_none()
        && let Some(a) = victory_vulkan::overlay::title_font::default_dir()
            .and_then(|d| victory_vulkan::overlay::title_font::load_atlas(&d, DEFAULT_PIXEL_HEIGHT))
    {
        tracing::info!("overlay font: the title's own UI font");
        return a;
    }
    if let Some(font) = find_font() {
        let cache = dir.as_ref().map(|d| d.join(format!("overlay-ttf-{}.bin", stamp(&font))));
        if let Some(c) = &cache
            && let Some(a) = GlyphAtlas::load_cache(c, DEFAULT_PIXEL_HEIGHT)
        {
            return a;
        }
        if let Some(a) = font_ttf::build_atlas(&font, DEFAULT_PIXEL_HEIGHT) {
            tracing::info!(font = %font.display(), "overlay font loaded");
            if let Some(c) = &cache {
                let _ = a.save_cache(c);
            }
            return a;
        }
        tracing::warn!(font = %font.display(), "overlay font could not be read; using the built-in face");
    }
    GlyphAtlas::load_or_build(dir.as_deref(), DEFAULT_PIXEL_HEIGHT)
}
