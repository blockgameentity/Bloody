//! The title's own UI font for the overlay: from movies captured in the user's cache.
//!
//! `VICTORY_UI_FONT_CAPTURE=1` tees the bytes the title's Scaleform loader reads into
//! `<cache>/ui-font/stream.tee` (`victory_loader::linux::tee`: `[object u64][n u32][bytes]`
//! records). [`extract_movies`] reassembles the SWF/GFx files in it, [`convert_dir`] writes
//! them to `<cache>/ui-font/movies/` and [`load_atlas`] rasterises the chosen font into the
//! overlay's glyph atlas. Nothing here is committed: only the user's cache holds game data.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::atlas::{GLYPH_COUNT, GlyphAtlas};
use super::swf_font::{Font, parse_movie, plain_movie};

/// Where the converted movies of a capture live.
pub fn movies_dir(dir: &Path) -> PathBuf {
    dir.join("movies")
}

fn is_sig(b: &[u8]) -> bool {
    b.len() == 4 && matches!(&b[..3], b"FWS" | b"CWS" | b"GFX" | b"CFX") && (1..=60).contains(&b[3])
}

/// Walks every tag header: `true` when the stream ends exactly on its `End` tag.
pub fn tags_sound(d: &[u8]) -> bool {
    if d.len() < 14 {
        return false;
    }
    let mut p = 8 + (5 + 4 * (d[8] >> 3) as usize).div_ceil(8) + 4;
    let mut tags = 0;
    while p + 2 <= d.len() {
        let hd = u16::from_le_bytes([d[p], d[p + 1]]);
        let (code, mut l) = (hd >> 6, (hd & 63) as usize);
        p += 2;
        if l == 63 {
            let Some(b) = d.get(p..p + 4) else {
                return false;
            };
            l = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
            p += 4;
        }
        p += l;
        tags += 1;
        if code == 0 {
            return p == d.len() && tags > 1;
        }
    }
    false
}

/// Reassembles the movies of a tee stream: per reading object, a read of exactly the 4
/// signature bytes starts a file, the following reads continue it until the length in its
/// header is reached. Files that do not end on their `End` tag are dropped.
pub fn extract_movies(tee: &[u8]) -> Vec<Vec<u8>> {
    let mut open: HashMap<u64, Vec<u8>> = HashMap::new();
    let mut out = Vec::new();
    let mut p = 0;
    while p + 12 <= tee.len() {
        let obj = u64::from_le_bytes(tee[p..p + 8].try_into().unwrap_or([0; 8]));
        let n = u32::from_le_bytes(tee[p + 8..p + 12].try_into().unwrap_or([0; 4])) as usize;
        let Some(chunk) = tee.get(p + 12..p + 12 + n) else {
            break;
        };
        p += 12 + n;
        let cur = open.entry(obj).or_default();
        if is_sig(chunk) {
            cur.clear();
        }
        if cur.is_empty() && !is_sig(chunk) {
            continue;
        }
        cur.extend_from_slice(chunk);
        if cur.len() >= 8 {
            let len = u32::from_le_bytes([cur[4], cur[5], cur[6], cur[7]]) as usize;
            if cur.len() >= len {
                let file = std::mem::take(cur);
                if let Some(plain) = plain_movie(&file[..len])
                    && tags_sound(&plain)
                {
                    out.push(plain);
                }
            }
        }
    }
    out
}

/// Converts `<dir>/stream.tee` to `<dir>/movies/*.gfx`; returns the file names written.
pub fn convert_dir(dir: &Path) -> std::io::Result<Vec<String>> {
    let tee = std::fs::read(dir.join("stream.tee"))?;
    let mdir = movies_dir(dir);
    std::fs::create_dir_all(&mdir)?;
    let mut names = Vec::new();
    for (i, m) in extract_movies(&tee).iter().enumerate() {
        let name = format!("{i:03}-{}.gfx", m.len());
        std::fs::write(mdir.join(&name), m)?;
        names.push(name);
    }
    Ok(names)
}

/// Every font of every converted movie, with the movie it came from.
pub fn fonts_in(dir: &Path) -> Vec<(String, Font)> {
    let mut v = Vec::new();
    let Ok(rd) = std::fs::read_dir(movies_dir(dir)) else {
        return v;
    };
    let mut files: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    files.sort();
    for f in files {
        if let Ok(bytes) = std::fs::read(&f) {
            let name = f
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            v.extend(
                parse_movie(&bytes)
                    .into_iter()
                    .map(|font| (name.clone(), font)),
            );
        }
    }
    v
}

fn ascii_count(f: &Font) -> usize {
    (0x20u16..=0x7e)
        .filter(|c| {
            f.glyphs
                .get(c)
                .is_some_and(|g| !g.segs.is_empty() || *c == 0x20)
        })
        .count()
}

/// The title's text faces in the order the overlay prefers them (the condensed face of its button prompts first).
const PREFERRED: [&str; 4] = [
    "gta_art_deco_condensed_bold",
    "robin_pro_regular",
    "futura_book",
    "gta_art_deco_regular",
];

/// The font the overlay uses: `VICTORY_UI_FONT_NAME` (substring) if set, else the first of
/// [`PREFERRED`], else the plain
/// (not bold, not italic) font covering most of ASCII.
pub fn choose(fonts: &[(String, Font)]) -> Option<&Font> {
    let want = std::env::var("VICTORY_UI_FONT_NAME")
        .ok()
        .map(|s| s.to_lowercase());
    fonts
        .iter()
        .map(|(_, f)| f)
        .filter(|f| ascii_count(f) >= GLYPH_COUNT - 6)
        .filter(|f| {
            want.as_ref()
                .is_none_or(|w| f.name.to_lowercase().contains(w))
        })
        .max_by_key(|f| {
            std::cmp::Reverse(
                PREFERRED
                    .iter()
                    .position(|p| f.name == *p)
                    .unwrap_or(PREFERRED.len()),
            )
        })
}

/// The title's text face (its menus' list entries and body copy), the body face of the atlas:
/// `VICTORY_UI_BODY_FONT_NAME` (substring) if set, else the first of [`BODY`] that was captured.
pub fn choose_body(fonts: &[(String, Font)]) -> Option<&Font> {
    let want = std::env::var("VICTORY_UI_BODY_FONT_NAME").ok().map(|s| s.to_lowercase());
    let usable = || fonts.iter().map(|(_, f)| f).filter(|f| ascii_count(f) >= GLYPH_COUNT - 6);
    if let Some(w) = want {
        return usable().find(|f| f.name.to_lowercase().contains(&w));
    }
    BODY.iter().find_map(|b| usable().find(|f| f.name == *b))
}

/// Text faces, in order of preference (the legal and settings pages set their entries in the first).
const BODY: [&str; 2] = ["robin_pro_regular", "futura_book"];

/// Builds the overlay atlas from the captured font, `None` when there is no capture.
pub fn load_atlas(dir: &Path, pixel_height: u32) -> Option<GlyphAtlas> {
    let fonts = fonts_in(dir);
    let font = choose(&fonts)?;
    let body = choose_body(&fonts).filter(|b| b.name != font.name);
    let atlas = GlyphAtlas::build_faces(
        pixel_height,
        super::atlas::FontSource::TitleUi(font.name.clone()),
        |ch| super::swf_raster::rasterize(font, ch, pixel_height),
        body.map(|b| move |ch| super::swf_raster::rasterize(b, ch, pixel_height)),
    );
    (atlas.glyph('A').width > 0.0).then_some(atlas)
}

/// The directory `VICTORY_UI_FONT_DIR` or `<cache>/ui-font` from the configured cache.
pub fn default_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("VICTORY_UI_FONT_DIR") {
        return Some(d.into());
    }
    victory_core::Config::load()
        .ok()
        .map(|c| c.cache_dir.join("ui-font"))
}

#[cfg(test)]
mod tests {
    use super::super::swf_font::test_util::*;
    use super::*;

    fn rec(obj: u64, bytes: &[u8]) -> Vec<u8> {
        let mut v = obj.to_le_bytes().to_vec();
        v.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        v.extend_from_slice(bytes);
        v
    }

    #[test]
    fn reassembles_interleaved_streams_into_movies() {
        let m = movie_with(&font2_body(), 48);
        let mut tee = Vec::new();
        tee.extend(rec(1, &m[..4]));
        tee.extend(rec(2, b"junk"));
        tee.extend(rec(1, &m[4..20]));
        tee.extend(rec(2, b"more junk"));
        tee.extend(rec(1, &m[20..]));
        let got = extract_movies(&tee);
        assert_eq!(got, vec![m.clone()]);
        let fonts = parse_movie(&got[0]);
        assert_eq!(fonts[0].name, "TestSans");
        // A cut-off file is dropped.
        let mut cut = Vec::new();
        cut.extend(rec(3, &m[..4]));
        cut.extend(rec(3, &m[4..30]));
        assert!(extract_movies(&cut).is_empty());
    }
}
