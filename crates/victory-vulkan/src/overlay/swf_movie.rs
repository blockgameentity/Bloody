//! The display side of a SWF/GFx movie: shapes, sprites (their first frame's
//! display list, or a labelled frame's), static text, and exported names.
//!
//! Enough to draw a library symbol such as `Main_Button_10` of the title's
//! `input_icons.gfx` the way its first frame shows it. Actions, buttons,
//! morph shapes, bitmaps and filters are not read.

use std::collections::{BTreeMap, HashMap};

use super::swf_bits::{Cxform, Matrix, Rd, first_tag, tags};
use super::swf_font::{Font, parse_movie};
use super::swf_shape::{self, Shape};

/// One object on a display list.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    pub id: u16,
    pub matrix: Matrix,
    pub cxform: Cxform,
    /// Masks every later depth up to this one.
    pub clip_depth: Option<u16>,
    pub name: Option<String>,
}

/// A sprite: per frame, the display list (depth -> object) as it stands then.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sprite {
    pub frames: Vec<BTreeMap<u16, Placed>>,
    pub labels: Vec<(usize, String)>,
}

/// One run of a static text: font, height (twips), colour, glyph indices with advances.
#[derive(Clone, Debug, PartialEq)]
pub struct TextRun {
    pub font: u16,
    pub height: f32,
    pub color: [u8; 4],
    pub x: f32,
    pub y: f32,
    pub glyphs: Vec<(u32, f32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub bounds: [i32; 4],
    pub matrix: Matrix,
    pub runs: Vec<TextRun>,
}

#[derive(Clone, Debug)]
pub enum Character {
    Shape(Shape),
    Sprite(Sprite),
    Text(Text),
}

#[derive(Clone, Debug, Default)]
pub struct Movie {
    pub characters: HashMap<u16, Character>,
    /// Exported (linkage) names, `ExportAssets` and `SymbolClass` alike.
    pub exports: Vec<(u16, String)>,
    /// Fonts by character id, glyphs in file order (static text indexes them).
    pub fonts: HashMap<u16, Font>,
    /// The root timeline.
    pub root: Sprite,
}

impl Movie {
    /// The character exported as `name` (exact, or the part after the last `:`/`.`).
    pub fn export(&self, name: &str) -> Option<u16> {
        self.exports.iter().find_map(|(id, n)| {
            let short = n.rsplit([':', '.']).next().unwrap_or(n);
            (n == name || short == name).then_some(*id)
        })
    }
}

fn names(body: &[u8]) -> Vec<(u16, String)> {
    let mut r = Rd::new(body, 0);
    let mut out = Vec::new();
    let n = r.u16().unwrap_or(0);
    for _ in 0..n {
        let (Some(id), Some(name)) = (r.u16(), r.cstr()) else { break };
        out.push((id, name));
    }
    out
}

fn place(body: &[u8], v3: bool, list: &mut BTreeMap<u16, Placed>) -> Option<()> {
    let mut r = Rd::new(body, 0);
    let flags = r.u8()?;
    let flags2 = if v3 { r.u8()? } else { 0 };
    let depth = r.u16()?;
    if v3 && (flags2 & 0x08 != 0 || (flags2 & 0x10 != 0 && flags & 0x02 != 0)) {
        r.cstr()?;
    }
    let id = if flags & 0x02 != 0 { Some(r.u16()?) } else { None };
    let matrix = if flags & 0x04 != 0 { Some(r.matrix()?) } else { None };
    let cxform = if flags & 0x08 != 0 { Some(r.cxform(true)?) } else { None };
    if flags & 0x10 != 0 {
        r.u16()?; // ratio
    }
    let name = if flags & 0x20 != 0 { Some(r.cstr()?) } else { None };
    let clip_depth = if flags & 0x40 != 0 { Some(r.u16()?) } else { None };
    let moving = flags & 0x01 != 0;
    match (list.get_mut(&depth), id) {
        (Some(p), new_id) if moving => {
            if let Some(i) = new_id {
                p.id = i;
            }
            if let Some(m) = matrix {
                p.matrix = m;
            }
            if let Some(c) = cxform {
                p.cxform = c;
            }
            if name.is_some() {
                p.name = name;
            }
            if clip_depth.is_some() {
                p.clip_depth = clip_depth;
            }
        }
        (_, Some(i)) => {
            list.insert(
                depth,
                Placed {
                    id: i,
                    matrix: matrix.unwrap_or_default(),
                    cxform: cxform.unwrap_or_default(),
                    clip_depth,
                    name,
                },
            );
        }
        _ => {}
    }
    Some(())
}

/// Plays a tag stream's display-list tags into frames.
fn timeline(stream: &[(u16, &[u8])]) -> Sprite {
    let mut sprite = Sprite::default();
    let mut list = BTreeMap::new();
    for &(code, body) in stream {
        match code {
            4 | 26 | 70 => {
                if code != 4 {
                    let _ = place(body, code == 70, &mut list);
                }
            }
            5 | 28 => {
                let mut r = Rd::new(body, if code == 5 { 2 } else { 0 });
                if let Some(depth) = r.u16() {
                    list.remove(&depth);
                }
            }
            43 => {
                let label = Rd::new(body, 0).cstr().unwrap_or_default();
                sprite.labels.push((sprite.frames.len(), label));
            }
            1 => sprite.frames.push(list.clone()),
            _ => {}
        }
    }
    if sprite.frames.is_empty() || !list.is_empty() && sprite.frames.last() != Some(&list) {
        sprite.frames.push(list);
    }
    sprite
}

fn text(body: &[u8], v2: bool) -> Option<Text> {
    let mut r = Rd::new(body, 2);
    let bounds = r.rect()?;
    let matrix = r.matrix()?;
    let gbits = u32::from(r.u8()?);
    let abits = u32::from(r.u8()?);
    let mut runs = Vec::new();
    let (mut font, mut height, mut color, mut x, mut y) = (0u16, 240.0f32, [0, 0, 0, 255], 0.0f32, 0.0f32);
    loop {
        let flags = r.u8()?;
        if flags == 0 {
            break;
        }
        if flags & 0x08 != 0 {
            font = r.u16()?;
        }
        if flags & 0x04 != 0 {
            color = if v2 { r.rgba()? } else { r.rgb()? };
        }
        if flags & 0x01 != 0 {
            x = f32::from(r.i16()?);
        }
        if flags & 0x02 != 0 {
            y = f32::from(r.i16()?);
        }
        if flags & 0x08 != 0 {
            height = f32::from(r.u16()?);
        }
        let n = r.u8()?;
        let glyphs = r.bits(|b| {
            let mut v = Vec::with_capacity(n as usize);
            for _ in 0..n {
                v.push((b.u(gbits)?, b.s(abits)? as f32));
            }
            Some(v)
        })?;
        let adv: f32 = glyphs.iter().map(|g| g.1).sum();
        runs.push(TextRun { font, height, color, x, y, glyphs });
        x += adv;
    }
    Some(Text { bounds, matrix, runs })
}

fn read_stream(stream: &[(u16, &[u8])], movie: &mut Movie) {
    for &(code, body) in stream {
        match code {
            2 | 22 | 32 | 83 => {
                if let Some(s) = swf_shape::parse(code, body) {
                    movie.characters.insert(s.id, Character::Shape(s));
                }
            }
            39 => {
                let mut r = Rd::new(body, 0);
                let (Some(id), Some(_frames)) = (r.u16(), r.u16()) else { continue };
                let inner = tags(body, 4);
                movie.characters.insert(id, Character::Sprite(timeline(&inner)));
            }
            11 | 33 => {
                let id = u16::from_le_bytes([body.first().copied().unwrap_or(0), body.get(1).copied().unwrap_or(0)]);
                if let Some(t) = text(body, code == 33) {
                    movie.characters.insert(id, Character::Text(t));
                }
            }
            56 | 76 => movie.exports.extend(names(body)),
            _ => {}
        }
    }
}

/// Reads an uncompressed (`FWS`/`GFX`) movie; `None` when it is not one.
pub fn parse(d: &[u8]) -> Option<Movie> {
    let stream = tags(d, first_tag(d)?);
    let mut movie = Movie::default();
    read_stream(&stream, &mut movie);
    movie.root = timeline(&stream);
    // Fonts by id, in the order `parse_movie` met them (static text indexes glyphs in file order).
    let ids: Vec<u16> = stream
        .iter()
        .filter(|(c, _)| matches!(c, 48 | 75))
        .map(|(_, b)| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    for (id, font) in ids.into_iter().zip(parse_movie(d)) {
        movie.fonts.insert(id, font);
    }
    Some(movie)
}

/// One line per exported symbol and character kind, for `victory ui-font --symbols`.
pub fn describe(movie: &Movie) -> Vec<String> {
    let mut out = Vec::new();
    for (id, name) in &movie.exports {
        let kind = match movie.characters.get(id) {
            Some(Character::Shape(s)) => format!("shape {} paths {} fills", s.paths.len(), s.fills.len()),
            Some(Character::Sprite(s)) => format!(
                "sprite {} frames, frame 1: {:?}, labels {:?}",
                s.frames.len(),
                s.frames.first().map(|f| f.values().map(|p| p.id).collect::<Vec<_>>()).unwrap_or_default(),
                s.labels
            ),
            Some(Character::Text(t)) => format!("text {} runs", t.runs.len()),
            None => "not defined here".to_owned(),
        };
        out.push(format!("{id:5} {name}: {kind}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the title's movies in the user's cache (`victory ui-font`), every one
    /// parses and its exports are listed (`SWF_DUMP=1 --no-capture` prints them); skips without.
    #[test]
    fn captured_movies_parse_and_list_their_symbols() {
        let Some(dir) = super::super::title_font::default_dir().map(|d| super::super::title_font::movies_dir(&d)) else {
            return;
        };
        let Ok(rd) = std::fs::read_dir(&dir) else { return };
        let mut files: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        files.sort();
        for f in files {
            let bytes = std::fs::read(&f).unwrap();
            let movie = parse(&bytes).unwrap_or_else(|| panic!("{} does not parse", f.display()));
            println!("== {} : {} characters, {} exports", f.display(), movie.characters.len(), movie.exports.len());
            if std::env::var_os("SWF_DUMP").is_some() {
                for f in movie.fonts.values() {
                    println!("  font {:?} glyphs {} em {}", f.name, f.glyphs.len(), f.em);
                }
                for line in describe(&movie) {
                    println!("{line}");
                }
            }
        }
    }
}
