//! Frame-local diagnostics. The pass PNGs retain the G-buffer material in
//! alpha and clamp HDR to eight bits, so dark pixels are a triage signal,
//! not an exposure measurement. Read one row at a time after the run.
use super::{Row, class};
use std::io::BufReader;
use std::path::Path;

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Pixels {
    gb: usize,
    lit: Option<usize>,
    width: usize,
    widest: usize,
    wide_rows: usize,
    skin: usize,
    hair: usize,
    material: usize,
    dark: usize,
}

impl Pixels {
    fn row(&mut self, gb: &[u8], lit: Option<&[u8]>) {
        let mut skin = 0;
        for (x, pixel) in gb.as_chunks::<4>().0.iter().enumerate() {
            let id = pixel[3] & 31;
            skin += usize::from(id == 29);
            self.hair += usize::from(id == 6);
            if id != 0 {
                self.material += 1;
                if let Some(rgb) = lit {
                    self.dark += usize::from(rgb[x * 4..x * 4 + 3].iter().all(|&v| v <= 3));
                }
            }
        }
        self.skin += skin;
        self.widest = self.widest.max(skin);
        self.wide_rows += usize::from(skin * 4 > self.width * 3);
    }

    fn dark_pct(&self) -> Option<f64> {
        self.lit
            .filter(|_| self.material > 0)
            .map(|_| 100.0 * self.dark as f64 / self.material as f64)
    }

    pub(super) fn line(&self) -> String {
        let mut text = format!(" | #{} skin row {}/{}", self.gb, self.widest, self.width);
        if self.wide_rows > 0 {
            text.push_str(&format!(" WIDE-SKIN {} rows", self.wide_rows));
        }
        text.push_str(&format!(" | hair {} px, skin {} px", self.hair, self.skin));
        if let (Some(pass), Some(pct)) = (self.lit, self.dark_pct()) {
            text.push_str(&format!(" | #{pass} dark on material {pct:.1}%"));
            if pct >= 90.0 {
                text.push_str(" DARK");
            }
        }
        text
    }

    pub(super) fn json(&self) -> serde_json::Value {
        serde_json::json!({"gbuffer_pass":self.gb, "lit_pass":self.lit, "width":self.width,
            "max_skin_pixels_per_row":self.widest, "wide_skin_rows":self.wide_rows,
            "hair_pixels":self.hair, "skin_pixels":self.skin,
            "material_pixels":self.material, "dark_material_pct":self.dark_pct()})
    }
}

fn open(dir: &Path, row: &Row) -> Option<png::Reader<BufReader<std::fs::File>>> {
    let path = Path::new(&row.png);
    if path.file_name()? != path.as_os_str() {
        return None;
    }
    let file = std::fs::File::open(dir.join(path)).ok()?;
    let reader = png::Decoder::new(BufReader::new(file)).read_info().ok()?;
    let info = reader.info();
    (info.color_type == png::ColorType::Rgba
        && info.bit_depth == png::BitDepth::Eight
        && !info.interlaced
        && (u64::from(info.width), u64::from(info.height)) == (row.w, row.h))
        .then_some(reader)
}

pub(super) fn measure(dir: &Path, rows: &[Row]) -> Option<Pixels> {
    let gb = rows
        .iter()
        .filter(|r| r.format.contains("R8G8B8A8_SRGB") && class(r, usize::MAX) == Some("gbuffer"))
        .max_by_key(|r| super::area(r))?;
    let mut image = open(dir, gb)?;
    let mut light = rows
        .iter()
        .filter(|r| {
            r.idx > gb.idx
                && (r.w, r.h) == (gb.w, gb.h)
                && class(r, usize::MAX) == Some("lit")
                && r.format.contains("SFLOAT")
        })
        .max_by(|a, b| a.nonzero.total_cmp(&b.nonzero))
        .and_then(|r| Some((r.idx, open(dir, r)?)));
    let mut stats = Pixels {
        gb: gb.idx,
        width: gb.w as usize,
        ..Default::default()
    };
    for _ in 0..gb.h {
        let row = image.next_row().ok()??;
        match light
            .as_mut()
            .and_then(|(_, reader)| reader.next_row().ok().flatten())
        {
            Some(rgb) => stats.row(row.data(), Some(rgb.data())),
            None => {
                light = None;
                stats.row(row.data(), None);
            }
        }
    }
    stats.lit = light.map(|(idx, _)| idx);
    Some(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counts_hair_and_skin_across_rows_without_lighting_or_material_flags() {
        let mut p = Pixels { width: 3, ..Default::default() };
        p.row(&[0, 0, 0, 6, 0, 0, 0, 134, 6, 6, 6, 0], None);
        p.row(&[0, 0, 0, 157, 0, 0, 0, 29, 0, 0, 0, 38], None);
        assert_eq!(p.json()["hair_pixels"], 3);
        assert_eq!(p.json()["skin_pixels"], 2);
        assert!(p.line().contains("hair 3 px, skin 2 px"));
        assert_eq!(p.material, 5);
    }

    #[test]
    fn counts_tagged_skin_and_ignores_sky_and_hdr_alpha() {
        let mut p = Pixels {
            width: 4,
            lit: Some(7),
            ..Default::default()
        };
        p.row(
            &[0, 0, 0, 157, 0, 0, 0, 29, 0, 0, 0, 29, 0, 0, 0, 0],
            Some(&[3; 16]),
        );
        assert_eq!(p.wide_rows, 0);
        assert_eq!(p.material, 3);
        assert!(p.line().contains("DARK"));
        p.row(&[29; 16], Some(&[4, 0, 0, 255].repeat(4)));
        assert_eq!((p.widest, p.wide_rows, p.dark), (4, 1, 3));
        assert!(p.line().contains("WIDE-SKIN"));
        assert!(!p.line().contains("DARK"));
        p.lit = None;
        assert!(p.dark_pct().is_none());
    }
}
