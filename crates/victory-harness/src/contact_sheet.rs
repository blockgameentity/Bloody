//! `passes.md` parser, 3D world pass metrics extractor, and `contact-sheet.png`
//! stitched overview generator for `VICTORY_PASS_TARGETS=1` runs.

use std::path::{Path, PathBuf};

/// One parsed row from `passes.md`.
#[derive(Clone, Debug, PartialEq)]
pub struct PassSummary {
    pub index: usize,
    pub addr: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub shaders: String,
    pub non_zero_pct: f64,
    pub png_name: String,
}

/// Key 3D world visibility percentages extracted from `passes.md`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldPassMetrics {
    pub gbuffer_rt0_pct: Option<f64>,
    pub main_lighting_pct: Option<f64>,
    pub sky_pct: Option<f64>,
}

/// Parses the Markdown table written by `victory-gpu` into [`PassSummary`] rows.
pub fn parse_passes_md(text: &str) -> Vec<PassSummary> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("| #") {
            continue;
        }
        let cols: Vec<&str> = trimmed
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        if cols.len() < 9 {
            continue;
        }
        let Ok(index) = cols[0].trim_start_matches('#').parse::<usize>() else {
            continue;
        };
        let (width, height) = cols[2]
            .split_once('x')
            .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
            .unwrap_or((0, 0));
        let non_zero_pct = cols[5]
            .trim_end_matches('%')
            .trim()
            .parse::<f64>()
            .unwrap_or(0.0);
        out.push(PassSummary {
            index,
            addr: cols[1].trim_matches('`').to_owned(),
            width,
            height,
            format: cols[3].trim_matches('`').to_owned(),
            shaders: cols[4].to_owned(),
            non_zero_pct,
            png_name: cols[8].trim_matches('`').to_owned(),
        });
    }
    out
}

/// Parses the `# Offscreen Pass Targets (frame N)` header if present.
pub fn parse_passes_md_frame(text: &str) -> Option<u64> {
    let first = text.lines().next()?;
    let at = first.find("(frame ")? + "(frame ".len();
    let digits: String = first[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Extracts GBuffer RT0, Main Lighting, and Sky non-zero % from `passes.md` rows.
pub fn extract_world_metrics(rows: &[PassSummary]) -> WorldPassMetrics {
    let gbuffer = find_gbuffer(rows).map(|r| r.non_zero_pct);
    let lighting = find_lighting(rows).map(|r| r.non_zero_pct);
    let sky = find_sky(rows).map(|r| r.non_zero_pct);
    WorldPassMetrics {
        gbuffer_rt0_pct: gbuffer,
        main_lighting_pct: lighting,
        sky_pct: sky,
    }
}

fn find_gbuffer(rows: &[PassSummary]) -> Option<&PassSummary> {
    rows.iter()
        .find(|r| {
            r.width >= 1280
                && (r.format.contains("R8G8B8A8_SRGB")
                    || r.shaders.contains("Deferred")
                    || r.shaders.contains("MS_VS_Transform")
                    || r.shaders.contains("MSNC_VS_Cable"))
        })
        .or_else(|| rows.iter().find(|r| r.width >= 1280 && (r.index == 5 || r.index == 6)))
}

fn find_lighting(rows: &[PassSummary]) -> Option<&PassSummary> {
    rows.iter()
        .find(|r| {
            r.width >= 1280
                && (r.shaders.contains("TiledLighting")
                    || r.shaders.contains("DeferredLighting")
                    || (r.format.contains("R16G16B16A16_SFLOAT") && r.index >= 15))
        })
}

fn find_sky(rows: &[PassSummary]) -> Option<&PassSummary> {
    rows.iter()
        .find(|r| r.shaders.to_ascii_lowercase().contains("sky"))
}

/// Stitches up to 6 key captures (`shown.png`, GBuffer RT0, Main Lighting, Sky,
/// plus highest non-zero offscreen passes) into `<out_dir>/contact-sheet.png`.
pub fn build_for_dir(out_dir: &Path) -> Option<PathBuf> {
    let md_path = out_dir.join("passes.md");
    let text = std::fs::read_to_string(&md_path).ok()?;
    let rows = parse_passes_md(&text);
    if rows.is_empty() {
        return None;
    }
    let mut tiles: Vec<(PathBuf, [u8; 4])> = Vec::new();
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut push_tile = |path: PathBuf, accent: [u8; 4]| {
        if path.is_file() && !seen.contains(&path) && tiles.len() < 6 {
            seen.push(path.clone());
            tiles.push((path, accent));
        }
    };
    push_tile(out_dir.join("shown.png"), [0xe8, 0x3b, 0x5c, 0xff]);
    if let Some(r) = find_gbuffer(&rows) {
        push_tile(out_dir.join(&r.png_name), [0x38, 0xbd, 0xf8, 0xff]);
    }
    if let Some(r) = find_lighting(&rows) {
        push_tile(out_dir.join(&r.png_name), [0xf5, 0x9e, 0x0b, 0xff]);
    }
    if let Some(r) = find_sky(&rows) {
        push_tile(out_dir.join(&r.png_name), [0x60, 0xa5, 0xfa, 0xff]);
    }
    let mut extras: Vec<&PassSummary> = rows.iter().collect();
    extras.sort_by(|a, b| b.non_zero_pct.total_cmp(&a.non_zero_pct));
    for r in extras {
        push_tile(out_dir.join(&r.png_name), [0x34, 0xd3, 0x99, 0xff]);
    }
    if tiles.is_empty() {
        return None;
    }
    let out = out_dir.join("contact-sheet.png");
    stitch_tiles(&tiles, &out).ok()?;
    Some(out)
}

fn stitch_tiles(tiles: &[(PathBuf, [u8; 4])], out: &Path) -> anyhow::Result<()> {
    const TW: u32 = 480;
    const TH: u32 = 270;
    const BAR: u32 = 6;
    const GAP: u32 = 8;
    let cols = if tiles.len() <= 4 { 2u32 } else { 3u32 };
    let rows = (tiles.len() as u32).div_ceil(cols);
    let w = cols * TW + (cols + 1) * GAP;
    let h = rows * (TH + BAR) + (rows + 1) * GAP;
    let mut canvas = vec![0x14u8; (w * h * 4) as usize];
    for px in canvas.as_chunks_mut::<4>().0 {
        px[3] = 0xff;
    }
    for (idx, (path, accent)) in tiles.iter().enumerate() {
        let Ok((sw, sh, src)) = decode_rgba(path) else {
            continue;
        };
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = GAP + col * (TW + GAP);
        let oy = GAP + row * (TH + BAR + GAP);
        for y in 0..BAR {
            for x in 0..TW {
                let dst = (((oy + y) * w + (ox + x)) * 4) as usize;
                canvas[dst..dst + 4].copy_from_slice(accent);
            }
        }
        for y in 0..TH {
            let sy = (u64::from(y) * u64::from(sh) / u64::from(TH)) as u32;
            for x in 0..TW {
                let sx = (u64::from(x) * u64::from(sw) / u64::from(TW)) as u32;
                let s = ((sy * sw + sx) * 4) as usize;
                let d = (((oy + BAR + y) * w + (ox + x)) * 4) as usize;
                canvas[d..d + 3].copy_from_slice(&src[s..s + 3]);
                canvas[d + 3] = 0xff;
            }
        }
    }
    let file = std::fs::File::create(out)?;
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(&canvas)?;
    Ok(())
}

fn decode_rgba(path: &Path) -> anyhow::Result<(u32, u32, Vec<u8>)> {
    let mut dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let raw = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => raw.as_chunks::<3>().0.iter().flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        png::ColorType::Grayscale => raw.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => raw.as_chunks::<2>().0.iter().flat_map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        _ => anyhow::bail!("unsupported PNG color type {:?}", info.color_type),
    };
    Ok((info.width, info.height, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_passes_md_extracts_world_metrics_and_stitches_contact_sheet() {
        let dir = std::env::temp_dir().join(format!("victory-contact-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let write_png = |name: &str, rgba: [u8; 4]| {
            let f = std::fs::File::create(dir.join(name)).unwrap();
            let mut enc = png::Encoder::new(f, 4, 4);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            let px: Vec<u8> = std::iter::repeat_n(rgba, 16).flatten().collect();
            w.write_image_data(&px).unwrap();
        };
        write_png("shown.png", [20, 30, 40, 255]);
        write_png("pass-4.png", [80, 120, 240, 255]);
        write_png("pass-5.png", [200, 180, 140, 255]);
        write_png("pass-27.png", [0, 0, 0, 255]);

        let md = "\
# Offscreen Pass Targets (frame 7457)

| #N | addr | WxH | format | shaders | non-zero % | min/max luma | NaN / Inf / neg | PNG |
|---:|---|---|---|---|---:|---|---|---|
| #4 | `0x100` | 128x128 | `R16G16B16A16_SFLOAT` | pixel:ps_sky_paraboloid_reflection | 79.49% | 0.000..0.900 | 0 / 0 / 0 | `pass-4.png` |
| #5 | `0x200` | 2560x1440 | `R8G8B8A8_SRGB` | mesh:MSNC_VS_Cable+pixel:PS_Cable_Deferred | 0.48% | 0.000..0.667 | 0 / 0 / - | `pass-5.png` |
| #27 | `0x300` | 2560x1440 | `R16G16B16A16_SFLOAT` | - | 0.00% | 0.000..0.000 | 0 / 0 / 0 | `pass-27.png` |
";
        std::fs::write(dir.join("passes.md"), md).unwrap();
        assert_eq!(parse_passes_md_frame(md), Some(7457));
        let rows = parse_passes_md(md);
        assert_eq!(rows.len(), 3);
        let m = extract_world_metrics(&rows);
        assert_eq!(m.gbuffer_rt0_pct, Some(0.48));
        assert_eq!(m.main_lighting_pct, Some(0.0));
        assert_eq!(m.sky_pct, Some(79.49));

        let sheet = build_for_dir(&dir).expect("contact sheet");
        assert!(sheet.is_file());
        let (sw, sh, _) = decode_rgba(&sheet).unwrap();
        assert!(sw >= 960 && sh >= 540, "got {sw}x{sh}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
