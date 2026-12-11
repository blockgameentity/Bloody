//! `VICTORY_REPLAY_DUMP_FORMAT=<VkFormat|WxH>[,...]`: every image of that format (or size),
//! as the replay left it, read back raw: non-zero texels per image and a PNG
//! of which texels are non-zero (`fmt<f>-<handle>.png`, white = non-zero).
//! `VICTORY_REPLAY_DUMP_HIST=<byte>|all` adds the most common values per image.
//!
//! For data images no pass target shows: the tiled-lighting masks
//! (`R32_UINT`, 98) `CS_MaterialTilesInitial` writes and `VS_TiledLighting`
//! culls by. With `VICTORY_REPLAY_SKIP_STREAMS` the frame stops where asked.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use victory_vulkan::capture::model::Meta;
use victory_vulkan::device::Device;
use victory_vulkan::image::Image;

/// What is asked for: raw `VkFormat` numbers, or `WxH` for every image of that size.
#[derive(Default)]
pub(super) struct Wanted {
    formats: Vec<i32>,
    sizes: Vec<(u32, u32)>,
}

impl Wanted {
    pub(super) fn is_empty(&self) -> bool {
        self.formats.is_empty() && self.sizes.is_empty()
    }

    fn wants(&self, r: &victory_vulkan::capture::model::ImageRec) -> bool {
        self.formats.contains(&r.format) || self.sizes.contains(&(r.width, r.height))
    }
}

pub(super) fn formats() -> Wanted {
    let mut w = Wanted::default();
    for f in std::env::var("VICTORY_REPLAY_DUMP_FORMAT").unwrap_or_default().split(',').map(str::trim) {
        if let Some((a, b)) = f.split_once('x') {
            if let (Ok(a), Ok(b)) = (a.parse(), b.parse()) {
                w.sizes.push((a, b));
            }
        } else if let Ok(n) = f.parse() {
            w.formats.push(n);
        }
    }
    w
}

/// Reads every image of `formats` and reports it into `text`.
pub(super) fn dump(device: &Device, images: &HashMap<u64, Image>, meta: &Meta, dir: &Path, formats: &Wanted, text: &mut String) {
    let mut recs: Vec<_> = meta.images.iter().filter(|r| formats.wants(r)).collect();
    recs.sort_by_key(|r| (r.format, r.handle));
    for rec in recs {
        let Some(image) = images.get(&rec.handle) else { continue };
        match victory_vulkan::readback::read_image_raw_tracked(device, image) {
            Ok((w, h, bytes)) => {
                let texel = (bytes.len() / (w as usize * h as usize).max(1)).max(1);
                let nonzero: Vec<bool> = bytes.chunks(texel).map(|t| t.iter().any(|b| *b != 0)).collect();
                let n = nonzero.iter().filter(|x| **x).count();
                let rgba: Vec<u8> = nonzero.iter().flat_map(|&x| if x { [255u8; 4] } else { [0, 0, 0, 255] }).collect();
                let name = format!("fmt{}-{:x}.png", rec.format, rec.handle);
                let _ = std::fs::write(dir.join(&name), victory_vulkan::png::rgba_png(w, h, &rgba));
                let first: Vec<String> = bytes.chunks(texel).filter(|t| t.iter().any(|b| *b != 0)).take(4).map(|t| t.iter().rev().map(|b| format!("{b:02x}")).collect()).collect();
                let _ = writeln!(text, "  {name}  {w}x{h}  non-zero {n} of {} ({:.2}%)  first {}  [{}]", w * h, 100.0 * n as f64 / f64::from((w * h).max(1)), first.join(" "), rec.label);
                if let Some(h) = histogram(&bytes, texel) {
                    let _ = writeln!(text, "      top {h}");
                }
            }
            Err(e) => {
                let _ = writeln!(text, "  fmt{} {:x}: {e}", rec.format, rec.handle);
            }
        }
    }
}

/// `VICTORY_REPLAY_DUMP_HIST=<byte>|all`: the eight most common values of one byte of each texel
/// (or of whole texels), as `value:count`.
fn histogram(bytes: &[u8], texel: usize) -> Option<String> {
    let which = std::env::var("VICTORY_REPLAY_DUMP_HIST").ok()?;
    let byte: Option<usize> = if which == "all" { None } else { Some(which.parse().ok()?) };
    let mut counts: HashMap<Vec<u8>, u64> = HashMap::new();
    for t in bytes.chunks(texel) {
        let key = match byte {
            Some(b) => vec![*t.get(b)?],
            None => t.to_vec(),
        };
        *counts.entry(key).or_default() += 1;
    }
    let mut top: Vec<_> = counts.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let parts: Vec<String> = top
        .iter()
        .take(8)
        .map(|(k, n)| format!("{}:{n}", k.iter().rev().map(|b| format!("{b:02x}")).collect::<String>()))
        .collect();
    Some(parts.join(" "))
}
