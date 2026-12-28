//! What a report can say about a picture and about a device that stopped.
//!
//! A soak's numbers count frames and cannot describe one, and a lost device
//! reads exactly like a run that is still going: the frames stop arriving and
//! every later submission fails, while the verdict still says "ran past
//! `--for`". Both are facts a report can hold, and this module holds them:
//!
//! - [`blankness`] decodes the PNG a `--screenshot` wrote and answers whether
//!   every pixel is one colour. A frame cleared to the wrong colour, or one
//!   that carries no issued draw, is a *blank* frame, and that is a verdict --
//!   `BLANK` -- rather than a number a reader has to interpret.
//! - [`losses`] counts `The logical device has been lost` in a run's output,
//!   with the frame it started at, so a dead device is named beside `crashed`
//!   and `stalled` instead of hiding in a 4000-line tail.
//! - [`classes`] collapses the WARN/ERROR lines of a run into
//!   `(template, count, first, last)`, because a 160 KB report with 4455 lines
//!   is twelve distinct facts.
//! - [`capture_note`] says when a `--screenshot` introduced a `device_wait_idle`
//!   the child would otherwise not have made, so a picture is never evidence of
//!   a state the run was not in.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// What a captured frame's pixels came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// The file that was read.
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Distinct RGBA values among the pixels sampled.
    pub colours: usize,
    /// The most common pixel, as `RRGGBBAA`.
    pub common: [u8; 4],
    /// Up to three most common pixels and their sampled counts, descending.
    pub top_colours: Vec<([u8; 4], usize)>,
    /// How many of the sampled pixels are all-zero.
    pub black: usize,
    /// How many pixels were sampled.
    pub sampled: usize,
    /// Full-image channel bounds, non-background pixel count, and bounding box.
    pub stats: crate::picture_stats::PixelStats,
}

impl Picture {
    /// One colour over the whole frame, or every pixel black: a clear, or a
    /// draw that issued nothing. Two "colours" that are both black (opaque and
    /// transparent) are still a frame with nothing in it.
    pub fn blank(&self) -> bool {
        if self.stats.non_common_pixels > 0 {
            return false;
        }
        self.colours <= 1 || self.fully_black()
    }

    /// Every sampled pixel is all-zero: the specific blank a missing draw is.
    pub fn fully_black(&self) -> bool {
        self.sampled > 0 && self.black == self.sampled
    }

    /// Only two distinct colours across the sampled frame (e.g. a white
    /// stand-in triangle over a black clear): excluded as a real screenshot.
    pub fn two_colour(&self) -> bool {
        self.colours == 2
    }

    /// A frame with real multi-colour content: neither blank nor a two-tone
    /// placeholder.
    pub fn drawn(&self) -> bool {
        !self.blank() && !self.two_colour()
    }

    /// The report line for this picture.
    pub fn line(&self) -> String {
        if self.fully_black() {
            return format!(
                "picture       {}x{} blank (every sampled pixel is black): {} of {} sampled pixels, common #{:02x}{:02x}{:02x}{:02x}",
                self.width,
                self.height,
                self.colours,
                self.sampled,
                self.common[0],
                self.common[1],
                self.common[2],
                self.common[3]
            );
        }
        if self.blank() {
            return format!(
                "picture       {}x{} blank (one flat colour): {} of {} sampled pixels, common #{:02x}{:02x}{:02x}{:02x}",
                self.width,
                self.height,
                self.colours,
                self.sampled,
                self.common[0],
                self.common[1],
                self.common[2],
                self.common[3]
            );
        }
        let breakdown: Vec<String> = self
            .top_colours
            .iter()
            .map(|(px, n)| {
                let pct = if self.sampled > 0 {
                    (*n as f64 * 100.0) / self.sampled as f64
                } else {
                    0.0
                };
                format!(
                    "#{:02x}{:02x}{:02x}{:02x} {pct:.0}%",
                    px[0], px[1], px[2], px[3]
                )
            })
            .collect();
        if self.two_colour() {
            return format!(
                "picture       {}x{} excluded (only 2 colours: {}): two-tone placeholder, not a real scene",
                self.width,
                self.height,
                breakdown.join(", ")
            );
        }
        format!(
            "picture       {}x{} drawn: {} colours ({}) of {} sampled pixels",
            self.width,
            self.height,
            self.colours,
            breakdown.join(", "),
            self.sampled
        )
    }
}

/// How many pixels a blankness check reads: a grid coarse enough to sample a
/// 4K frame in milliseconds and fine enough that a triangle in one corner is
/// not missed (64x64 needs 4096 reads of `raw`).
fn sample_points(width: u32, height: u32) -> (usize, usize) {
    const SIDE: usize = 64;
    (
        (width as usize).clamp(1, SIDE),
        (height as usize).clamp(1, SIDE),
    )
}

/// Reads `path` and describes its pixels, or says why it could not.
///
/// The decoder is deliberately narrow: the harness writes its own PNGs
/// (`victory_vulkan::png`), so filter types 0..=4 with 8-bit RGBA or RGB and no
/// interlacing is the whole of what has to be read. Anything else is refused by
/// name rather than guessed at.
pub fn picture(path: &Path) -> Result<Picture, String> {
    let bytes =
        std::fs::read(path).map_err(|why| format!("cannot read {}: {why}", path.display()))?;
    let (width, height, rgba) =
        decode_rgba(&bytes).map_err(|why| format!("{}: {why}", path.display()))?;
    let (cols, rows) = sample_points(width, height);
    let row = width as usize * 4;
    let mut counts: BTreeMap<[u8; 4], usize> = BTreeMap::new();
    let mut black = 0usize;
    let mut sampled = 0usize;
    for r in 0..rows {
        let y = if rows == 1 {
            0
        } else {
            r * (height as usize - 1) / (rows - 1)
        };
        for c in 0..cols {
            let x = if cols == 1 {
                0
            } else {
                c * (width as usize - 1) / (cols - 1)
            };
            let at = y * row + x * 4;
            let Some(px) = rgba.get(at..at + 4) else {
                continue;
            };
            let px = [px[0], px[1], px[2], px[3]];
            *counts.entry(px).or_insert(0) += 1;
            if px == [0, 0, 0, 0] || px == [0, 0, 0, 255] {
                black += 1;
            }
            sampled += 1;
        }
    }
    let mut ranked: Vec<([u8; 4], usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let colours = ranked.len();
    let common = ranked.first().map(|(px, _)| *px).unwrap_or([0; 4]);
    ranked.truncate(3);
    let mut stats = crate::picture_stats::PixelStats::scan(width, height, &rgba, common);
    stats.write_crop(path, width, height, &rgba);
    Ok(Picture {
        path: path.to_path_buf(),
        width,
        height,
        colours,
        common,
        top_colours: ranked,
        black,
        sampled,
        stats,
    })
}

/// The PNG's 8-bit RGBA pixels, decoded via the `png` crate.
pub(crate) fn decode_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("not a PNG".to_owned());
    }
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("PNG header: {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("PNG frame: {e}"))?;
    let raw = &buf[..info.buffer_size()];
    let out = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut rgba = Vec::with_capacity((info.width as usize) * (info.height as usize) * 4);
            for px in raw.as_chunks::<3>().0 {
                rgba.extend_from_slice(px);
                rgba.push(255);
            }
            rgba
        }
        png::ColorType::Grayscale => {
            let mut rgba = Vec::with_capacity((info.width as usize) * (info.height as usize) * 4);
            for &g in raw {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
            rgba
        }
        png::ColorType::GrayscaleAlpha => {
            let mut rgba = Vec::with_capacity((info.width as usize) * (info.height as usize) * 4);
            for px in raw.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            rgba
        }
        other => return Err(format!("unsupported PNG colour type: {other:?}")),
    };
    Ok((info.width, info.height, out))
}

/// `victory-soak picture <png>`: a thumbnail and the frame's stats.
pub fn show(path: &str) -> anyhow::Result<()> {
    let path = std::path::Path::new(path);
    let bytes = std::fs::read(path)?;
    let (w, h, rgba) = decode_rgba(&bytes).map_err(|e| anyhow::anyhow!(e))?;
    let gw = 80usize;
    let gh = 22usize;
    let chars: &[u8] = b" .:-=+*#%@";
    println!("size {}x{}  {} bytes", w, h, bytes.len());
    for gy in 0..gh {
        let y0 = gy * (h as usize) / gh;
        let y1 = ((gy + 1) * (h as usize) / gh).max(y0 + 1);
        let mut row = String::new();
        for gx in 0..gw {
            let x0 = gx * (w as usize) / gw;
            let x1 = ((gx + 1) * (w as usize) / gw).max(x0 + 1);
            let mut sum = 0u64;
            let mut n = 0u64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let at = (y * w as usize + x) * 4;
                    let l = rgba[at] as u64 * 299
                        + rgba[at + 1] as u64 * 587
                        + rgba[at + 2] as u64 * 114;
                    sum += l / 1000;
                    n += 1;
                }
            }
            let avg = sum / n.max(1);
            row.push(chars[(avg as usize * (chars.len() - 1) / 255).min(chars.len() - 1)] as char);
        }
        println!("{}", row);
    }
    let shot = picture(path).map_err(|e| anyhow::anyhow!(e))?;
    println!("{}", shot.line());
    println!("{}", shot.stats.line());
    Ok(())
}

/// The device losses a run reported, and the first frame one was seen at.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Losses {
    pub count: usize,
    /// The frame named by the first `frame=...` line at or before the first
    /// loss, when the run named one.
    pub from_frame: Option<u64>,
    /// The first line that said it, for the report to quote.
    pub first: String,
}

impl Losses {
    pub fn any(&self) -> bool {
        self.count > 0
    }

    /// The report line, or nothing when the device was never lost.
    pub fn line(&self) -> Option<String> {
        if self.count == 0 {
            return None;
        }
        Some(match self.from_frame {
            Some(frame) => format!(
                "device lost   {}x, from frame {frame}: every later submission failed",
                self.count
            ),
            None => format!(
                "device lost   {}x: every later submission failed",
                self.count
            ),
        })
    }
}

const LOST: &str = "has been lost";

/// Counts the device losses in a run's output.
///
/// A lost device is invisible to every other number a report holds: the run
/// keeps presenting (and failing), so `--for` still ends it and the verdict
/// still reads "ran past `--for`".
pub fn losses<'a>(lines: impl IntoIterator<Item = &'a String>) -> Losses {
    let mut out = Losses::default();
    let mut frame: Option<u64> = None;
    for line in lines {
        if let Some(f) = frame_of(line) {
            frame = Some(f);
        }
        if line.contains(LOST) {
            if out.count == 0 {
                out.first = line.trim().chars().take(160).collect();
                out.from_frame = frame;
            }
            out.count += 1;
        }
    }
    out
}

/// The `frame=N` a line names, if any.
fn frame_of(line: &str) -> Option<u64> {
    let at = line.find("frame=")?;
    let rest = &line[at + "frame=".len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// One repeated WARN or ERROR shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Class {
    /// The line with its numbers and timestamps taken out.
    pub shape: String,
    pub count: usize,
    /// The timestamp on the first and last of them, when the line carried one.
    pub first: String,
    pub last: String,
}

/// Collapses the WARN/ERROR lines of a run into their distinct shapes.
///
/// A title's bring-up reports the same warning tens of thousands of times, and
/// a run's `report.txt` is then 4000 lines of which a dozen differ. Sorting by
/// count answers "what is being said most" in one read.
pub fn classes<'a>(lines: impl IntoIterator<Item = &'a String>) -> Vec<Class> {
    let mut tally: BTreeMap<String, (usize, String, String)> = BTreeMap::new();
    for line in lines {
        let clean = crate::report::strip_ansi(line);
        let trimmed = clean.trim();
        if !(trimmed.contains(" WARN ") || trimmed.contains(" ERROR ")) {
            continue;
        }
        // The timestamp is whatever comes before the level marker: a fixed
        // 32-character slice splits `WARN` in half on a short one.
        let (stamp, rest) = match (trimmed.find(" WARN "), trimmed.find(" ERROR ")) {
            (Some(at), _) if at > 0 => (
                trimmed[..at].trim().to_owned(),
                trimmed[at + 1..].trim_start(),
            ),
            (_, Some(at)) if at > 0 => (
                trimmed[..at].trim().to_owned(),
                trimmed[at + 1..].trim_start(),
            ),
            _ => (String::new(), trimmed),
        };
        let shape = shape_of(rest);
        let entry = tally
            .entry(shape)
            .or_insert_with(|| (0, stamp.clone(), String::new()));
        entry.0 += 1;
        entry.2 = stamp;
    }
    let mut out: Vec<Class> = tally
        .into_iter()
        .map(|(shape, (count, first, last))| Class {
            shape,
            count,
            first,
            last,
        })
        .collect();
    out.sort_by_key(|c| std::cmp::Reverse(c.count));
    out
}

/// Strips a leading ISO timestamp before a tracing level marker if present.
pub(crate) fn strip_timestamp(line: &str) -> &str {
    let trimmed = line.trim();
    [" ERROR ", " WARN ", " INFO ", " DEBUG ", " TRACE "]
        .into_iter()
        .find_map(|m| {
            trimmed
                .find(m)
                .filter(|&at| at > 0)
                .map(|at| trimmed[at + 1..].trim_start())
        })
        .unwrap_or(trimmed)
}

/// A line's shape: the words kept, its numbers dropped.
///
/// `victory_gpu::queue: frame=7 draws=9` and `frame=4031 draws=2` are the same
/// event; a shape keeps the words and the `key=` of a numeric `key=value`, so
/// one report line is one fact with a count.
pub(crate) fn shape_of(line: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for token in line.split_whitespace() {
        let (key, value) = match token.split_once('=') {
            Some((key, value)) => (key, value),
            None => (token, token),
        };
        let numeric = value
            .trim_start_matches('-')
            .trim_start_matches("0x")
            .chars()
            .all(|c| c.is_ascii_hexdigit() || c == '.' || c == '_');
        if !numeric {
            out.push(token);
        } else if !key.is_empty() && key.len() < token.len() {
            // A bare number says nothing; a `key=` says what was counted.
            out.push(key);
        }
    }
    out.join(" ")
}

/// What a run's `--screenshot` did to the run itself.
///
/// A capture calls `device_wait_idle`, which is a wait the child would not have
/// made, and a wait is exactly where a frame's fault becomes visible. A picture
/// taken with one is a picture of a frame the run finished, which is not the
/// same claim as "this is the frame the run was on".
pub fn capture_note(asked: Option<&str>, wrote: usize, failed: usize) -> Option<String> {
    let asked = asked?;
    if asked.trim().is_empty() {
        return None;
    }
    let poster = if wrote == 0 {
        "no frame was written, so there is no picture of this run"
    } else {
        "a capture waits for the device to be idle, so the frame it wrote is one the run finished"
    };
    Some(format!(
        "capture       --screenshot {asked}: {wrote} written, {failed} refused; {poster}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32, height: u32, pixel: [u8; 4]) -> Vec<u8> {
        let mut rgba = Vec::new();
        for _ in 0..width * height {
            rgba.extend_from_slice(&pixel);
        }
        victory_vulkan::png::rgba_png(width, height, &rgba)
    }

    #[test]
    fn a_flat_frame_is_blank_and_a_black_one_is_fully_black() {
        let dir = std::env::temp_dir().join(format!("victory-blank-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, pixel, fully) in [
            ("black", [0, 0, 0, 255], true),
            ("transparent", [0, 0, 0, 0], true),
            ("red", [255, 0, 0, 255], false),
        ] {
            let path = dir.join(format!("{name}.png"));
            std::fs::write(&path, png(7, 5, pixel)).unwrap();
            let shot = picture(&path).unwrap();
            assert!((shot.width, shot.height) == (7, 5), "{name}: {shot:?}");
            assert!(shot.blank(), "{name} is one colour: {shot:?}");
            assert_eq!(shot.fully_black(), fully, "{name}: {shot:?}");
            assert_eq!(shot.colours, 1, "{name}: {shot:?}");
        }
        // A frame with two colours is not blank, but is excluded as a real
        // drawn scene (two-tone placeholder); three or more counts as drawn.
        let mix = victory_vulkan::png::rgba_png(2, 1, &[0, 0, 0, 255, 255, 255, 255, 255]);
        let path = dir.join("mix.png");
        std::fs::write(&path, mix).unwrap();
        let shot = picture(&path).unwrap();
        assert!(!shot.blank(), "{shot:?}");
        assert!(shot.two_colour(), "{shot:?}");
        assert!(!shot.drawn(), "{shot:?}");
        assert!(shot.line().contains("excluded"), "{}", shot.line());
        assert_eq!(shot.colours, 2, "{shot:?}");

        let rich = victory_vulkan::png::rgba_png(
            3,
            1,
            &[0, 0, 0, 255, 255, 255, 255, 255, 64, 128, 192, 255],
        );
        let path = dir.join("rich.png");
        std::fs::write(&path, rich).unwrap();
        let shot = picture(&path).unwrap();
        assert!(shot.drawn(), "{shot:?}");
        assert!(shot.line().contains("drawn:"), "{}", shot.line());
        assert_eq!(shot.colours, 3, "{shot:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_that_is_not_a_png_is_refused_by_name() {
        let dir = std::env::temp_dir().join(format!("victory-notpng-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("no.png");
        std::fs::write(&path, b"not a picture").unwrap();
        let why = picture(&path).unwrap_err();
        assert!(why.contains("not a PNG"), "{why}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_lost_device_is_counted_with_the_frame_it_started_at() {
        let lines: Vec<String> = [
            "frame presented frame=1 draws=0 drawn=0",
            "frame presented frame=3 draws=7 drawn=3",
            "the frame's Vulkan submission failed: The logical device has been lost",
            "frame presented frame=4 draws=7 drawn=0",
            "the frame's Vulkan submission failed: The logical device has been lost",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let l = losses(&lines);
        assert_eq!(l.count, 2, "{l:?}");
        assert_eq!(l.from_frame, Some(3), "{l:?}");
        assert!(l.line().unwrap().contains("from frame 3"));
        assert!(l.first.contains("lost"));
        // Nothing said about a device that was never lost.
        let quiet: Vec<String> = vec!["fine".to_owned()];
        assert!(!losses(&quiet).any());
        assert_eq!(losses(&quiet).line(), None);
    }

    #[test]
    fn warn_lines_collapse_to_their_shapes_with_counts() {
        let lines: Vec<String> = [
            "2026-12-02T04:00:00.1Z  WARN victory_gpu::queue: frame=1 draws=7",
            "2026-12-02T04:00:01.1Z  WARN victory_gpu::queue: frame=2 draws=9",
            "2026-12-02T04:00:02.1Z  WARN victory_gpu::queue: frame=3 draws=11",
            "2026-12-02T04:00:02.2Z  WARN victory_gpu::pipeline: no shader container",
            "  INFO something ordinary",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let classes = classes(&lines);
        assert_eq!(classes.len(), 2, "{classes:?}");
        assert_eq!(classes[0].count, 3, "{classes:?}");
        assert!(classes[0].shape.contains("frame draws"), "{classes:?}");
        assert_eq!(classes[0].first, "2026-12-02T04:00:00.1Z", "{classes:?}");
        assert_eq!(classes[0].last, "2026-12-02T04:00:02.1Z", "{classes:?}");
        assert_eq!(classes[1].count, 1, "{classes:?}");
    }

    #[test]
    fn dump_inspect1_thumbnail() {
        let p = std::path::Path::new("target/loop/inspect1/current.png");
        if !p.exists() {
            return;
        }
        let shot = picture(p).unwrap();
        println!(
            "size {}x{} colours={}",
            shot.width, shot.height, shot.colours
        );
        let bytes = std::fs::read(p).unwrap();
        let (w, h, rgba) = decode_rgba(&bytes).unwrap();
        let gw = 80usize;
        let gh = 22usize;
        let chars: &[u8] = b" .:-=+*#%@";
        let mut grid = String::new();
        for gy in 0..gh {
            let y0 = gy * (h as usize) / gh;
            let y1 = ((gy + 1) * (h as usize) / gh).max(y0 + 1);
            for gx in 0..gw {
                let x0 = gx * (w as usize) / gw;
                let x1 = ((gx + 1) * (w as usize) / gw).max(x0 + 1);
                let mut sum = 0u64;
                let mut n = 0u64;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let at = (y * w as usize + x) * 4;
                        let l = rgba[at] as u64 * 299
                            + rgba[at + 1] as u64 * 587
                            + rgba[at + 2] as u64 * 114;
                        sum += l / 1000;
                        n += 1;
                    }
                }
                let avg = sum / n;
                grid.push(
                    chars[(avg as usize * (chars.len() - 1) / 255).min(chars.len() - 1)] as char,
                );
            }
            grid.push('\n');
        }
        println!("\n{}", grid);
    }
    #[test]
    fn a_capture_says_what_it_did_to_the_run() {
        assert_eq!(capture_note(None, 0, 0), None);
        assert_eq!(capture_note(Some("  "), 0, 0), None);
        let wrote = capture_note(Some("3"), 1, 0).unwrap();
        assert!(
            wrote.contains("--screenshot 3") && wrote.contains("1 written"),
            "{wrote}"
        );
        assert!(wrote.contains("idle"), "{wrote}");
        let none = capture_note(Some("all"), 0, 4).unwrap();
        assert!(none.contains("no frame was written"), "{none}");
    }
}
