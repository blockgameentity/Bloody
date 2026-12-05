//! What a per-pass dump writes, decided without a device.
//!
//! `--pass-dump <frame>` / `VICTORY_PASS_DUMP` want one picture per pass of the
//! frame, named so a directory listing reads as the frame's order, and an
//! `index.html` showing them with each pass's format, size and statistics.
//! Reading a target back needs the device; deciding *what* to read, and what
//! each file means, does not — that is this module. The passes the frame
//! recorded go in ([`PassInput`], built from what `frame_dump` already keeps);
//! the files to write come out ([`DumpPlan`]).
//!
//! # The device half, which is deliberately not wired
//!
//! Nothing here reads a pixel. The call site that would — `dump_passes` in
//! `frame_dump`, from `on_present` — must, for each [`PlannedFile`], and before
//! a later pass overwrites the target:
//!
//! 1. Get at the target's `victory_vulkan::image::Image` (`crate::target`
//!    keeps them). A pass target is made without `TRANSFER_SRC` or
//!    `HOST_TRANSFER`, and a readback needs both, so the image has to be
//!    created with them, or a copy made into one that is.
//! 2. Transition it to `vk::ImageLayout::GENERAL` and call
//!    `read_image_rgba_in(device, &image, layout)`. That decodes only
//!    `R8G8B8A8`/`B8G8R8A8` and the two float RGBA formats, which is
//!    [`Picture::Color`] and [`Picture::Hdr`] and nothing else.
//! 3. For [`Picture::Normal`], [`Picture::Depth`], [`Picture::Integer`] and
//!    [`Picture::Channel`], either extend the readback with those decodes
//!    (SNORM8/16, `D32_SFLOAT`, the `UINT` families) or leave the pass without
//!    a [`Stats`] and without a file: the plan allows both, and the index says
//!    which passes were skipped.
//! 4. Map each texel through [`super::convert::pixel`] (or
//!    [`super::convert::false_colour`] for an integer target, which needs its
//!    fields), collect the [`Stats`], and write each file through
//!    [`picture_png`] plus, for [`Picture::Hdr`], the `.f32` image beside it.
//!
//! # The writer half, which is done
//!
//! [`super::png`] is the file: an 8-bit RGBA PNG in one `IHDR`, one `IDAT` and
//! one `IEND`, with the CRC-32 and the zlib stream written here, no image crate.
//! It refuses a zero side instead of writing a corrupt file, and the same
//! pixels give the same bytes, so two dumps of one frame diff to nothing. What
//! is still missing is only step 1 above — the device read. Nothing here calls
//! the device: [`super::passes::dump_passes`] writes the index and leaves every
//! picture to the readback that does not exist yet.

use std::collections::BTreeSet;

use victory_vulkan::format::{TexelKind, channels, name, texel_kind};

/// The tonemap white point and the projection a depth pass is linearised
/// against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub white: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            white: super::convert::WHITE,
            near: super::convert::NEAR,
            far: super::convert::FAR,
        }
    }
}

/// What one pass of the recorded frame gives a dump.
#[derive(Clone, Debug, PartialEq)]
pub struct PassInput {
    /// The pass's place in the frame: its `NNN` prefix, and its order on the
    /// index page.
    pub index: usize,
    /// The pixel shader that drew into it (`PS_IntegrateEnvBRDF`), or `None`
    /// when the pass bound no pipeline the dump knows.
    pub shader: Option<String>,
    /// The first colour attachment's `VkFormat` number, or `None` for a pass
    /// recorded without one (`BeginRendering`).
    pub format: Option<i32>,
    /// Its depth-stencil attachment's format number, when it had one.
    pub depth_format: Option<i32>,
    pub width: u32,
    pub height: u32,
    /// Whether the pass recorded a draw: one that drew nothing is a clear, and
    /// its index entry says so instead of a file being written.
    pub written: bool,
    pub presented: bool,
    pub draws: usize,
    /// The pass's colour target as a raw `VkImage`, when the dump knows it:
    /// what [`super::dump::Texels`] is asked to read.
    pub image: Option<u64>,
    /// What the readback measured, when the pass was read.
    pub stats: Option<Stats>,
}

impl PassInput {
    /// A pass that drew into a colour target of `width` x `height`.
    pub fn color(index: usize, shader: &str, width: u32, height: u32) -> Self {
        Self {
            index,
            shader: Some(shader.to_owned()),
            format: Some(victory_vulkan::format::numbers::r8g8b8a8_unorm()),
            depth_format: None,
            width,
            height,
            written: true,
            presented: false,
            draws: 1,
            image: None,
            stats: None,
        }
    }

    /// The same pass into a target of another format.
    pub fn with_format(mut self, format: i32) -> Self {
        self.format = Some(format);
        self
    }

    /// The same pass with a depth attachment in `format`.
    pub fn with_depth(mut self, format: i32) -> Self {
        self.depth_format = Some(format);
        self
    }

    /// The same pass, recorded with no draw.
    pub fn unwritten(mut self) -> Self {
        self.written = false;
        self.draws = 0;
        self
    }

    /// The same pass with a readback's statistics.
    pub fn with_stats(mut self, stats: Stats) -> Self {
        self.stats = Some(stats);
        self
    }

    /// The same pass with no shader name at all.
    pub fn nameless(mut self) -> Self {
        self.shader = None;
        self
    }
}

/// Statistics of a target's texels, as a readback measured them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    /// Texels whose value is not a number, and infinite ones.
    pub nan: u64,
    pub infinite: u64,
    /// The range and mean of the first channel over the finite texels.
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    /// Texels that are not all-zero: how much of the target was written.
    pub nonzero: u64,
    pub total: u64,
}

/// What a file holds, and so how its texels become eight bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Picture {
    /// Display-encoded colour: the texels are the picture.
    Color,
    /// Linear HDR: Reinhard to the white point, then sRGB, with the value kept
    /// in a `.f32` image beside the PNG.
    Hdr,
    /// A normal in -1..1, remapped to 0..1.
    Normal,
    /// Reversed-Z depth, linearised against near/far and ramped logarithmically.
    Depth,
    /// An integer target, as a false colour.
    Integer,
    /// One channel of a single-channel target, as linear grey.
    Channel(u8),
    /// Any other format, clamped to 0..1.
    Raw,
}

impl Picture {
    /// The file's target suffix, and the index's word for the map.
    pub fn label(self) -> &'static str {
        match self {
            Self::Color => "color",
            Self::Hdr => "hdr",
            Self::Normal => "normals",
            Self::Depth => "depth",
            Self::Integer => "int",
            Self::Channel(1) => "g",
            Self::Channel(2) => "b",
            Self::Channel(3) => "a",
            Self::Channel(_) => "r",
            Self::Raw => "raw",
        }
    }
}

/// One file a dump writes.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedFile {
    /// `passes/NNN-<shader>-<target>.png`, relative to the dump's directory.
    pub path: String,
    /// The `.f32` image beside an HDR pass, whose values do not fit eight bits.
    pub raw: Option<String>,
    /// Which pass this is the picture of: the position in [`DumpPlan::passes`].
    pub pass: usize,
    pub picture: Picture,
    /// The attachment's `VkFormat` number, so the file says what its bytes were.
    pub format: i32,
    pub width: u32,
    pub height: u32,
    /// Bytes the `.f32` image occupies, zero when there is none.
    pub raw_bytes: u64,
}

/// One pass as the index lists it, including a pass that has no file.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedPass {
    pub index: usize,
    pub shader: String,
    pub format: Option<i32>,
    pub depth_format: Option<i32>,
    pub width: u32,
    pub height: u32,
    pub written: bool,
    pub presented: bool,
    pub draws: usize,
    pub stats: Option<Stats>,
    /// This pass's PNGs, in the order they are written.
    pub files: Vec<String>,
    /// Its `.f32` images, for an HDR pass.
    pub raws: Vec<String>,
    /// Why the pass has no file, when it has none.
    pub note: Option<String>,
}

/// The bytes of one planned file's picture, given its texels as 8-bit RGBA.
///
/// This is the plan's whole writer: [`super::png::rgba_png`] behind the file's
/// own size, so the call site has one thing to call per [`PlannedFile`] and a
/// pass with no pixels is a [`super::png::Error`] rather than a written file.
// The call site is the readback loop the module documentation describes.
#[allow(dead_code)]
pub fn picture_png(file: &PlannedFile, rgba: &[u8]) -> Result<Vec<u8>, super::png::Error> {
    super::png::rgba_png(file.width, file.height, rgba)
}

/// A frame's per-pass dump: what to write, and the page that shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct DumpPlan {
    pub passes: Vec<PlannedPass>,
    pub files: Vec<PlannedFile>,
    pub index_html: String,
}

/// The plan for `passes`, at the default [`Options`].
pub fn plan(passes: &[PassInput]) -> DumpPlan {
    plan_with(passes, Options::default())
}

/// The plan for `passes`, at the tonemap white point and projection `options`.
///
/// Every pass appears in [`DumpPlan::passes`] in frame order. A pass that drew
/// nothing, has no pixels, or has no attachment a picture can be made of gets a
/// note instead of a file, so the index shows what was skipped and why.
pub fn plan_with(passes: &[PassInput], options: Options) -> DumpPlan {
    let mut planned = Vec::with_capacity(passes.len());
    let mut files: Vec<PlannedFile> = Vec::new();
    let mut taken = BTreeSet::new();
    for (position, pass) in passes.iter().enumerate() {
        let shader = file_token(pass.shader.as_deref());
        let mut note = None;
        if !pass.written {
            note = Some("not written: the pass recorded no draw".to_owned());
        } else if pass.width == 0 || pass.height == 0 {
            note = Some("not written: the target has no pixels".to_owned());
        }
        let mut pngs = Vec::new();
        let mut raws = Vec::new();
        if note.is_none() {
            let attachments = pictures(pass);
            if attachments.is_empty() {
                note = Some("not written: no attachment a picture can be made of".to_owned());
            }
            for (target, picture, format) in attachments {
                let stem = format!("passes/{:03}-{shader}-{target}", pass.index);
                let path = unique(&mut taken, &format!("{stem}.png"));
                let raw = if picture == Picture::Hdr {
                    Some(unique(&mut taken, &format!("{stem}.f32")))
                } else {
                    None
                };
                let raw_bytes = raw.as_ref().map_or(0, |_| {
                    u64::from(pass.width) * u64::from(pass.height) * RAW_TEXEL_BYTES
                });
                pngs.push(path.clone());
                raws.extend(raw.clone());
                files.push(PlannedFile {
                    path,
                    raw,
                    pass: position,
                    picture,
                    format,
                    width: pass.width,
                    height: pass.height,
                    raw_bytes,
                });
            }
        }
        planned.push(PlannedPass {
            index: pass.index,
            shader: display_name(pass.shader.as_deref()),
            format: pass.format,
            depth_format: pass.depth_format,
            width: pass.width,
            height: pass.height,
            written: pass.written,
            presented: pass.presented,
            draws: pass.draws,
            stats: pass.stats,
            files: pngs,
            raws,
            note,
        });
    }
    let index_html = index(&planned, options);
    DumpPlan {
        passes: planned,
        files,
        index_html,
    }
}

/// Bytes one texel of a `.f32` image takes: the readback decodes to four floats
/// whatever the target's own format, so a value past the tonemap's white point
/// survives in it.
const RAW_TEXEL_BYTES: u64 = 16;

/// Every picture one pass's attachments give, as `(target suffix, picture,
/// format number)`.
///
/// A single-channel target is split by the channel that carries it — a glyph
/// atlas's alpha, a shadow map's and an AO buffer's red — because one grey of
/// whichever channel came first would hide the other two.
fn pictures(pass: &PassInput) -> Vec<(String, Picture, i32)> {
    let mut out = Vec::new();
    if let Some(format) = pass.format {
        match texel_kind(format) {
            TexelKind::Color => out.push(("color".to_owned(), Picture::Color, format)),
            TexelKind::ColorFloat => out.push(("hdr".to_owned(), Picture::Hdr, format)),
            TexelKind::SignedNormalizedColor => {
                out.push(("normals".to_owned(), Picture::Normal, format));
            }
            TexelKind::Integer => out.push(("int".to_owned(), Picture::Integer, format)),
            TexelKind::Depth => out.push(("depth".to_owned(), Picture::Depth, format)),
            TexelKind::SingleChannel => {
                for &channel in channels(format) {
                    let picture = Picture::Channel(channel);
                    out.push((picture.label().to_owned(), picture, format));
                }
            }
            TexelKind::Other => out.push(("raw".to_owned(), Picture::Raw, format)),
        }
    }
    // The depth attachment as well, unless the colour one already was it: a
    // pass whose only picture is its depth is one a dump is most wanted for.
    if let Some(depth) = pass.depth_format
        && texel_kind(depth) == TexelKind::Depth
        && !out.iter().any(|(_, picture, _)| *picture == Picture::Depth)
    {
        out.push(("depth".to_owned(), Picture::Depth, depth));
    }
    out
}

/// A pass's shader as the index shows it (`PS_IntegrateEnvBRDF`), or `none`
/// when the pass bound no pipeline the dump knows.
fn display_name(shader: Option<&str>) -> String {
    match shader.map(str::trim) {
        Some(name) if !name.is_empty() => name.to_owned(),
        _ => "none".to_owned(),
    }
}

/// A shader name as a file name may carry it: `ps_integrateenvbrdf`, or `pass`
/// when the pass bound no pipeline the dump knows.
fn file_token(shader: Option<&str>) -> String {
    let cleaned: String = shader
        .unwrap_or("")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_').to_owned();
    if trimmed.is_empty() {
        "pass".to_owned()
    } else {
        trimmed
    }
}

/// `wanted`, or the same path with `-2`, `-3`... before its extension when it
/// is taken: two passes with the same shader into the same target must neither
/// overwrite each other nor lose the frame's order.
fn unique(taken: &mut BTreeSet<String>, wanted: &str) -> String {
    if taken.insert(wanted.to_owned()) {
        return wanted.to_owned();
    }
    let (stem, extension) = wanted.rsplit_once('.').unwrap_or((wanted, ""));
    for n in 2.. {
        let candidate = if extension.is_empty() {
            format!("{stem}-{n}")
        } else {
            format!("{stem}-{n}.{extension}")
        };
        if taken.insert(candidate.clone()) {
            return candidate;
        }
    }
    unreachable!("the counter has no end")
}

/// The dump's `index.html`: every pass in frame order, its picture as a
/// thumbnail, and its name, formats, size and statistics.
pub fn index(passes: &[PlannedPass], options: Options) -> String {
    let mut html = String::from(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <title>pass dump</title>\n<style>\n\
         body{font:13px/1.5 ui-monospace,monospace;background:#181818;color:#ddd;margin:2rem}\n\
         h1{font-size:1.1rem}article{display:flex;gap:1rem;margin:0 0 1.5rem;align-items:flex-start}\n\
         figure{margin:0}img{max-width:480px;max-height:270px;border:1px solid #333;display:block}\n\
         .meta{max-width:34rem}.meta b{color:#fff}code{color:#9ad}\n\
         .skip{color:#a86}.presented{color:#6c6}\n\
         </style>\n</head>\n<body>\n<h1>pass dump</h1>\n",
    );
    html.push_str(&format!(
        "<p>{} passes, tonemap white {}, depth linearised against near {} and far {}.</p>\n",
        passes.len(),
        options.white,
        options.near,
        options.far
    ));
    for pass in passes {
        html.push_str("<article>\n");
        if let Some(first) = pass.files.first() {
            html.push_str(&format!(
                "<figure><img src=\"{}\" alt=\"pass {}\"></figure>\n",
                escape(first),
                pass.index
            ));
        }
        html.push_str(&format!(
            "<div class=\"meta\"><p><b>{:03} {}</b>{}{}</p>\n",
            pass.index,
            escape(&pass.shader),
            if pass.presented {
                " <span class=\"presented\">[presented]</span>"
            } else {
                ""
            },
            if pass.written {
                ""
            } else {
                " <span class=\"skip\">(no draw)</span>"
            },
        ));
        html.push_str(&format!(
            "<p>colour <code>{}</code>, depth <code>{}</code>, {}x{}, {} draws</p>\n",
            format_name(pass.format),
            format_name(pass.depth_format),
            pass.width,
            pass.height,
            pass.draws
        ));
        if let Some(stats) = pass.stats {
            html.push_str(&format!(
                "<p>min {:.4} max {:.4} mean {:.4}; {} of {} texels not zero; {} NaN, {} Inf</p>\n",
                stats.min,
                stats.max,
                stats.mean,
                stats.nonzero,
                stats.total,
                stats.nan,
                stats.infinite
            ));
        }
        for path in pass.files.iter().chain(pass.raws.iter()) {
            html.push_str(&format!("<p><code>{}</code></p>\n", escape(path)));
        }
        if let Some(note) = &pass.note {
            html.push_str(&format!("<p class=\"skip\">{}</p>\n", escape(note)));
        }
        html.push_str("</div>\n</article>\n");
    }
    html.push_str("</body>\n</html>\n");
    html
}

/// A format number as a name for the index, or `none` when a pass had no such
/// attachment.
fn format_name(format: Option<i32>) -> String {
    format.map_or_else(|| "none".to_owned(), name)
}

/// HTML-escape what a pass name or a path can carry.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests;
