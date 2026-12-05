//! The image rules of a per-pass dump (PLAN §24 R3): what picture a target is
//! made into, decided from the format the console wrote it in.
//!
//! [`super::plan`] decides *which* files a frame writes and how a texel
//! becomes eight bits ([`super::convert`]); this module is the question in
//! between — is this attachment a colour, a reversed-Z depth, a shadow atlas, an
//! occlusion buffer, one channel of a G-buffer, an integer to false-colour — and
//! answers it from the recorded `VkFormat` number alone, with one function per
//! kind of target. A format with no picture at all is [`Refused`], **named**:
//! the alternative is a zero-filled image that reads as a pass which wrote
//! nothing, which is the one wrong answer a dump must never give.
//!
//! # What the numbers are
//!
//! A pass records `handles::format_bits`, so these are Vulkan's numbering and
//! *not* the console's DXGI numbering [`victory_vulkan::format::from_console`]
//! takes. Reading one as the other would call half the targets unsupported.
//!
//! # Where the name comes in, and where it does not
//!
//! Two kinds cannot be told from a format: a shadow atlas is a `D32_SFLOAT` like
//! any depth, and an occlusion mask is a red channel like a glyph atlas's
//! coverage. The pixel shader's name — R2 named them for exactly this — decides
//! those, and *only* those, and only where the format permits the answer: a
//! colour target whose shader is called `PS_ShadowedFoliage` is a lit surface
//! and stays [`Kind::Color`]. [`effect`] is the hint; [`images`] is the rule.
//!
//! # What the harness calls
//!
//! Nothing here reads a pixel or writes a file. `apps/victory` (or the readback
//! loop `frame_dump::passes` documents) calls [`images`] for each colour
//! attachment and [`depth_image`] for the depth one, gets a [`Kind`] per file,
//! and reads the texels through the readback the plan's module documentation
//! lists. A [`Refused`] becomes that pass's note on the index page and no file
//! at all.

// Nothing calls these yet: the readback that would ask is the half that needs
// a device (`passes::dump_passes`), so the rules are tests-only until it lands.
#![cfg_attr(not(test), allow(dead_code))]

use victory_vulkan::format::{TexelKind, channels, texel_kind};

/// Which way a depth target's range runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Axis {
    /// Reversed-Z: the near plane is 1.0 and the far plane is 0.0, which is
    /// what the console's viewports ask for (`victory_vulkan::raster`), so it
    /// is the default and the answer for every title pass.
    #[default]
    Reversed,
    /// Ordinary: near 0.0, far 1.0. A debug or post projection, and the reason
    /// the linearisation cannot be a constant.
    Ordinary,
}

/// One target's picture, as the kind of map that makes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// Display-encoded colour: the texels are the picture.
    Color,
    /// Linear HDR, Reinhard-tonemapped to the dump's white point — and the raw
    /// floats kept beside the PNG, because the curve is a loss.
    Hdr,
    /// A normal in -1..1, remapped to 0..1.
    Normal,
    /// A depth, linearised against near and far the way its axis runs.
    Depth(Axis),
    /// A shadow map or atlas: a depth too, but the picture a bias or an acne is
    /// judged on, so it is named as one.
    Shadow(Axis),
    /// An occlusion buffer: one value, white where nothing occludes, shown
    /// linear — a black pixel of it is a correct answer and must not be
    /// mistaken for an empty target.
    AmbientOcclusion,
    /// An integer target (ids, a pick buffer, a counter), as a false colour
    /// with its own raw fields beside it.
    Integer,
    /// One channel of a single-channel target, whichever carries it.
    Channel(u8),
    /// One channel of a G-buffer, split out so a normal's blue or a coverage's
    /// red is a file rather than a component of one.
    Gbuffer(u8),
}

impl Kind {
    /// The file's target suffix, and the index's word for the map.
    pub fn label(self) -> String {
        match self {
            Self::Color => "color",
            Self::Hdr => "hdr",
            Self::Normal => "normals",
            Self::Depth(_) => "depth",
            Self::Shadow(_) => "shadow",
            Self::AmbientOcclusion => "ao",
            Self::Integer => "int",
            Self::Channel(0) => "r",
            Self::Channel(1) => "g",
            Self::Channel(2) => "b",
            Self::Channel(_) => "a",
            Self::Gbuffer(0) => "gb_r",
            Self::Gbuffer(1) => "gb_g",
            Self::Gbuffer(2) => "gb_b",
            Self::Gbuffer(_) => "gb_a",
        }
        .to_owned()
    }

    /// Whether eight bits lose the values, so they are kept beside the PNG: an
    /// HDR target's `.f32` image, or an integer target's own fields.
    pub fn keeps_raw(self) -> bool {
        matches!(self, Self::Hdr | Self::Integer)
    }

    /// This kind as the plan's picture: the map that turns a texel into bytes.
    pub fn picture(self) -> super::plan::Picture {
        use super::plan::Picture;
        match self {
            Self::Color => Picture::Color,
            Self::Hdr => Picture::Hdr,
            Self::Normal => Picture::Normal,
            // A shadow atlas is linearised the same way; what differs is the
            // name of the file and what its reader is looking for.
            Self::Depth(_) | Self::Shadow(_) => Picture::Depth,
            Self::Integer => Picture::Integer,
            Self::Channel(channel) | Self::Gbuffer(channel) => Picture::Channel(channel),
            // A value, not a colour: linear grey, not sRGB.
            Self::AmbientOcclusion => Picture::Raw,
        }
    }

    /// The axis a depth-like kind is linearised along; a kind that is not one
    /// answers the console's default so a caller needs no branch.
    pub fn axis(self) -> Axis {
        match self {
            Self::Depth(axis) | Self::Shadow(axis) => axis,
            _ => Axis::Reversed,
        }
    }
}

/// Why a target has no picture: answered instead of an image of zeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The number names no format this backend makes an image of — the
    /// unknown sentinel, a video or palettized layout, or a block-compressed
    /// one a readback would have to decode first.
    NoPicture(i32),
}

impl Refused {
    /// The format's own name and why it was refused: the note a dump's index
    /// prints in place of a file.
    pub fn by_name(self) -> String {
        match self {
            Self::NoPicture(bits) => format!(
                "refused: {} has no picture this dump can read back",
                victory_vulkan::format::name(bits)
            ),
        }
    }
}

/// What a pass's shader name says it was: a hint [`images`] honours only where
/// the format cannot decide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// A shadow map or atlas.
    Shadow,
    /// Ambient occlusion, mask or composite.
    AmbientOcclusion,
    /// A G-buffer, whose channels are the files.
    Gbuffer,
    /// A post-process intermediate.
    Post,
    /// Nothing the name says.
    Other,
}

/// The effect `shader` names, from its words: `PS_ShadowAtlas`,
/// `CS_AmbientOcclusionApply`, `GBuffer_Normals`, `CS_BloomDown`.
///
/// The stage comes first in the console's names (`ps_`, `cs_`, `gs_`), so the
/// effect is looked for anywhere in them. Words are split on anything that is
/// not a letter or a digit, which is what keeps `ao` from matching inside
/// `chaos`; a compound stem is matched on the joined words.
pub fn effect(shader: &str) -> Effect {
    let words: Vec<String> = shader
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    let joined = words.concat();
    let word = |wanted: &str| words.iter().any(|w| w == wanted);
    if joined.contains("shadow") || joined.contains("sunmap") || word("cascade") || word("cascades")
    {
        Effect::Shadow
    } else if joined.contains("ambientocclusion") || joined.contains("ssao") || joined.contains("occlusion")
        || word("ao")
    {
        Effect::AmbientOcclusion
    } else if joined.contains("gbuffer") || word("normal") || word("normals") {
        Effect::Gbuffer
    } else if joined.contains("bloom") || joined.contains("tonemap") || joined.contains("exposure")
        || word("post")
    {
        Effect::Post
    } else {
        Effect::Other
    }
}

/// The pictures a colour attachment in `format` is made into, in the order they
/// are written, or why it is made into none.
pub fn images(format: i32, effect: Effect) -> Result<Vec<Kind>, Refused> {
    images_along(format, effect, Axis::default())
}

/// [`images`] with the projection a depth-like target runs.
pub fn images_along(format: i32, effect: Effect, axis: Axis) -> Result<Vec<Kind>, Refused> {
    Ok(match texel_kind(format) {
        // Display colour, whatever its channel order: the texels are the
        // picture, and a G-buffer is the one case where they are not.
        TexelKind::Color => match effect {
            Effect::Gbuffer => gbuffer_target(format),
            _ => vec![color_target()],
        },
        TexelKind::ColorFloat => match effect {
            Effect::Gbuffer => gbuffer_target(format),
            _ => vec![hdr_target()],
        },
        // A signed-normalised target is a normal whatever the shader is called:
        // that is the format the title packs a normal in, and its own picture
        // is the map a reader wants.
        TexelKind::SignedNormalizedColor => vec![normal_target()],
        TexelKind::Depth => vec![depth_target(axis, effect == Effect::Shadow)],
        TexelKind::Integer => vec![integer_target()],
        TexelKind::SingleChannel => vec![single_target(
            format,
            effect == Effect::AmbientOcclusion,
        )],
        TexelKind::Other => return Err(Refused::NoPicture(format)),
    })
}

/// The picture of a depth-stencil attachment in `format`, or why it has none.
///
/// The depth is a picture even when the colour attachment is not (a depth
/// prepass, a shadow atlas), which is the pass a dump is most often wanted for.
pub fn depth_image(format: i32, effect: Effect) -> Result<Kind, Refused> {
    depth_image_along(format, effect, Axis::default())
}

/// [`depth_image`] with the projection the pass's viewport states.
pub fn depth_image_along(format: i32, effect: Effect, axis: Axis) -> Result<Kind, Refused> {
    match texel_kind(format) {
        TexelKind::Depth => Ok(depth_target(axis, effect == Effect::Shadow)),
        _ => Err(Refused::NoPicture(format)),
    }
}

/// A display-encoded colour target: 8 or 10 bits a channel, already 0..1.
fn color_target() -> Kind {
    Kind::Color
}

/// A float or shared-exponent colour target: nothing about it is 0..1, so it
/// is tonemapped and its values are kept.
fn hdr_target() -> Kind {
    Kind::Hdr
}

/// A signed-normalised target: a normal in -1..1.
fn normal_target() -> Kind {
    Kind::Normal
}

/// A depth target, reversed-Z unless the pass says otherwise, named as a
/// shadow map when the shader that wrote it says it is one.
fn depth_target(axis: Axis, shadow: bool) -> Kind {
    if shadow {
        Kind::Shadow(axis)
    } else {
        Kind::Depth(axis)
    }
}

/// An integer target: ids or counters, which are a false colour and their raw
/// fields, never a clamped 0..1 that would show every id as white.
fn integer_target() -> Kind {
    Kind::Integer
}

/// A single-channel target: the channel that carries it, or an occlusion
/// buffer when the pass says that is what it is.
///
/// A glyph atlas carries its coverage in alpha and an occlusion buffer its
/// value in red, so taking whichever channel came first would show one of them
/// as a black sheet.
fn single_target(format: i32, occlusion: bool) -> Kind {
    match channels(format) {
        [3] if occlusion => Kind::AmbientOcclusion,
        [3] => Kind::Channel(3),
        _ if occlusion => Kind::AmbientOcclusion,
        [channel] => Kind::Channel(*channel),
        _ => Kind::Channel(0),
    }
}

/// A G-buffer's channels, one file each.
fn gbuffer_target(format: i32) -> Vec<Kind> {
    let channels = channels(format);
    if channels.is_empty() {
        return vec![Kind::Gbuffer(0)];
    }
    channels.iter().copied().map(Kind::Gbuffer).collect()
}

#[cfg(test)]
mod tests;
