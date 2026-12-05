//! What a reduction can report about a console pixel format, and the pass
//! table it renders (PLAN §24 R4).
//!
//! [`reduce::probe`] is the CPU half: a readback's bytes reduced per channel,
//! which a harness can run with no device at all. The reduction itself is a
//! device job — a compute shader writing counts and extremes into a buffer —
//! so this module is the half that needs no device:
//! [`Reduction::of`] answers, for a DXGI format number, what a count of NaN or
//! of infinity *means* there (a fact about the pass for a float, a meaningless
//! number for a UNORM/SNORM, nothing at all for an integer), what a range's
//! ends are, and what geometry the walk has (a texel, or one 4x4 BC block; the
//! packed channel widths of R11G11B10 and R9G9B9E5). [`Report`] turns a
//! frame's passes into the one-line summary and the table a log prints.
//!
//! It lives here, beside [`crate::texture::format`] and
//! [`crate::bcn::BcFormat`], because a DXGI number is already read here: this
//! crate is portable and pure, so both halves below are testable with no GPU,
//! and `victory-gpu` — which is not portable — owns only the switch
//! (`VICTORY_RANGE_PROBE`) and the device seam (`victory_gpu::range_probe`).

/// What a NaN, an infinity or a range *means* in a format's channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Numeric {
    /// A float, 10 to 32 bits wide: NaN and infinity are representable, so a
    /// count of them is a fact about the pass and must be reported.
    Float,
    /// Three 9-bit mantissas sharing the texel's 5-bit exponent (R9G9B9E5):
    /// still counted per texel, but a decoded value is `mantissa * 2^(field -
    /// 24)`, not a float's own exponent -- and field 31 is not an exponent but
    /// the saturating end, so both counts are always zero there.
    SharedExponent,
    /// An integer decoded to [0, 1]: no NaN, no infinity, and a count of
    /// either would say nothing about the pass.
    Unorm,
    /// An integer decoded to [-1, 1].
    Snorm,
    /// An integer kept as one: skipped, not counted and not ranged.
    Uint,
    /// An integer kept as one, signed.
    Sint,
    /// A depth value, reported as depth: its range's ends are the nearest and
    /// the farthest fragment, which way round depends on the projection.
    /// `float` says whether the storage can hold a NaN at all (D32_FLOAT can,
    /// D24_UNORM_S8_UINT and D16_UNORM cannot).
    Depth { float: bool },
}

impl Numeric {
    /// Whether NaN and infinity exist in the channels and are worth counting.
    pub fn float_channels(self) -> bool {
        matches!(
            self,
            Numeric::Float | Numeric::SharedExponent | Numeric::Depth { float: true }
        )
    }

    /// Whether min/max/mean mean anything (`false` for an integer).
    pub fn ranged(self) -> bool {
        !matches!(self, Numeric::Uint | Numeric::Sint)
    }
}

/// The colour space a linear value is read through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Linear,
    /// Stored bytes are sRGB-encoded, so the stored value is not the linear
    /// one: a reduction over the stored bytes measures the encoding, and one
    /// over decoded values has to say which it did.
    Srgb,
}

/// The bytes and bits one counting unit holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Bytes one counting unit occupies.
    pub bytes: u32,
    /// Texels across the unit: 1, or 4 across a BC block (a count is then per
    /// block, not per pixel).
    pub texels: u32,
    /// Bits each channel occupies, in the order the format packs them:
    /// `[11, 11, 10]` for R11G11B10, `[9, 9, 9, 5]` for R9G9B9E5. Empty for a
    /// format whose channels are whole bytes or lanes.
    pub bits: &'static [u8],
}

impl Geometry {
    const fn texel(bytes: u32) -> Geometry {
        Geometry {
            bytes,
            texels: 1,
            bits: &[],
        }
    }

    /// A texel of packed channels (see [`Geometry::bits`]).
    const fn packed(bytes: u32, bits: &'static [u8]) -> Geometry {
        Geometry {
            bytes,
            texels: 1,
            bits,
        }
    }

    /// One BC block: 4x4 texels in 8 or 16 bytes.
    const fn block(bytes: u32) -> Geometry {
        Geometry {
            bytes,
            texels: 4,
            bits: &[],
        }
    }
}

/// What one counting unit is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Texel,
    Block,
}

impl Unit {
    /// The word a report prints after the count: `px`, or `blocks`.
    pub fn word(self) -> &'static str {
        match self {
            Unit::Texel => "px",
            Unit::Block => "blocks",
        }
    }
}

/// A reduction's view of one console pixel format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reduction {
    /// DXGI format number, as the console's pipelines name it.
    pub dxgi: u32,
    /// The DXGI name, for a report.
    pub name: &'static str,
    /// Channels the reduction walks.
    pub channels: u8,
    pub numeric: Numeric,
    pub encoding: Encoding,
    pub geometry: Geometry,
}

impl Reduction {
    /// What a reduction can report about `dxgi`, or `None` for a format no
    /// reduction can read: a typeless format (a view decides its numeric kind,
    /// so the number alone is not enough), a 96-bit, 1-bit or video format.
    ///
    /// shortcut: the formats a title here renders to and samples, one line
    /// each; add a line when a title uses one this does not know.
    pub fn of(dxgi: u32) -> Option<Reduction> {
        use Encoding::{Linear, Srgb};
        use Numeric::{Depth, Float, Sint, Snorm, Uint, Unorm};

        let (name, channels, numeric, encoding, geometry) = match dxgi {
            // Float lanes.
            2 => ("R32G32B32A32_FLOAT", 4, Float, Linear, Geometry::texel(16)),
            6 => ("R32G32B32_FLOAT", 3, Float, Linear, Geometry::texel(12)),
            10 => ("R16G16B16A16_FLOAT", 4, Float, Linear, Geometry::texel(8)),
            16 => ("R32G32_FLOAT", 2, Float, Linear, Geometry::texel(8)),
            26 => (
                "R11G11B10_FLOAT",
                3,
                Float,
                Linear,
                Geometry::packed(4, &[11, 11, 10]),
            ),
            34 => ("R16G16_FLOAT", 2, Float, Linear, Geometry::texel(4)),
            41 => ("R32_FLOAT", 1, Float, Linear, Geometry::texel(4)),
            54 => ("R16_FLOAT", 1, Float, Linear, Geometry::texel(2)),
            // One exponent for the texel.
            67 => (
                "R9G9B9E5_SHAREDEXP",
                3,
                Numeric::SharedExponent,
                Linear,
                Geometry::packed(4, &[9, 9, 9, 5]),
            ),
            // UNORM.
            11 => ("R16G16B16A16_UNORM", 4, Unorm, Linear, Geometry::texel(8)),
            24 => (
                "R10G10B10A2_UNORM",
                4,
                Unorm,
                Linear,
                Geometry::packed(4, &[10, 10, 10, 2]),
            ),
            28 => ("R8G8B8A8_UNORM", 4, Unorm, Linear, Geometry::texel(4)),
            35 => ("R16G16_UNORM", 2, Unorm, Linear, Geometry::texel(4)),
            49 => ("R8G8_UNORM", 2, Unorm, Linear, Geometry::texel(2)),
            56 => ("R16_UNORM", 1, Unorm, Linear, Geometry::texel(2)),
            61 => ("R8_UNORM", 1, Unorm, Linear, Geometry::texel(1)),
            65 => ("A8_UNORM", 1, Unorm, Linear, Geometry::texel(1)),
            85 => (
                "B5G6R5_UNORM",
                3,
                Unorm,
                Linear,
                Geometry::packed(2, &[5, 6, 5]),
            ),
            86 => (
                "B5G5R5A1_UNORM",
                4,
                Unorm,
                Linear,
                Geometry::packed(2, &[5, 5, 5, 1]),
            ),
            87 => ("B8G8R8A8_UNORM", 4, Unorm, Linear, Geometry::texel(4)),
            88 => ("B8G8R8X8_UNORM", 3, Unorm, Linear, Geometry::texel(4)),
            // sRGB: a linear value read through an encoded format.
            29 => ("R8G8B8A8_UNORM_SRGB", 4, Unorm, Srgb, Geometry::texel(4)),
            91 => ("B8G8R8A8_UNORM_SRGB", 4, Unorm, Srgb, Geometry::texel(4)),
            // SNORM.
            13 => ("R16G16B16A16_SNORM", 4, Snorm, Linear, Geometry::texel(8)),
            31 => ("R8G8B8A8_SNORM", 4, Snorm, Linear, Geometry::texel(4)),
            37 => ("R16G16_SNORM", 2, Snorm, Linear, Geometry::texel(4)),
            51 => ("R8G8_SNORM", 2, Snorm, Linear, Geometry::texel(2)),
            58 => ("R16_SNORM", 1, Snorm, Linear, Geometry::texel(2)),
            63 => ("R8_SNORM", 1, Snorm, Linear, Geometry::texel(1)),
            // Integers: skipped.
            25 => (
                "R10G10B10A2_UINT",
                4,
                Uint,
                Linear,
                Geometry::packed(4, &[10, 10, 10, 2]),
            ),
            30 => ("R8G8B8A8_UINT", 4, Uint, Linear, Geometry::texel(4)),
            32 => ("R8G8B8A8_SINT", 4, Sint, Linear, Geometry::texel(4)),
            42 => ("R32_UINT", 1, Uint, Linear, Geometry::texel(4)),
            43 => ("R32_SINT", 1, Sint, Linear, Geometry::texel(4)),
            50 => ("R8G8_UINT", 2, Uint, Linear, Geometry::texel(2)),
            52 => ("R8G8_SINT", 2, Sint, Linear, Geometry::texel(2)),
            57 => ("R16_UINT", 1, Uint, Linear, Geometry::texel(2)),
            59 => ("R16_SINT", 1, Sint, Linear, Geometry::texel(2)),
            62 => ("R8_UINT", 1, Uint, Linear, Geometry::texel(1)),
            64 => ("R8_SINT", 1, Sint, Linear, Geometry::texel(1)),
            // Depth, as depth.
            20 => (
                "D32_FLOAT_S8X24_UINT",
                1,
                Depth { float: true },
                Linear,
                // The texel is 8 bytes: the depth word, then stencil and pad.
                Geometry::texel(8),
            ),
            40 => (
                "D32_FLOAT",
                1,
                Depth { float: true },
                Linear,
                Geometry::texel(4),
            ),
            45 => (
                "D24_UNORM_S8_UINT",
                1,
                Depth { float: false },
                Linear,
                Geometry::texel(4),
            ),
            55 => (
                "D16_UNORM",
                1,
                Depth { float: false },
                Linear,
                Geometry::texel(2),
            ),
            // BC: one count per 4x4 block.
            71 => ("BC1_UNORM", 3, Unorm, Linear, Geometry::block(8)),
            72 => ("BC1_UNORM_SRGB", 3, Unorm, Srgb, Geometry::block(8)),
            74 => ("BC2_UNORM", 4, Unorm, Linear, Geometry::block(16)),
            75 => ("BC2_UNORM_SRGB", 4, Unorm, Srgb, Geometry::block(16)),
            77 => ("BC3_UNORM", 4, Unorm, Linear, Geometry::block(16)),
            78 => ("BC3_UNORM_SRGB", 4, Unorm, Srgb, Geometry::block(16)),
            80 => ("BC4_UNORM", 1, Unorm, Linear, Geometry::block(8)),
            81 => ("BC4_SNORM", 1, Snorm, Linear, Geometry::block(8)),
            83 => ("BC5_UNORM", 2, Unorm, Linear, Geometry::block(16)),
            84 => ("BC5_SNORM", 2, Snorm, Linear, Geometry::block(16)),
            95 => ("BC6H_UF16", 3, Float, Linear, Geometry::block(16)),
            96 => ("BC6H_SF16", 3, Float, Linear, Geometry::block(16)),
            98 => ("BC7_UNORM", 4, Unorm, Linear, Geometry::block(16)),
            99 => ("BC7_UNORM_SRGB", 4, Unorm, Srgb, Geometry::block(16)),
            _ => return None,
        };
        Some(Reduction {
            dxgi,
            name,
            channels,
            numeric,
            encoding,
            geometry,
        })
    }

    /// What a report calls the format: the DXGI name, less a trailing
    /// `_FLOAT` when the class column already says float (`R11G11B10`).
    pub fn label(&self) -> &'static str {
        match self.numeric {
            Numeric::Float => self.name.strip_suffix("_FLOAT").unwrap_or(self.name),
            _ => self.name,
        }
    }

    /// The DXGI name, or `DXGI_FORMAT_<n>` for a number this does not classify.
    pub fn name_of(dxgi: u32) -> String {
        match Reduction::of(dxgi) {
            Some(r) => r.name.to_owned(),
            None => format!("DXGI_FORMAT_{dxgi}"),
        }
    }

    /// Whether a NaN count is meaningful here.
    pub fn counts_nan(&self) -> bool {
        self.numeric.float_channels()
    }

    /// Whether an infinity count is meaningful here.
    pub fn counts_inf(&self) -> bool {
        self.numeric.float_channels()
    }

    /// Whether min/max/mean are meaningful here (not for an integer).
    pub fn ranges(&self) -> bool {
        self.numeric.ranged()
    }

    pub fn is_srgb(&self) -> bool {
        self.encoding == Encoding::Srgb
    }

    pub fn is_depth(&self) -> bool {
        matches!(self.numeric, Numeric::Depth { .. })
    }

    pub fn unit(&self) -> Unit {
        if self.geometry.texels == 1 {
            Unit::Texel
        } else {
            Unit::Block
        }
    }

    /// Counting units a `width` x `height` image holds: texels, or BC blocks
    /// (which rounds each edge up to a whole 4x4 block).
    pub fn units(&self, width: u32, height: u32) -> u64 {
        let texels = u64::from(self.geometry.texels.max(1));
        let w = u64::from(width).div_ceil(texels);
        let h = u64::from(height).div_ceil(texels);
        w * h
    }

    /// For a depth format, what a range's `min` and then its `max` are, given
    /// which way the pass's projection puts Z: a reversed-Z buffer's smallest
    /// value is its farthest fragment. `None` for anything not depth.
    pub fn depth_ends(&self, reversed_z: bool) -> Option<(&'static str, &'static str)> {
        if !self.is_depth() {
            return None;
        }
        Some(if reversed_z {
            ("farthest", "nearest")
        } else {
            ("nearest", "farthest")
        })
    }
}

mod reduce;
mod report;

pub use reduce::{Channel, Probe, probe};
pub use report::{Pass, Report, Stats};
