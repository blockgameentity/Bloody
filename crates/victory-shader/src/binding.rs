//! What a translated shader binds, independent of how the encoding spells
//! it: the user-data dwords its root parameters fill, the immediate
//! samplers, and the root descriptors it reads. The DXIL emitter that used
//! to live next to this model is gone; the GFX10-to-SPIR-V translation and
//! anything else that binds a translated shader reads it here.
//!
//! * **User data** at `b0` in [`USER_DATA_SPACE`] (32-bit root constants or
//!   a constant buffer, per stage): dword `index` holds a root parameter's
//!   value, as [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0 and
//!   not listed.
//! * **Immediate samplers** as static samplers `s<n>` in [`SAMPLER_SPACE`],
//!   `n` the position in the sampler list (the console sampler words) and in
//!   the list of [`StaticSampler`]s (the same decoded). Comparison sampling:
//!   an immediate sampler a shader uses has a comparison filter there (bit
//!   0x80); a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors `b<i>` /
//!   `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter index; the
//!   address the title sets is the buffer's.
//!
//! Immediate samplers: the console's four sampler words (the GPU's public
//! `SQ_IMG_SAMP_WORD0-3` layout) as a D3D12 static sampler.
//!
//! Word 0: address modes x, y, z (bits 0-8, 3 each), log2 of the maximum
//! anisotropy (9-11), comparison function (12-14), reduction (29-30: 0
//! filtering, 1 minimum, 2 maximum). Word 1: minimum and maximum LOD
//! (0-11, 12-23, unsigned 4.8). Word 2: LOD bias (0-13, signed 5.8),
//! magnification and minification filters (20-21, 22-23: point, linear,
//! anisotropic point, anisotropic linear), mip filter (26-27: none, point,
//! linear). Word 3: border colour (30-31: transparent black, opaque black,
//! opaque white, custom).
//!
//! Comparison is the sampling instruction's, not the sampler's: the console
//! encodes a comparison function in every sampler (D3D's default, less or
//! equal, when unused).

use crate::native::RootType;
/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// A view-heap descriptor whose byte address can be evaluated when the draw
/// is bound, from a table base and a root constant.
///
/// The console lets a title index a descriptor table by a constant that is
/// only known at draw time, so the address cannot be resolved when the shader
/// is translated. A draw carries these and `victory-gpu` evaluates them per
/// bind; the SPIR-V side receives the resolved address in the parameter block
/// like any other root descriptor pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootIndexedView {
    /// Which root table parameter the base comes from.
    pub table_slot: u8,
    /// Which root constant holds the index.
    pub constant_slot: u8,
    /// Which dword of that constant.
    pub constant_dword: u32,
    /// Added to the evaluated address before the shift.
    pub byte_offset: u32,
    /// The entry's stride, as a log2: the table is indexed in powers of two.
    pub shift: u8,
}

/// A static sampler in D3D12 terms; the integers are the `D3D12_FILTER`,
/// `D3D12_TEXTURE_ADDRESS_MODE`, `D3D12_COMPARISON_FUNC` and
/// `D3D12_STATIC_BORDER_COLOR` values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSampler {
    pub filter: u32,
    /// U, V, W.
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border: u32,
    pub min_lod: f32,
    pub max_lod: f32,
}

// The floats come from fixed-point fields: never NaN.
impl Eq for StaticSampler {}

impl StaticSampler {
    /// The filter the host device supports.
    ///
    /// Anisotropic *point*-mip filtering is optional on a D3D12 device
    /// (`D3D12_OPTIONS19`); a device without it keeps the linear-mip
    /// approximation, which is the previous behaviour rather than a failure.
    /// The comparison, min/max reduction bits and the LOD bounds are
    /// unchanged — only the two anisotropic-point bits are swapped.
    pub fn filter_for_host(&self, aniso_point_mip_supported: bool) -> u32 {
        if !aniso_point_mip_supported && self.filter & !0x180 == 0x54 {
            self.filter | 1
        } else {
            self.filter
        }
    }

    /// Decodes the four sampler words.
    pub fn from_words(w: [u32; 4]) -> Self {
        let bits = |word: u32, at: u32, n: u32| word >> at & ((1 << n) - 1);
        // wrap, mirror, clamp, mirror once; the half-border modes have no
        // D3D form and become their nearest.
        let address = |m: u32| [1, 2, 3, 5, 3, 5, 4, 5][m as usize];
        let (mag, min, mip) = (bits(w[2], 20, 2), bits(w[2], 22, 2), bits(w[2], 26, 2));
        let reduction = match bits(w[0], 29, 2) {
            1 => 2,
            2 => 3,
            _ => 0,
        };
        let filter = if mag >= 2 || min >= 2 {
            // `0x54` is anisotropic point filtering (the anisotropic bit,
            // `0x40`, plus point mip); `filter_for_host` is what a device
            // without `D3D12_OPTIONS19` turns into linear-mip.
            0x54 | u32::from(mip == 2) | reduction << 7
        } else {
            (min & 1) << 4 | (mag & 1) << 2 | u32::from(mip == 2) | reduction << 7
        };
        let lod = |v: u32| v as f32 / 256.0;
        // Without a mip filter the base level is sampled.
        let (min_lod, max_lod) = if mip == 0 {
            (0.0, 0.0)
        } else {
            (lod(bits(w[1], 0, 12)), lod(bits(w[1], 12, 12)))
        };
        StaticSampler {
            filter,
            address: [0, 3, 6].map(|at| address(bits(w[0], at, 3))),
            mip_lod_bias: ((bits(w[2], 0, 14) << 18) as i32 >> 18) as f32 / 256.0,
            max_anisotropy: 1 << bits(w[0], 9, 3).min(4),
            comparison: bits(w[0], 12, 3) + 1,
            // shortcut: a custom border colour (type 3, a table entry) becomes
            // transparent black; upgrade when a title uses one.
            border: bits(w[3], 30, 2) % 3,
            min_lod,
            max_lod,
        }
    }
}
