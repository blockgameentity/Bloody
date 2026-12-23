//! The console sampler descriptor (S#, `SQ_IMG_SAMP_WORD0..3`) as the state a
//! Vulkan sampler needs, and the hash both the host and a translated shader
//! use to name it (`VICTORY_SAMPLER_STATE=1`).
//!
//! Bit positions (GFX10 / RDNA2 register spec `SQ_IMG_SAMP_WORD0-3`, the same
//! fields Mesa's `sid.h` names `S_008F30..S_008F3C`):
//!
//! | word | bits | field |
//! |---|---|---|
//! | 0 | 0-2, 3-5, 6-8 | `CLAMP_X`, `CLAMP_Y`, `CLAMP_Z` (0 wrap, 1 mirror, 2 clamp-last-texel, 3 mirror-once-last-texel, 4 clamp-half-border, 5 mirror-once-half-border, 6 clamp-border, 7 mirror-once-border) |
//! | 0 | 9-11 | `MAX_ANISO_RATIO` (log2: 0 = 1x ... 4 = 16x) |
//! | 0 | 12-14 | `DEPTH_COMPARE_FUNC` (0 never, 1 less, 2 equal, 3 less-equal, 4 greater, 5 not-equal, 6 greater-equal, 7 always) |
//! | 0 | 15 | `FORCE_UNNORMALIZED` |
//! | 0 | 29-30 | `FILTER_MODE` (0 weighted average, 1 minimum, 2 maximum) |
//! | 1 | 0-11, 12-23 | `MIN_LOD`, `MAX_LOD` (unsigned 4.8 fixed point) |
//! | 2 | 0-13 | `LOD_BIAS` (signed 6.8 fixed point) |
//! | 2 | 20-21, 22-23, 24-25, 26-27 | `XY_MAG_FILTER`, `XY_MIN_FILTER`, `Z_FILTER` (0 point, 1 bilinear, 2 aniso point, 3 aniso bilinear), `MIP_FILTER` (0 none, 1 point, 2 linear) |
//! | 3 | 30-31 | `BORDER_COLOR_TYPE` (0 transparent black, 1 opaque black, 2 opaque white, 3 custom table entry) |
//!
//! The compare *function* is the sampler's; whether to compare is the
//! instruction's (`image_sample_c*`), so one S# names two Vulkan samplers.

/// Hash bucket bits. Each half of Set 1's array is `1 << 15` entries: its lower
/// part holds the hash buckets (S# the shader reads at run time: heap entries,
/// patched words), its upper part the dense indices the host assigned to
/// literal S# (`dense_index`, delivered by specialization constants).
pub const BUCKET_BITS: u32 = 14;
/// First dense index of a half.
pub const DENSE_BASE: u32 = 1 << BUCKET_BITS;
/// How many sampler descriptors Set 1's array holds.
pub const SAMPLER_COUNT: u32 = 1 << (BUCKET_BITS + 2);
/// Added to an index for a comparison sample.
pub const COMPARE_HALF: u32 = 1 << (BUCKET_BITS + 1);

/// The bits of each word that change a sampler (the rest never matter to a
/// host sampler: anisotropy threshold/bias, truncation, degamma, border
/// table index, perf hints, secondary LOD bias, ...).
pub const KEEP: [u32; 4] = [0x6000_0FFF, 0x00FF_FFFF, 0x0CF0_3FFF, 0xC000_0000];
/// `DEPTH_COMPARE_FUNC`, kept only for a comparison sample.
pub const COMPARE_FUNC: u32 = 0x7 << 12;

/// The words that name a sampler, the rest masked off. `compare` keeps the
/// comparison function (a plain sample's S# may carry any, D3D's default
/// being less-equal).
pub fn canonical(w: [u32; 4], compare: bool) -> [u32; 4] {
    let mut c = [0; 4];
    for i in 0..4 {
        c[i] = w[i] & KEEP[i];
    }
    if compare {
        c[0] |= w[0] & COMPARE_FUNC;
    }
    c
}

/// The operations of the hash, so the host (`u32`) and the shader (SPIR-V
/// ids) run the same sequence. Every step is a wrapping 32-bit operation.
pub trait HashOps<T: Copy> {
    fn mul(&mut self, a: T, k: u32) -> T;
    fn xor(&mut self, a: T, b: T) -> T;
    /// `a ^ (a >> n)`.
    fn xor_shr(&mut self, a: T, n: u32) -> T;
}

/// The hash of the four canonical words, before the mask.
pub fn hash_with<T: Copy>(ops: &mut impl HashOps<T>, w: [T; 4]) -> T {
    let h = ops.mul(w[0], 0x9E37_79B1);
    let h = ops.xor_shr(h, 15);
    let h = ops.xor(h, w[1]);
    let h = ops.mul(h, 0x85EB_CA6B);
    let h = ops.xor_shr(h, 13);
    let h = ops.xor(h, w[2]);
    let h = ops.mul(h, 0xC2B2_AE35);
    let h = ops.xor_shr(h, 16);
    let h = ops.xor(h, w[3]);
    let h = ops.mul(h, 0x27D4_EB2F);
    let h = ops.xor_shr(h, 15);
    let h = ops.mul(h, 0x2C1B_3C6D);
    // Multiplies only carry upward: fold the top bits into the masked ones.
    ops.xor_shr(h, 17)
}

struct Host;

impl HashOps<u32> for Host {
    fn mul(&mut self, a: u32, k: u32) -> u32 {
        a.wrapping_mul(k)
    }
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        a ^ b
    }
    fn xor_shr(&mut self, a: u32, n: u32) -> u32 {
        a ^ (a >> n)
    }
}

/// The hash-bucket index of an S# in Set 1's sampler array: a 14-bit bucket, plus
/// [`COMPARE_HALF`] for a comparison sample. The host writes the sampler
/// there, the translated shader computes the same index from its SGPRs.
pub fn index(w: [u32; 4], compare: bool) -> u32 {
    let h = hash_with(&mut Host, canonical(w, compare));
    (h & (DENSE_BASE - 1)) | if compare { COMPARE_HALF } else { 0 }
}

/// The index of a literal S# (the shader holds it as a specialization
/// constant): a pure function of the canonical words, the *high* bits of the
/// same hash as [`index`] folded into the upper part of the half, so every
/// process (a warm, a run, an A/B side) computes the same value and the
/// pipeline keys that include it agree. Two literals can share an index (the
/// host counts it and the later one samples as the first); `dense_table_collisions`
/// measures the rate on the title's literals.
pub fn dense_index(w: [u32; 4], compare: bool) -> u32 {
    let h = hash_with(&mut Host, canonical(w, compare));
    DENSE_BASE + ((h >> 18) & (DENSE_BASE - 1)) + if compare { COMPARE_HALF } else { 0 }
}

/// A decoded S#.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sharp {
    pub address: [u8; 3],
    pub aniso_log2: u8,
    pub compare_func: u8,
    pub unnormalized: bool,
    /// 0 weighted average, 1 minimum, 2 maximum.
    pub reduction: u8,
    pub min_lod: f32,
    pub max_lod: f32,
    pub lod_bias: f32,
    /// Point 0, bilinear 1, aniso point 2, aniso bilinear 3.
    pub mag: u8,
    pub min: u8,
    pub z: u8,
    /// None 0, point 1, linear 2.
    pub mip: u8,
    pub border: u8,
}

impl Sharp {
    pub fn decode(w: [u32; 4]) -> Sharp {
        let bits = |word: u32, at: u32, n: u32| (word >> at & ((1 << n) - 1)) as u8;
        let lod = |v: u32| v as f32 / 256.0;
        Sharp {
            address: [bits(w[0], 0, 3), bits(w[0], 3, 3), bits(w[0], 6, 3)],
            aniso_log2: bits(w[0], 9, 3).min(4),
            compare_func: bits(w[0], 12, 3),
            unnormalized: w[0] >> 15 & 1 != 0,
            reduction: bits(w[0], 29, 2),
            min_lod: lod(w[1] & 0xFFF),
            max_lod: lod(w[1] >> 12 & 0xFFF),
            lod_bias: ((w[2] << 18) as i32 >> 18) as f32 / 256.0,
            mag: bits(w[2], 20, 2),
            min: bits(w[2], 22, 2),
            z: bits(w[2], 24, 2),
            mip: bits(w[2], 26, 2),
            border: bits(w[3], 30, 2),
        }
    }
}

/// A sampler in D3D12's numbering (`D3D12_SAMPLER_DESC` and the console's
/// 27-word description both reduce to this).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Desc {
    pub mag: u8,
    pub min: u8,
    pub mip: u8,
    /// Weighted average 0, minimum 1, maximum 2.
    pub reduction: u8,
    /// `D3D12_TEXTURE_ADDRESS_MODE`: 1 wrap, 2 mirror, 3 clamp, 4 border, 5 mirror-once.
    pub address: [u32; 3],
    pub max_anisotropy: u32,
    /// `D3D12_COMPARISON_FUNC` (1 never ... 8 always; 0 unstated).
    pub comparison: u32,
    pub border: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
    pub bias: f32,
}

fn fixed(v: f32, frac_bits: u32, bits: u32, signed: bool) -> u32 {
    let v = if v.is_finite() { v } else { 0.0 };
    let scaled = (v * (1 << frac_bits) as f32).round();
    let (lo, hi) = if signed {
        (-((1i64 << (bits - 1)) as f32), ((1i64 << (bits - 1)) - 1) as f32)
    } else {
        (0.0, ((1i64 << bits) - 1) as f32)
    };
    (scaled.clamp(lo, hi) as i32 as u32) & ((1 << bits) - 1)
}

const MIP_LOD_BIAS_MIN: f32 = -16.0;
const MIP_LOD_BIAS_MAX: f32 = 15.99;

/// Secondary bias is signed 1.4 (`-2.0 ..= 31/16`). Combines the two fields while preserving `-0.0` on a lone primary.
fn level_bias(primary: f32, secondary: f32) -> f32 {
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let primary = finite(primary);
    let secondary = finite(secondary).clamp(-2.0, 31.0 / 16.0);
    let sum = if secondary == 0.0 { primary } else { primary + secondary };
    sum.clamp(MIP_LOD_BIAS_MIN, MIP_LOD_BIAS_MAX)
}

impl Desc {
    /// A `D3D12_SAMPLER_DESC`'s 13 words.
    pub fn from_d3d12(w: &[u32; 13]) -> Desc {
        let f = |i: usize| f32::from_bits(w[i]);
        let filter = w[0];
        let aniso = filter & 0x40 != 0;
        let level = |bit: u32| if aniso { 3 } else { (filter >> bit & 1) as u8 };
        Desc {
            mag: level(2),
            min: level(4),
            mip: if filter & 1 != 0 { 2 } else { 1 },
            reduction: match filter >> 7 & 3 {
                2 => 1,
                3 => 2,
                _ => 0,
            },
            address: [w[1], w[2], w[3]],
            max_anisotropy: w[5],
            // A comparison filter (reduction 1) compares with this function.
            comparison: w[6],
            border: [f(7), f(8), f(9), f(10)],
            min_lod: f(11),
            max_lod: f(12),
            bias: f(4),
        }
    }

    /// The console's sampler description (27 words, `CreateSamplerX`): the
    /// layout `victory-gpu`'s `sampler::console` reads.
    pub fn from_console(w: &[u32; 27]) -> Desc {
        let f = |i: usize| f32::from_bits(w[i]);
        Desc {
            mag: w[1].min(3) as u8,
            min: w[2].min(3) as u8,
            mip: w[3].min(2) as u8,
            reduction: w[5].min(2) as u8,
            address: [w[6], w[7], w[8]],
            max_anisotropy: w[13],
            comparison: w[16],
            border: [f(17), f(18), f(19), f(20)],
            min_lod: f(9),
            max_lod: f(10),
            bias: level_bias(f(11), f(12)),
        }
    }

    /// The four S# words these fields make.
    pub fn to_sharp(&self) -> [u32; 4] {
        let address = |m: u32| match m {
            2 => 1,
            3 => 2,
            4 => 6,
            5 => 3,
            _ => 0,
        };
        let aniso = self.max_anisotropy.clamp(1, 16).ilog2();
        let compare = match self.comparison {
            1..=8 => self.comparison - 1,
            _ => 3,
        };
        let w0 = address(self.address[0])
            | address(self.address[1]) << 3
            | address(self.address[2]) << 6
            | aniso << 9
            | compare << 12
            | u32::from(self.reduction.min(2)) << 29;
        let w1 = fixed(self.min_lod, 8, 12, false) | fixed(self.max_lod, 8, 12, false) << 12;
        let w2 = fixed(self.bias, 8, 14, true)
            | u32::from(self.mag.min(3)) << 20
            | u32::from(self.min.min(3)) << 22
            | u32::from(self.mip.min(2)) << 26;
        let [r, g, b, a] = self.border;
        let border = match (r, g, b, a) {
            (0.0, 0.0, 0.0, 0.0) => 0,
            (0.0, 0.0, 0.0, 1.0) => 1,
            (1.0, 1.0, 1.0, 1.0) => 2,
            _ => 3,
        };
        [w0, w1, w2, border << 30]
    }
}

#[cfg(test)]
#[path = "sampler_state_tests.rs"]
mod tests;
