//! A literal point-filtered S# reads one texel, whatever sampler the host has bound.
//!
//! Without `VICTORY_SAMPLER_STATE` every sample goes through Set 1's one linear, clamp-to-edge
//! sampler, so a shader that point-samples gets a blend: `CS_MinMaxGenerateMipMaps` (the sun
//! shadow's min/max pyramid) samples at `u = n / width`, exactly between four texels, and takes
//! min/max of four such blends, which loses the extremes. The same coordinate also sits on the
//! boundary where the console and the host may round apart.
//!
//! The console turns a point sample's coordinate into fixed point with 8 subtexel bits, to
//! nearest (truncating with `TRUNC_COORD`), and takes the floor. So the texel is
//! `floor(u * size + 1/512)`, and the coordinate is moved to that texel's centre, where linear and
//! point filtering return the same value. The level is rounded the same way as the sampler's
//! point mip filter and passed as the explicit LOD.
//!
//! Only S# words that are constants in the program are seen. A wrap address is applied here
//! (modulo) while the clamping stand-in is bound; a clamp address is the sampler's own.
//! vodka (skuza-oss/vodka, GPL-3.0, `rounded_point_samples.rs`) has the rounding rule for its one
//! program. `VICTORY_POINT_SNAP=0` = old; translation-keyed.

use victory_shader::gfx10::Operand;
use victory_shader::ir::Inst;
use victory_shader::sampler_state::Sharp;
use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::trans::Glsl;
use super::{Emitter, ImageDim};

fn on() -> bool {
    std::env::var("VICTORY_POINT_SNAP").map_or(true, |v| v.trim() != "0")
}

/// `VICTORY_POINT_SNAP_SKIP_OWN` (default on, `=0` = the full snap; translation-keyed): under
/// `VICTORY_SAMPLER_STATE` the host sampler is the S#'s own `NEAREST` one with its own address modes, so
/// the texel's centre need not be computed. What is left is the console's rounding:
///
/// - An RTX 4090 takes exactly `floor(u * size)` for a nearest sample (measured 2026-12-24, widths 7 to
///   16384, 63 texel boundaries each: the step is within 2/4096 of a texel of the boundary, where a round to
///   1/256 would put it at -8/4096).
/// - `TRUNC_COORD` S#s truncate on the console too: the coordinate goes to the sampler as it is.
/// - Any other point S# rounds to 1/256 first, so a coordinate up to 1/512 of a texel below a boundary
///   (`k / size` computed a few ulps low) belongs to the next texel. Leaving that out reads the texel before it,
///   so `1 / 512` texel is added (`floor(u * size + 1/512)`, the snap's own rule): one add per axis.
///
/// A sampler that is not a literal, or not point-filtered in all of mag, min and mip, never snaps at all.
pub(crate) fn skip_own_on() -> bool {
    super::switch::default_on("VICTORY_POINT_SNAP_SKIP_OWN")
}

/// What one point sample needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Snap {
    /// Axes to wrap here (the bound sampler clamps).
    wrap: [bool; 2],
    /// Truncate the coordinate instead of rounding it on the 1/256 grid.
    truncate: bool,
    /// No mip filter: level 0. Otherwise the nearest level, at most this.
    max_level: i32,
    /// `image_sample_lz`: the explicit LOD is constant 0.0.
    pub(super) lod_zero: bool,
    /// The host sampler is this S#'s own: only the rounding is made here ([`skip_own_on`]).
    own: bool,
}

/// The snap an S# asks for: `None` unless it point-samples one texel of one level.
/// `own_sampler`: the host sampler is the S#'s own (`VICTORY_SAMPLER_STATE=1`).
fn of_sharp(w: [u32; 4], own_sampler: bool) -> Option<Snap> {
    let s = Sharp::decode(w);
    if s.mag != 0 || s.min != 0 || s.mip == 2 || s.reduction != 0 || s.unnormalized {
        return None;
    }
    if s.min_lod != 0.0 || s.lod_bias != 0.0 {
        return None;
    }
    let mut wrap = [false; 2];
    if !own_sampler {
        for (k, mode) in s.address[..2].iter().enumerate() {
            match mode {
                0 => wrap[k] = true,
                2 => {}
                _ => return None,
            }
        }
    }
    let max_level = if s.mip == 0 { 0 } else { s.max_lod.round() as i32 };
    Some(Snap { wrap, truncate: w[0] >> 27 & 1 != 0, max_level, lod_zero: false, own: false })
}

impl Emitter<'_> {
    /// The snap for a base or explicit-level 2D sample with the literal S# in `sampler`.
    pub(super) fn point_snap(&mut self, inst: &Inst, sampler: Option<Operand>, offset: bool) -> Option<Snap> {
        if !on() {
            return None;
        }
        let own_sampler = super::sampler_pick::sampler_state_on();
        let Some(Operand::Scalar { code, .. }) = sampler else {
            return None;
        };
        if code >= 100 {
            return None;
        }
        let words = self.literal_sharp_words(inst, code)?;
        let mut snap = of_sharp(words, own_sampler)?;
        snap.own = own_sampler && skip_own_on();
        if snap.own && snap.truncate {
            return None;
        }
        // A hardware offset is added to the texel before the address mode: a wrap made here
        // would come too early.
        (!offset || snap.wrap == [false; 2]).then_some(snap)
    }

    /// `coordinate` moved to the centre of the texel the console reads at `lod`, and that level.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn snapped(
        &mut self,
        b: &mut Builder,
        image_ty: Id,
        sampled: Id,
        img_dim: ImageDim,
        coordinate: Id,
        lod: Option<Id>,
        snap: Snap,
    ) -> (Id, Id) {
        let (f32_, i32_) = (self.types.f32_, self.types.i32_);
        if !self.image_query_cap {
            self.image_query_cap = true;
            b.capability(victory_spirv::ops::Capability::ImageQuery);
        }
        let image = b.image_from_sampled(image_ty, sampled);
        let (level, level_zero) = match lod {
            Some(lod) if snap.max_level > 0 && !(snap.lod_zero && super::image_query_cse::enabled()) => {
                let zero = b.constant_f32(0.0);
                let half = b.constant_f32(0.5);
                let max_f = b.constant_f32(snap.max_level as f32);
                let lod = self.glsl(b, f32_, Glsl::NMax, &[lod, zero]);
                let lod = self.glsl(b, f32_, Glsl::NMin, &[lod, max_f]);
                let lod = b.fadd(f32_, lod, half);
                let lod = b.convert_f_to_s(i32_, lod);
                let levels = b.image_query_levels(self.types.u32_, image);
                let levels = b.bitcast(i32_, levels);
                let one = b.constant_i32(1);
                let last = b.isub(i32_, levels, one);
                let limit = b.constant_i32(snap.max_level);
                let last = self.glsl(b, i32_, Glsl::SMin, &[last, limit]);
                (self.glsl(b, i32_, Glsl::SMin, &[lod, last]), false)
            }
            _ => (b.constant_i32(0), true),
        };
        let arrayed = img_dim == ImageDim::TwoDArray;
        let size_ty = b.vector(i32_, if arrayed { 3 } else { 2 });
        let size = b.image_query_size_lod(size_ty, image, level);
        let mut moved = Vec::with_capacity(3);
        for k in 0..2u32 {
            let extent = b.composite_extract(i32_, size, k);
            let n = b.convert_s_to_f(f32_, extent);
            let at = b.composite_extract(f32_, coordinate, k);
            if snap.own {
                // 1/512 of a texel, in coordinates; the sampler takes the floor and its address mode.
                let one = b.constant_f32(1.0);
                let nudge = b.constant_f32(1.0 / 512.0);
                let rcp = b.fdiv(f32_, one, n);
                let step = b.fmul(f32_, rcp, nudge);
                moved.push(b.fadd(f32_, at, step));
                continue;
            }
            let mut texels = b.fmul(f32_, at, n);
            if !snap.truncate {
                let nudge = b.constant_f32(1.0 / 512.0);
                texels = b.fadd(f32_, texels, nudge);
            }
            let mut texel = self.glsl(b, f32_, Glsl::Floor, &[texels]);
            // Only the wrap needs the texel as an integer: the floor is already one, exactly, and a coordinate
            // past the range the conversion saturates at is past the edge the sampler clamps to either way.
            // (Both conversions run at a quarter of the rate of an add; `CS_TAA2_Resolve` made 200 pairs.)
            if snap.wrap[k as usize] || !super::image_query_cse::enabled() {
                let mut whole = b.convert_f_to_s(i32_, texel);
                if snap.wrap[k as usize] {
                    whole = b.smod(i32_, whole, extent);
                }
                texel = b.convert_s_to_f(f32_, whole);
            }
            let half = b.constant_f32(0.5);
            let centre = b.fadd(f32_, texel, half);
            if super::image_query_cse::enabled() {
                let one = b.constant_f32(1.0);
                let rcp = b.fdiv(f32_, one, n);
                moved.push(b.fmul(f32_, centre, rcp));
            } else {
                moved.push(b.fdiv(f32_, centre, n));
            }
        }
        let coordinate = if arrayed {
            moved.push(b.composite_extract(f32_, coordinate, 2));
            b.composite_construct(self.types.f32_3, &moved)
        } else {
            b.composite_construct(self.types.f32_2, &moved)
        };
        let lod_f = if level_zero && super::image_query_cse::enabled() {
            b.constant_f32(0.0)
        } else {
            b.convert_s_to_f(f32_, level)
        };
        (coordinate, lod_f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texel the console reads: 8 subtexel bits (to nearest, or truncated), then the floor.
    fn console_texel(u: f32, size: u32, truncate: bool) -> i64 {
        let fixed = f64::from(u) * f64::from(size) * 256.0;
        let fixed = if truncate { fixed.floor() } else { (fixed + 0.5).floor() };
        (fixed / 256.0).floor() as i64
    }

    /// The emitted arithmetic, in `f32` as the shader runs it; `cheap` is the default form (`image_query_cse`).
    fn snapped(u: f32, size: u32, snap: Snap, axis: usize, cheap: bool) -> f32 {
        let n = size as f32;
        let mut t = u * n;
        if !snap.truncate {
            t += 1.0 / 512.0;
        }
        let mut texel = t.floor();
        if snap.wrap[axis] {
            texel = (texel as i32).rem_euclid(size as i32) as f32;
        } else if !cheap {
            texel = texel as i32 as f32;
        }
        let centre = texel + 0.5;
        if cheap { centre * (1.0 / n) } else { centre / n }
    }

    /// The snapped coordinate puts the console's texel under a linear filter with a weight that
    /// rounds to 1 at the host's 8 subtexel bits: boundaries included, wrap included.
    #[test]
    fn the_snapped_coordinate_reads_the_consoles_texel() {
        for size in [1u32, 2, 3, 165, 330, 1024, 2560, 5808, 16384] {
            for truncate in [false, true] {
                let snap = Snap { wrap: [true, false], truncate, max_level: 0, lod_zero: false, own: false };
                let step = (size / 97).max(1);
                let mut seed = 0x2545_f491u32;
                for n in (0..size * 2).step_by(step as usize) {
                    seed = seed.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
                    let jitter = (seed >> 8) as f32 / (1u32 << 24) as f32;
                    // A texel boundary, a point inside the texel, and both sides of the console's rounding step.
                    for at in [n as f32, n as f32 + jitter, n as f32 - 0.001, n as f32 - 0.01] {
                        let u = at / size as f32 - 0.5;
                        for (axis, wrap) in [(0, true), (1, false)] {
                            let want = console_texel(u, size, truncate);
                            // Skip the pairs `f32` cannot tell apart from the step itself.
                            let exact = f64::from(u) * f64::from(size) + if truncate { 0.0 } else { 1.0 / 512.0 };
                            if (exact - exact.round()).abs() < 1e-3 && exact != exact.round() {
                                continue;
                            }
                            let want = if wrap { want.rem_euclid(i64::from(size)) } else { want };
                            for cheap in [false, true] {
                                let x = f64::from(snapped(u, size, snap, axis, cheap)) * f64::from(size) - 0.5;
                                assert!((x - want as f64).abs() < 1.0 / 512.0, "size {size} u {u} truncate {truncate} wrap {wrap} cheap {cheap}: {x} != {want}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Under the S#'s own sampler, which takes `floor(u * size)` (measured on the RTX 4090), the added 1/512 of a
    /// texel gives the console's texel; the bare coordinate does not just below a boundary.
    #[test]
    fn the_nudged_coordinate_reads_the_consoles_texel_through_a_flooring_sampler() {
        let sampler = |u: f32, size: u32| (f64::from(u) * f64::from(size)).floor() as i64;
        let mut bare_wrong = 0;
        for size in [1u32, 2, 3, 165, 330, 1080, 1920, 2560, 3840, 5808] {
            for n in (0..size * 2).step_by((size / 97).max(1) as usize) {
                for off in [0.0f32, 0.3, 0.999, -0.0015, -0.0025, -0.01] {
                    let u = (n as f32 + off) / size as f32 - 0.5;
                    let exact = f64::from(u) * f64::from(size) + 1.0 / 512.0;
                    if (exact - exact.round()).abs() < 1e-3 {
                        continue;
                    }
                    let want = console_texel(u, size, false);
                    let step = (1.0 / size as f32) * (1.0 / 512.0);
                    assert_eq!(sampler(u + step, size), want, "size {size} u {u}");
                    bare_wrong += u32::from(sampler(u, size) != want);
                }
            }
        }
        assert!(bare_wrong > 100, "a bare nearest sample is off by one texel below the boundaries: {bare_wrong}");
    }

    /// Past the integer range the conversion saturates and the float does not: the same edge texel once clamped.
    #[test]
    fn a_far_coordinate_clamps_to_the_same_edge_either_way() {
        let snap = Snap { wrap: [false; 2], truncate: false, max_level: 0, lod_zero: false, own: false };
        for u in [1e12f32, -1e12, f32::INFINITY, f32::NEG_INFINITY, 1.0, -0.25, 3.0e6] {
            let [old, new] = [false, true].map(|cheap| snapped(u, 2560, snap, 0, cheap).clamp(0.0, 1.0));
            assert!((old - new).abs() < 1e-6, "{u}: {old} {new}");
        }
    }

    /// The pyramid's S# (clamp, point, point mips) snaps; a linear one, a border one under the
    /// stand-in and a biased one do not.
    #[test]
    fn only_a_one_texel_sharp_snaps() {
        let pyramid = [0x92, 0x00c0_0000, 0x1400_0000, 0];
        assert_eq!(of_sharp(pyramid, false), Some(Snap { wrap: [false; 2], truncate: false, max_level: 12, lod_zero: false, own: false }));
        assert_eq!(of_sharp([0, 0x00c0_0000, 0x1400_0000, 0], false).map(|s| s.wrap), Some([true; 2]));
        assert_eq!(of_sharp([0x92, 0x00c0_0000, 0x1450_0000, 0], false), None, "bilinear");
        assert_eq!(of_sharp([0x1b6, 0x00c0_0000, 0x1400_0000, 0], false), None, "border needs its own sampler");
        assert!(of_sharp([0x1b6, 0x00c0_0000, 0x1400_0000, 0], true).is_some());
        assert_eq!(of_sharp([0x92, 0x00c0_0000, 0x1400_0100, 0], false), None, "LOD bias");
        assert_eq!(of_sharp([0x92, 0x00c0_0000, 0x0000_0000, 0], false).map(|s| s.max_level), Some(0), "no mip filter");
        assert_eq!(of_sharp([0x92 | (1 << 27), 0x00c0_0000, 0x1400_0000, 0], false).map(|s| s.truncate), Some(true), "TRUNC_COORD");
    }

    /// Clamping `lod` to `[0, max_level]` before converting to `i32` avoids signed overflow UB
    /// for `+Inf`/huge values and maps `NaN`/negative values cleanly to level 0.
    #[test]
    fn lod_clamp_handles_nan_negative_and_huge_values() {
        let clamp_lod = |lod: f32, max_level: i32| -> i32 {
            let max_f = max_level as f32;
            let lod = if lod.is_nan() { 0.0 } else { lod.max(0.0) };
            let lod = if lod.is_nan() { max_f } else { lod.min(max_f) };
            (lod + 0.5) as i32
        };
        assert_eq!(clamp_lod(f32::NAN, 12), 0);
        assert_eq!(clamp_lod(f32::NEG_INFINITY, 12), 0);
        assert_eq!(clamp_lod(-5.0, 12), 0);
        assert_eq!(clamp_lod(0.0, 12), 0);
        assert_eq!(clamp_lod(2.4, 12), 2);
        assert_eq!(clamp_lod(2.6, 12), 3);
        assert_eq!(clamp_lod(12.0, 12), 12);
        assert_eq!(clamp_lod(1e20, 12), 12);
        assert_eq!(clamp_lod(f32::INFINITY, 12), 12);
    }
}
