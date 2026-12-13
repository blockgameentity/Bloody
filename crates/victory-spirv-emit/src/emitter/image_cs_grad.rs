//! Implicit-derivative `image_sample*` in a compute program.
//!
//! The console runs a compute wave in whole-quad mode: an `image_sample` with no `_l`/`_lz`/`_d`
//! takes its level from the coordinate differences between the lanes of each quad (lanes 4k..4k+3,
//! top left, top right, bottom left, bottom right). SPIR-V compute has no implicit derivatives
//! here (no `DerivativeGroup*` mode), so such a sample read level 0 (`emit_sample_with`): 1,842
//! instructions in 761 compute programs sampled the base level of minified textures. Now the
//! quad's lanes are read with `OpGroupNonUniformQuadBroadcast` and the sample is made by explicit
//! gradients: across x lane 1's coordinates less lane 0's, across y lane 2's less lane 0's, for
//! the spatial components (not the array layer). A bias scales both by `2^bias` (the level they
//! select is the one the bias moves to, their ratio is kept). Semantics from vodka (larp-shader,
//! `crates/larp-shader/src/emit/lower.rs`, `image`, the `60 | 61 if threads.is_some()` arm;
//! GPL-3.0). As on the console, a lane the quad's neighbours need must be active.
//! `VICTORY_CS_SAMPLE_GRAD=0` keeps level 0 (translation-keyed).

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::ops::Capability;

use super::trans::Glsl;
use super::{Emitter, ImageDim};

/// `VICTORY_CS_SAMPLE_GRAD=0`: an implicit sample in a compute program reads level 0. On by default.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CS_SAMPLE_GRAD").map_or(true, |v| v.trim() != "0"))
}

impl Emitter<'_> {
    /// The quad gradients `(ddx, ddy)` of `coordinate` (shaped for `img_dim`), scaled by
    /// `2^bias` when there is a bias; `None` for an alias with no gradient form (multisampled).
    pub(super) fn quad_gradients(
        &mut self,
        b: &mut Builder,
        coordinate: Id,
        img_dim: ImageDim,
        bias: Option<Id>,
    ) -> Option<(Id, Id)> {
        let spatial = match img_dim {
            ImageDim::OneD | ImageDim::OneDArray => 1,
            ImageDim::TwoD | ImageDim::TwoDArray => 2,
            ImageDim::ThreeD => 3,
            ImageDim::Ms | ImageDim::MsArray => return None,
        };
        if !self.quad_cap {
            self.quad_cap = true;
            b.capability(Capability::GroupNonUniformQuad);
        }
        let f32_ = self.types.f32_;
        let ty = match img_dim {
            ImageDim::OneD => f32_,
            ImageDim::OneDArray | ImageDim::TwoD => self.types.f32_2,
            ImageDim::TwoDArray | ImageDim::ThreeD => self.types.f32_3,
            ImageDim::Ms | ImageDim::MsArray => return None,
        };
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let lane: Vec<Id> = (0..3)
            .map(|k| {
                let index = b.constant_u32(k);
                b.group_quad_broadcast(ty, group, coordinate, index)
            })
            .collect();
        let scale = bias.map(|bias| self.glsl(b, f32_, Glsl::Exp2, &[bias]));
        let mut out = [lane[1], lane[2]];
        for (slot, from) in out.iter_mut().zip([lane[1], lane[2]]) {
            let mut parts = Vec::with_capacity(spatial);
            for c in 0..spatial {
                let (a, o) = if spatial == 1 && img_dim == ImageDim::OneD {
                    (from, lane[0])
                } else {
                    (b.composite_extract(f32_, from, c as u32), b.composite_extract(f32_, lane[0], c as u32))
                };
                let mut d = b.fsub(f32_, a, o);
                if let Some(s) = scale {
                    d = b.fmul(f32_, d, s);
                }
                parts.push(d);
            }
            *slot = if spatial == 1 {
                parts[0]
            } else {
                let vec = if spatial == 2 { self.types.f32_2 } else { self.types.f32_3 };
                b.composite_construct(vec, &parts)
            };
        }
        Some((out[0], out[1]))
    }

    /// The `_b` bias at address dword `idx`: whole f32, or the low f16 half under `a16`.
    pub(super) fn image_bias(
        &mut self,
        b: &mut Builder,
        inst: &victory_shader::ir::Inst,
        addr: &[victory_shader::gfx10::Operand],
        idx: usize,
        a16: bool,
    ) -> Id {
        if !(a16 && a16_bias_on()) {
            return self.image_addr_f32(b, inst, addr, idx);
        }
        let Some(word) = self.image_addr_word(b, inst, addr, idx) else {
            return b.constant_f32(0.0);
        };
        let uword = b.bitcast(self.types.u32_, word);
        let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[uword]);
        b.composite_extract(self.types.f32_, pair, 0)
    }

    /// A cube's `(s, t, face)` with `s`, `t` taken from `[1, 2]` to `[0, 1]`.
    pub(super) fn cube_face_coords(&mut self, b: &mut Builder, coord: Id) -> Id {
        if !cube_face_on() {
            return coord;
        }
        let f32_ = self.types.f32_;
        let one = b.constant_f32(1.0);
        let s = b.composite_extract(f32_, coord, 0);
        let t = b.composite_extract(f32_, coord, 1);
        let z = b.composite_extract(f32_, coord, 2);
        let (s, t) = (b.fsub(f32_, s, one), b.fsub(f32_, t, one));
        b.composite_construct(self.types.f32_3, &[s, t, z])
    }
}

/// `VICTORY_A16_BIAS=0`: with `a16` the `_b` bias is read as a whole f32 dword, as before.
/// On by default: the ISA keeps the bias dword whole but holds an f16 in its low half
/// (LLVM `SIISelLowering::lowerImage`: "bias is of type half but occupies full 32-bit";
/// vodka `lower.rs` `read_bias`).
pub(crate) fn a16_bias_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_A16_BIAS").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_CUBE_FACE_COORD=0`: a `dim:CUBE` sample hands the sampler `(s, t)` as the shader
/// computed them. On by default: the shader adds 1.5 (`s = sc / |ma| + 1.5`, so `[1, 2]`), and
/// the face coordinate the 2D-array alias samples is `s - 1` in `[0, 1]` (vodka `cube_direction`:
/// `2s - 3` is the direction component). Left as is, a clamping sampler reads the face's corner.
pub(crate) fn cube_face_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CUBE_FACE_COORD").map_or(true, |v| v.trim() != "0"))
}
