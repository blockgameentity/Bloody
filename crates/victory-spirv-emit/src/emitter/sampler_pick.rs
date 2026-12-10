//! `VICTORY_SAMPLER_STATE=1`: the sampler of an `image_sample*` is the one
//! its S# names, not Set 1's one stand-in.
//!
//! The four S# words are in four SGPRs (a literal built by `s_mov_b32`, or
//! words the host wrote into the sampler heap slot the shader loaded from:
//! `descriptor::create_sampler`). The shader masks them to the fields a host
//! sampler has (`victory_shader::sampler_state::canonical`), hashes them with
//! the same steps the host runs (`hash_with`) and samples the combined
//! image's image through `samplers[index]` (Set 1 binding 1, `OpSampledImage`).
//! A comparison sample (`image_sample_c*`) uses the upper half of the array,
//! whose samplers compare with the S#'s function.

use std::collections::HashMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Value};
use victory_shader::sampler_state::{BUCKET_BITS, COMPARE_HALF, HashOps, hash_with};
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;

/// Whether the translation picks samplers from S# (the cache keys carry the
/// variable: `shader_cache::KEYED`, `fast_cache`, `emitter` key).
pub(crate) fn sampler_state_on() -> bool {
    std::env::var("VICTORY_SAMPLER_STATE").is_ok_and(|v| v == "1")
}

/// The hash steps on SPIR-V `i32` ids (multiply and xor wrap; the shift is logical).
struct Ids<'b> {
    b: &'b mut Builder,
    ty: Id,
}

impl HashOps<Id> for Ids<'_> {
    fn mul(&mut self, a: Id, k: u32) -> Id {
        let k = self.b.constant_i32(k as i32);
        self.b.imul(self.ty, a, k)
    }
    fn xor(&mut self, a: Id, c: Id) -> Id {
        self.b.bitwise_xor(self.ty, a, c)
    }
    fn xor_shr(&mut self, a: Id, n: u32) -> Id {
        let n = self.b.constant_i32(n as i32);
        let s = self.b.shift_right_logical(self.ty, a, n);
        self.b.bitwise_xor(self.ty, a, s)
    }
}

/// The values the program gives SGPRs with `s_mov_b32` / `s_movk_i32` of a
/// constant: where a literal S# is found.
pub(crate) fn literal_values(blocks: &[victory_shader::ir::Block]) -> HashMap<Value, u32> {
    let mut map = HashMap::new();
    for inst in blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            continue;
        };
        let word = match (inst.name(), src.first(), imm) {
            ("s_mov_b32", Some(Operand::Literal(v)), _) => *v,
            ("s_mov_b32", Some(Operand::Const(c)), _) => super::operands::const_value(*c) as u32,
            ("s_movk_i32", _, Some(k)) => i32::from(*k as i16) as u32,
            _ => continue,
        };
        if let Some((_, v)) = inst.writes.first() {
            map.insert(*v, word);
        }
    }
    map
}

impl Emitter<'_> {
    /// The literal S# the instruction's sampler operand holds, when all four
    /// words are constants the program set; recorded in `self.samplers` for
    /// the host to make (`Shader::samplers`).
    fn literal_sharp(&mut self, inst: &Inst, code: u8) -> Option<[u32; 4]> {
        let map = self.literals.get_or_init(|| literal_values(&self.ir.blocks));
        let mut w = [0u32; 4];
        for (k, slot) in w.iter_mut().enumerate() {
            let reg = victory_shader::ir::Reg::S(code.wrapping_add(k as u8));
            *slot = *map.get(&inst.read(reg)?)?;
        }
        Some(w)
    }

    /// The index into Set 1's sampler array for the S# in `sampler`'s four
    /// SGPRs, or `None` when the shader has no array (switch off, an
    /// operand that is not an SGPR range).
    pub(super) fn sampler_index(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        sampler: Option<Operand>,
        compare: bool,
    ) -> Option<Id> {
        if self.types.sampler_array == Id(0) {
            return None;
        }
        let Some(Operand::Scalar { code, .. }) = sampler else {
            return None;
        };
        if code >= 100 {
            return None;
        }
        if let Some(w) = self.literal_sharp(inst, code) {
            // Both variants are made by the host from the words.
            if !self.samplers.contains(&w) {
                self.samplers.push(w);
            }
        }
        let ty = self.types.i32_;
        let keep = [0x6000_0FFFu32 | if compare { 0x7000 } else { 0 }, 0x00FF_FFFF, 0x0CF0_3FFF, 0xC000_0000];
        let mut words = [Id(0); 4];
        for (k, word) in words.iter_mut().enumerate() {
            let raw = self.bits_of(b, inst, Operand::Scalar { code: code + k as u8, dwords: 1 });
            let mask = b.constant_i32(keep[k] as i32);
            *word = b.bitwise_and(ty, raw, mask);
        }
        let h = hash_with(&mut Ids { b, ty }, words);
        let mask = b.constant_i32((COMPARE_HALF - 1) as i32);
        let bucket = b.bitwise_and(ty, h, mask);
        debug_assert!(COMPARE_HALF == 1 << BUCKET_BITS);
        Some(if compare {
            let half = b.constant_i32(COMPARE_HALF as i32);
            b.bitwise_or(ty, bucket, half)
        } else {
            bucket
        })
    }

    /// `sampled` (a combined image sampler) with the sampler `index` of the
    /// array in place of its own.
    pub(super) fn with_sampler(
        &mut self,
        b: &mut Builder,
        image: Id,
        sampled_ty: Id,
        sampled: Id,
        index: Id,
    ) -> Id {
        let img = b.image_from_sampled(image, sampled);
        let ptr = b.pointer(StorageClass::UniformConstant, self.types.sampler_ty);
        let at = b.access_chain(ptr, self.types.sampler_array, &[index]);
        let sampler = b.load(self.types.sampler_ty, at);
        b.sampled_image(sampled_ty, img, sampler)
    }
}

impl Emitter<'_> {
    /// `image_sample_c*`: the comparison of `dref` against the depth texture,
    /// returned in all four channels (a scalar in hardware's `x`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sample_dref(
        &mut self,
        b: &mut Builder,
        sampled: Id,
        coordinate: Id,
        dref: Id,
        grad: Option<(Id, Id)>,
        explicit_lod: Option<Id>,
        bias: Option<Id>,
    ) -> Id {
        use victory_spirv::builder::ImageOperands;
        let f32_ = self.types.f32_;
        let pixel = self.stage() == crate::module::Stage::Pixel;
        let r = if let Some((ddx, ddy)) = grad {
            b.image_sample_dref_explicit_lod(f32_, sampled, coordinate, dref, ImageOperands::Some(0x4, &[ddx, ddy]))
        } else if let Some(lod) = explicit_lod {
            b.image_sample_dref_explicit_lod(f32_, sampled, coordinate, dref, ImageOperands::Some(0x2, &[lod]))
        } else if pixel {
            match bias {
                Some(bias) => b.image_sample_dref_implicit_lod(f32_, sampled, coordinate, dref, ImageOperands::Some(0x1, &[bias])),
                None => b.image_sample_dref_implicit_lod(f32_, sampled, coordinate, dref, ImageOperands::None),
            }
        } else {
            let lod = b.constant_f32(0.0);
            b.image_sample_dref_explicit_lod(f32_, sampled, coordinate, dref, ImageOperands::Some(0x2, &[lod]))
        };
        b.composite_construct(self.types.f32_4, &[r, r, r, r])
    }
}
