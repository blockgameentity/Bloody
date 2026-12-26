//! A T#'s numeric fields from the image it names (`VICTORY_TSHARP_FIELDS`, on unless `0`).
//!
//! Console semantics: an image descriptor (T#, 8 dwords) holds the image's shape as bit
//! fields, and the console's compiler reads them with scalar ALU work instead of
//! `image_get_resinfo` (`GetDimensions()` inlined): `ShallowWaterSim:CS_MinTimestepReduce`
//! f85a2c1918c69d74 takes `width = (s9 >> 30 | s10 << 2) & 0xffff` + 1,
//! `height = bfe(s10, 14, 16)` + 1 and `base level = bfe(s11, 12, 4)`, then bounds its
//! `image_load`s by `width >> base`, `height >> base`.
//!
//! Our table slot is no T#: `descriptor::record` writes `[VIEW_TAG, i, generation]`, the
//! stamp the byte size at `+12`, the device address at `+16`, the Set 1 slot with the
//! dimension tag at `+24` and the seal at `+28`; all eight words are taken, and the image
//! instructions read words 0 (tag) and 6 (slot) from the SGPRs at run time. So the shape
//! cannot live in the slot. It lives in the image: where `tsharp_reads` finds a program
//! reading words 1..=5 of an 8-dword load as numbers, the load is followed by an image
//! query (`OpImageQuerySizeLod` at 0 + `OpImageQueryLevels`, `query_shape`, as
//! `image_get_resinfo` does) of the Set 1 image the slot names, aliased by the dimension of
//! the instruction that takes the descriptor, and words 1..=5 are rewritten in the GFX10
//! layout (`tsharp_reads::TSHARP_FIELDS`):
//!
//! * w1: `WIDTH[1:0]` at 30 (base address high, min LOD, format: 0);
//! * w2: `WIDTH[15:2]` at 0, `HEIGHT` at 14, `RESOURCE_LEVEL` (bit 31) = 1;
//! * w3: `DST_SEL` = xyzw, `BASE_LEVEL` = 0, `LAST_LEVEL` = levels - 1, `TYPE` = `8 + dim`;
//! * w4: `DEPTH` = depth - 1 (3D), layers - 1 (arrays), cubes - 1 (cube);
//! * w5: `MAX_MIP` = levels - 1.
//!
//! Sizes are of the *view*: a view the host made from mip `first` of a streamed texture
//! answers that mip's size with base level 0, where the console says the resource's size
//! with base level `first`; `size >> base` is the same except that the console's can reach 0
//! where ours stops at 1. Format, swizzle, tiling and the address are not known to a shader
//! and read 0 / identity. An untagged slot keeps what memory holds; a stand-in (slot 0) or a
//! tag of another dimension answers the stand-in's size (2D) or zeros, as `image_get_resinfo`
//! does. Words 0, 6 and 7 are never touched.

use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::memory_guard::VIEW_TAG;
use super::trans::Glsl;
use super::tsharp_reads::analyse;
use super::{Emitter, IMAGE_DIM_MASK, ImageDim, ImageOp, SAMPLED_COUNT};
use crate::Error;

/// `VICTORY_TSHARP_FIELDS` (on unless `0`).
pub(crate) fn tsharp_fields() -> bool {
    std::env::var_os("VICTORY_TSHARP_FIELDS").is_none_or(|v| v != "0")
}

/// `VICTORY_SAT_FORMS=1` (off, keyed): two saturating shapes NVIDIA's compiler recognises and widens to 64 bits, seven
/// instructions each in the w2xx machine code, written so that nothing saturates:
///
/// - a T#'s "size minus one, 0 for 0" (here, up to four an image): `max(size, 1) - 1`, signed. The same number for every
///   size below 2^31, which an image query's is;
/// - a typed view's length plus its base's low two bits (`typed_format.rs`): a plain sum, as the flat guard's reach is at most
///   `i32::MAX`.
pub(crate) fn sat_forms() -> bool {
    std::env::var_os("VICTORY_SAT_FORMS").is_some_and(|v| v == "1")
}

/// Words 1..=5: the ones rewritten.
const SYNTH_WORDS: u8 = 0b0011_1110;
/// `DST_SEL_X..W` = x, y, z, w (4, 5, 6, 7).
const DST_SEL_XYZW: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;

/// Loads whose T# fields a program reads: `(byte offset, MIMG dim of the taker)`.
pub(crate) type Plan = Vec<(usize, u8)>;

impl Emitter<'_> {
    /// The MIMG `dim` to synthesise the T# of the scalar load `inst` for, when the program
    /// reads its words 1..=5 as numbers (2D when no image takes it here).
    pub(super) fn tsharp_site(&self, inst: &Inst, n: u8) -> Option<u8> {
        if n != 8 || !tsharp_fields() {
            return None;
        }
        self.tsharp_plan().iter().find(|(at, _)| *at == inst.machine.offset).map(|(_, dim)| *dim)
    }

    /// Every site `synthesize_tsharp` will query (empty when the switch is off). `declare`
    /// reads it too: the query goes through the *sampled* alias of the taker's dimension, which
    /// a program that only stores to such images would not otherwise declare (an
    /// `OpAccessChain` on id 0, "Id is 0", and the program fell back to the state machine).
    pub(super) fn tsharp_plan(&self) -> &Plan {
        self.tsharp.get_or_init(|| {
            if !tsharp_fields() {
                return Vec::new();
            }
            analyse(self.ir)
                .into_iter()
                .filter(|l| l.dwords == 8 && l.is_tsharp() && l.numeric_words() & SYNTH_WORDS != 0)
                .map(|l| (l.offset, l.image_dim.unwrap_or(1)))
                .collect()
        })
    }

    /// Rewrites `s[code + 1..=code + 5]`, just loaded, as the T# fields of the image the slot
    /// names (module docs), when `s[code]` carries the stamp's tag.
    pub(super) fn synthesize_tsharp(&mut self, b: &mut Builder, code: u8, dim: u8) -> Result<(), Error> {
        let (i32_, u32_, bool_) = (self.types.i32_, self.types.u32_, self.types.bool_);
        let word = |s: &mut Self, b: &mut Builder, k: u8| s.load_reg_i32(b, Reg::S(code.wrapping_add(k)));
        let tag = word(self, b, 0);
        let slot_word = word(self, b, 6);
        let old: Vec<Id> = (1..=5).map(|k| word(self, b, k)).collect();
        let magic = b.constant_i32(VIEW_TAG as i32);
        let tagged = b.iequal(bool_, tag, magic);
        let zero_i = b.constant_i32(0);
        let slot_word = b.select(i32_, tagged, slot_word, zero_i);
        let mask = b.constant_i32(SAMPLED_COUNT as i32 - 1);
        let index = b.bitwise_and(i32_, slot_word, mask);
        let img_dim = ImageDim::for_op(dim, ImageOp::Query);
        let dim_mask = b.constant_i32(IMAGE_DIM_MASK as i32);
        let slot_dim = b.bitwise_and(i32_, slot_word, dim_mask);
        let want = b.constant_i32(img_dim.encoded_bits() as i32);
        let dim_ok = b.iequal(bool_, slot_dim, want);
        // The non-2D query branches: registers go to their variables first.
        self.flush_and_clear_ssa(b);
        let [w, h, d, levels] = self.query_shape(b, index, dim_ok, img_dim, zero_i, true);
        let one = b.constant_u32(1);
        let zero_u = b.constant_u32(0);
        let (glsl_set, signed) = (self.glsl_set, sat_forms());
        let minus_one = |b: &mut Builder, x: Id| {
            if signed {
                let some = b.ext_inst(u32_, glsl_set, Glsl::SMax as u32, &[x, one]);
                return b.isub(u32_, some, one);
            }
            let none = b.iequal(bool_, x, zero_u);
            let less = b.isub(u32_, x, one);
            b.select(u32_, none, zero_u, less)
        };
        let (w1, h1, l1) = (minus_one(b, w), minus_one(b, h), minus_one(b, levels));
        // Depth field: depth - 1 for 3D, layers - 1 for arrays, cubes - 1 for a cube (6 faces).
        let d = if dim & 7 == 3 {
            let six = b.constant_u32(6);
            b.udiv(u32_, d, six)
        } else {
            d
        };
        let d1 = minus_one(b, d);
        let c = |b: &mut Builder, v: u32| b.constant_u32(v);
        let field = |b: &mut Builder, v: Id, m: u32, at: u32| {
            let mk = c(b, m);
            let masked = b.bitwise_and(u32_, v, mk);
            let sh = c(b, at);
            b.shift_left(u32_, masked, sh)
        };
        let n1 = field(b, w1, 3, 30);
        let two = c(b, 2);
        let w_hi = b.shift_right_logical(u32_, w1, two);
        let w_hi = field(b, w_hi, 0x3fff, 0);
        let h_f = field(b, h1, 0xffff, 14);
        let level_bit = c(b, 1 << 31);
        let n2 = b.bitwise_or(u32_, w_hi, h_f);
        let n2 = b.bitwise_or(u32_, n2, level_bit);
        let last = field(b, l1, 0xf, 16);
        let fixed = c(b, DST_SEL_XYZW | (8 + u32::from(dim & 7)) << 28);
        let n3 = b.bitwise_or(u32_, fixed, last);
        let n4 = field(b, d1, 0x1fff, 0);
        let n5 = field(b, l1, 0xf, 8);
        for (k, (new, old)) in [n1, n2, n3, n4, n5].into_iter().zip(old).enumerate() {
            let new = b.bitcast(i32_, new);
            let v = b.select(i32_, tagged, new, old);
            self.store_i32(b, Reg::S(code.wrapping_add(k as u8 + 1)), v);
        }
        Ok(())
    }
}
