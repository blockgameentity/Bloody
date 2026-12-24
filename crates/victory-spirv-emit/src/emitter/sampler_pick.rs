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
use victory_shader::sampler_state::{BUCKET_BITS, COMPARE_FUNC, COMPARE_HALF, HashOps, KEEP, hash_with};
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;

/// Whether the translation picks samplers from S# (default on; `0`/`off`/`false`
/// disables; the cache keys carry the variable: `shader_cache::KEYED`, `fast_cache`,
/// `emitter` key).
pub(crate) fn sampler_state_on() -> bool {
    super::switch::default_on("VICTORY_SAMPLER_STATE")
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

/// `VICTORY_SHARP_ALU=0`: a literal S# word made by `s_brev_b32` / `s_bfm_b32` is not seen
/// (old); the sample then hashes it at run time, finds no sampler and takes the stand-in.
/// Translation-keyed.
fn sharp_alu_on() -> bool {
    std::env::var("VICTORY_SHARP_ALU").map_or(true, |v| v.trim() != "0")
}

/// The values the program gives SGPRs with `s_mov_b32` / `s_movk_i32` of a
/// constant, or computes from constants (`s_brev_b32`, `s_bfm_b32`: how the compiler writes a
/// point filter's `0x14000000`): where a literal S# is found.
pub(crate) fn literal_values(blocks: &[victory_shader::ir::Block]) -> HashMap<Value, u32> {
    let mut map = HashMap::new();
    for inst in blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            continue;
        };
        let constant = |o: Option<&Operand>| match o {
            Some(Operand::Literal(v)) => Some(*v),
            Some(Operand::Const(c)) => Some(super::operands::const_value(*c) as u32),
            _ => None,
        };
        let word = match (inst.name(), imm) {
            ("s_mov_b32", _) => constant(src.first()),
            ("s_movk_i32", Some(k)) => Some(i32::from(*k as i16) as u32),
            ("s_brev_b32", _) if sharp_alu_on() => constant(src.first()).map(u32::reverse_bits),
            ("s_bfm_b32", _) if sharp_alu_on() => constant(src.first())
                .zip(constant(src.get(1)))
                .map(|(size, offset)| ((1u32 << (size & 31)) - 1) << (offset & 31)),
            _ => None,
        };
        let Some(word) = word else {
            continue;
        };
        if let Some((_, v)) = inst.writes.first() {
            map.insert(*v, word);
        }
    }
    map
}

/// The most literal S#s a chosen sampler is matched against.
const MAX_CHOICES: usize = 8;

/// Whether `v` is a literal ([`literal_values`]) or a phi whose arguments all
/// are (through phis; `seen` breaks loops): the distinct literals into `out`.
fn literal_choices(
    blocks: &[victory_shader::ir::Block],
    map: &HashMap<Value, u32>,
    v: Value,
    seen: &mut Vec<Value>,
    out: &mut Vec<u32>,
) -> bool {
    if let Some(&w) = map.get(&v) {
        if !out.contains(&w) {
            out.push(w);
        }
        return out.len() <= MAX_CHOICES;
    }
    if seen.contains(&v) {
        return true;
    }
    seen.push(v);
    let Some(phi) = blocks.iter().flat_map(|b| &b.phis).find(|p| p.value == v) else {
        return false;
    };
    phi.args.iter().all(|&a| literal_choices(blocks, map, a, seen, out))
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
            return Some(self.literal_index(b, w, compare));
        }
        let fallback = self.runtime_hash(b, inst, code, compare);
        let Some(choices) = self.chosen_sharps(inst, code) else {
            return Some(fallback);
        };
        // An S# the control flow chose among literals (vodka's CHOSEN_SAMPLERS:
        // `s_mov_b32 s0, 0x92` in one arm, `s_mov_b32 s0, 0` in the other, the
        // sample after the join): each literal is handed to the host, and the
        // index is the one whose words the SGPRs hold (a scalar branch: uniform).
        let ty = self.types.i32_;
        let mut words = [Id(0); 4];
        for (k, word) in words.iter_mut().enumerate() {
            *word = self.bits_of(b, inst, Operand::Scalar { code: code.wrapping_add(k as u8), dwords: 1 });
        }
        let mut index = fallback;
        for w in choices {
            let at = self.literal_index(b, w, compare);
            let mut all = None;
            for k in 0..4 {
                let lit = b.constant_i32(w[k] as i32);
                let eq = b.iequal(self.types.bool_, words[k], lit);
                all = Some(match all {
                    None => eq,
                    Some(a) => b.logical_and(self.types.bool_, a, eq),
                });
            }
            index = b.select(ty, all.expect("four words"), at, index);
        }
        Some(index)
    }

    /// The dense index (`i32`) of the literal S# `w`, handed to the host.
    fn literal_index(&mut self, b: &mut Builder, w: [u32; 4], compare: bool) -> Id {
        // Both variants are made by the host from the words.
        if !self.samplers.contains(&w) {
            self.samplers.push(w);
        }
        // A literal names its sampler by a specialization constant the host
        // sets to the S#'s dense index at pipeline creation: no hash, no
        // collision, nothing persisted (`victory_shader::sampler_spec`).
        let key = (victory_shader::sampler_state::canonical(w, compare), compare);
        let spec = match self.sampler_specs.get(&key) {
            Some(id) => *id,
            None => {
                let n = self.sampler_specs.len() as u32;
                let id = b.spec_constant_u32(0, n);
                b.name(id, &victory_shader::sampler_spec::name(n, compare, key.0));
                self.sampler_specs.insert(key, id);
                id
            }
        };
        b.bitcast(self.types.i32_, spec)
    }

    /// The literal S#s the four SGPRs from `code` may hold when each word is a
    /// literal or a join (phi, through phis) of literals and at least one is a
    /// join: every combination, at most [`MAX_CHOICES`].
    fn chosen_sharps(&mut self, inst: &Inst, code: u8) -> Option<Vec<[u32; 4]>> {
        self.literals.get_or_init(|| literal_values(&self.ir.blocks));
        let map = self.literals.get().expect("made above");
        let mut sets: Vec<Vec<u32>> = Vec::with_capacity(4);
        for k in 0..4u8 {
            let v = inst.read(victory_shader::ir::Reg::S(code.wrapping_add(k)))?;
            let mut out = Vec::new();
            if !literal_choices(&self.ir.blocks, map, v, &mut Vec::new(), &mut out) {
                return None;
            }
            sets.push(out);
        }
        if sets.iter().all(|s| s.len() == 1) {
            return None;
        }
        let mut all: Vec<[u32; 4]> = vec![[0; 4]];
        for (k, set) in sets.iter().enumerate() {
            all = all.iter().flat_map(|w| set.iter().map(move |&x| { let mut w = *w; w[k] = x; w })).collect();
            if all.len() > MAX_CHOICES {
                return None;
            }
        }
        Some(all)
    }

    /// [`Self::literal_sharp`] for the heap form.
    pub(super) fn literal_sharp_words(&mut self, inst: &Inst, code: u8) -> Option<[u32; 4]> {
        self.literal_sharp(inst, code)
    }

    /// The 14-bit hash bucket (`i32`) of the S# in the SGPRs from `code`, plain variant.
    pub(super) fn runtime_bucket(&mut self, b: &mut Builder, inst: &Inst, code: u8) -> Id {
        self.runtime_hash(b, inst, code, false)
    }

    /// The S# words in the SGPRs from `code`, hashed at run time to its bucket
    /// (`| COMPARE_HALF` for a comparison sample).
    fn runtime_hash(&mut self, b: &mut Builder, inst: &Inst, code: u8, compare: bool) -> Id {
        let ty = self.types.i32_;
        let keep = [KEEP[0] | if compare { COMPARE_FUNC } else { 0 }, KEEP[1], KEEP[2], KEEP[3]];
        let mut words = [Id(0); 4];
        for (k, word) in words.iter_mut().enumerate() {
            let raw = self.bits_of(b, inst, Operand::Scalar { code: code.wrapping_add(k as u8), dwords: 1 });
            let mask = b.constant_i32(keep[k] as i32);
            *word = b.bitwise_and(ty, raw, mask);
        }
        let h = hash_with(&mut Ids { b, ty }, words);
        let mask = b.constant_i32(((1u32 << BUCKET_BITS) - 1) as i32);
        let bucket = b.bitwise_and(ty, h, mask);
        if compare {
            let half = b.constant_i32(COMPARE_HALF as i32);
            b.bitwise_or(ty, bucket, half)
        } else {
            bucket
        }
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

/// What a comparison sample needs to be safe on any image: whether the view is
/// a depth one (`DEPTH_IMAGE_BIT` of the T#'s stamped word), the plain
/// sampler's index and the S#'s compare function (word 0, bits 12-14).
#[derive(Clone, Copy)]
pub(crate) struct DrefGuard {
    pub(super) depth: Id,
    pub(super) plain: Id,
    pub(super) func: Id,
    /// The S#'s point flag when a non-depth image is to be compared per texel and filtered
    /// afterwards (`pcf`); `None` compares the one filtered texel (`_l`, gradients, offsets).
    pub(super) pcf: Option<Id>,
}

type SampleArgs = (Id, super::ImageDim, Id, super::image_sample::SampleLod);

impl Emitter<'_> {
    /// The guard of an `image_sample_c*` through `rsrc` and `sampler`.
    pub(super) fn dref_guard(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        rsrc: Operand,
        sampler: Option<Operand>,
    ) -> Option<DrefGuard> {
        let Some(Operand::Scalar { code, .. }) = sampler else {
            return None;
        };
        let plain = self.sampler_index(b, inst, sampler, false)?;
        let ty = self.types.i32_;
        let zero = b.constant_i32(0);
        let raw_tag = self.bits_of(b, inst, rsrc);
        let slot_word = match rsrc {
            Operand::Scalar { code, .. } if code < 100 => {
                let word = self.bits_of(b, inst, Operand::Scalar { code: code.wrapping_add(6), dwords: 1 });
                let magic = b.constant_i32(super::memory_guard::VIEW_TAG as i32);
                let is_table = b.iequal(self.types.bool_, raw_tag, magic);
                b.select(ty, is_table, word, zero)
            }
            _ => raw_tag,
        };
        let bit = b.constant_i32(super::DEPTH_IMAGE_BIT as i32);
        let flagged = b.bitwise_and(ty, slot_word, bit);
        let depth = b.inotequal(self.types.bool_, flagged, zero);
        let w0 = self.bits_of(b, inst, Operand::Scalar { code, dwords: 1 });
        let sh = b.constant_i32(12);
        let shifted = b.shift_right_logical(ty, w0, sh);
        let seven = b.constant_i32(7);
        let func = b.bitwise_and(ty, shifted, seven);
        Some(DrefGuard { depth, plain, func, pcf: None })
    }

    /// A comparison sample that reads a depth image through the comparison
    /// sampler, and any other image through the plain sampler with the S#'s
    /// function applied here to the first channel (`dref <func> texel`).
    pub(super) fn dref_guarded(
        &mut self,
        b: &mut Builder,
        args: SampleArgs,
        pick: Option<Id>,
        dref: Id,
        guard: DrefGuard,
    ) -> Id {
        let (index, img_dim, coordinate, lod) = args;
        let f4 = self.types.f32_4;
        let (depth_lbl, other_lbl, merge_lbl) =
            (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (depth_at, other_at, merge_at) = (b.at(depth_lbl), b.at(other_lbl), b.at(merge_lbl));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(guard.depth, depth_at, other_at);

        b.label(depth_lbl);
        self.block = depth_lbl;
        let r = self.emit_sample_call(b, index, img_dim, coordinate, lod, pick, Some(dref), None);
        let depth_end = b.at(b.current_label().expect("depth sample result"));
        b.branch(merge_at);

        b.label(other_lbl);
        self.block = other_lbl;
        // The console compares each texel and filters the results. A filtered texel compared
        // afterwards gives a hard, wrong edge, so the footprint is gathered where it can be.
        if let Some(point) = guard.pcf {
            let compare = Some((dref, guard.func));
            self.pending_gather =
                Some(super::gather::Gather { component: 0, offset: None, compare, level: None, pcf: Some(point) });
        }
        let texel =
            self.emit_sample_call(b, index, img_dim, coordinate, lod, Some(guard.plain), None, None);
        let splat = if guard.pcf.is_some() {
            texel
        } else {
            let x = b.composite_extract(self.types.f32_, texel, 0);
            let pass = self.compare_by_func(b, dref, x, guard.func);
            let one = b.constant_f32(1.0);
            let zero = b.constant_f32(0.0);
            let v = b.select(self.types.f32_, pass, one, zero);
            b.composite_construct(f4, &[v, v, v, v])
        };
        let other_end = b.at(b.current_label().expect("plain sample result"));
        b.branch(merge_at);

        b.label(merge_lbl);
        self.block = merge_lbl;
        b.phi(f4, &[(r, depth_end), (splat, other_end)])
    }

    /// `dref <func> texel` for the S# compare function `func` (0 never, 1 less,
    /// 2 equal, 3 less-equal, 4 greater, 5 not-equal, 6 greater-equal, 7 always).
    pub(super) fn compare_by_func(&mut self, b: &mut Builder, dref: Id, texel: Id, func: Id) -> Id {
        if super::compare_mask::on() {
            let flags = self.compare_flags(b, func);
            return self.compare_with(b, dref, texel, flags);
        }
        let bool_ = self.types.bool_;
        let tests = [
            b.constant_bool(false),
            b.ford_less_than(bool_, dref, texel),
            b.ford_equal(bool_, dref, texel),
            b.ford_less_than_equal(bool_, dref, texel),
            b.ford_greater_than(bool_, dref, texel),
            b.ford_not_equal(bool_, dref, texel),
            b.ford_greater_than_equal(bool_, dref, texel),
            b.constant_bool(true),
        ];
        let mut result = tests[7];
        for (k, t) in tests.iter().enumerate().take(7) {
            let kk = b.constant_i32(k as i32);
            let is = b.iequal(bool_, func, kk);
            result = b.select(bool_, is, *t, result);
        }
        result
    }
}
