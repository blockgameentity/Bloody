//! The carriers of a cut walk (`victory_shader::rt_sites::cut`): each is one
//! instruction of the program, so the lane guard around it is the usual one.

use victory_shader::ir::{Inst, Reg};
use victory_shader::rt_sites::cut::input::{Bound, Commit};
use victory_shader::rt_sites::cut::{Flags, Op as Cut, Ray, SLOT_SIZE_WORD, STRUCTURE_MARK};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;
use victory_spirv::ops::{Capability, Op};
use victory_spirv::Decoration;

use super::Emitter;
use crate::rt_steps::{self, State};
use crate::rt_walk::{self, Walk};

impl Emitter<'_> {
    /// Lowers `inst` if it is an operation of the cut.
    pub(super) fn ray_query_instruction(&mut self, b: &mut Builder, inst: &Inst) -> bool {
        let Some(op) = self.cut.as_ref().and_then(|c| c.ops.get(&inst.machine.offset)).cloned() else {
            return false;
        };
        let state = self.ray_query_state(b);
        let int = self.types.i32_;
        let dst = inst.writes.first().map(|w| w.0);
        let value = match op {
            Cut::Begin(ray) => {
                let walk = self.ray_query_walk(b, &ray);
                rt_steps::begin(b, &state, &walk);
                Some(b.constant_i32(0))
            }
            Cut::Proceed { capped } => Some(rt_steps::proceed(b, &state, if capped { 0xffff } else { u32::MAX })),
            Cut::CandidateHitKind => Some(rt_steps::candidate_kind(b, &state)),
            Cut::CandidateBary(n) => Some(rt_steps::candidate_bary(b, &state, n)),
            Cut::CandidateT => Some(rt_steps::candidate_t(b, &state)),
            Cut::Confirm { decision, commit, terminate } => {
                let v = self.load_reg_i32(b, Reg::V(decision));
                let decided = match commit {
                    Commit::Eq(k) => {
                        let k = b.constant_i32(k as i32);
                        b.iequal(self.types.bool_, v, k)
                    }
                    Commit::Ne(k) => {
                        let k = b.constant_i32(k as i32);
                        b.inotequal(self.types.bool_, v, k)
                    }
                };
                rt_steps::confirm(b, &state, decided, terminate);
                Some(b.constant_i32(0))
            }
            Cut::Candidate(word) => Some(rt_steps::candidate(b, &state, word)),
            Cut::OwnLane { source } => Some(self.load_reg_i32(b, Reg::V(source))),
            Cut::Output(meaning) => dst.map(|reg| {
                let entry = self.load_reg_i32(b, reg);
                let tmax = self.cut_tmax;
                rt_steps::output(b, &state, int, meaning, entry, tmax)
            }),
            Cut::Commit => {
                rt_steps::commit(b, &state);
                Some(b.constant_i32(0))
            }
            Cut::Committed(word @ (victory_shader::rt_sites::cut::Word::VertexPos(_) | victory_shader::rt_sites::cut::Word::WorldToObjectCol(_))) => {
                if let Some(words) = rt_steps::committed_vec(b, &state, word) {
                    for (k, val) in words.into_iter().enumerate() {
                        if let Some(&(reg, _)) = inst.writes.get(k) {
                            self.store_i32(b, reg, val);
                        }
                    }
                    return true;
                }
                self.gap = self.gap.take().or_else(|| Some(super::body::unsupported(inst)));
                return true;
            }
            Cut::Committed(word) => Some(rt_steps::committed(b, &state, word)),
        };
        match (dst, value) {
            (Some(reg), Some(value)) => self.store_i32(b, reg, value),
            _ => self.gap = self.gap.take().or_else(|| Some(super::body::unsupported(inst))),
        }
        true
    }

    fn ray_query_walk(&mut self, b: &mut Builder, ray: &Ray) -> Walk {
        let (u32_ty, f32_ty) = (self.types.u32_, self.types.f32_);
        let (marked, cell) = match ray.table {
            Some((param, offset)) => self.ray_query_table_slot(b, usize::from(param), offset),
            None => {
                let word = |this: &mut Self, b: &mut Builder, at: u8| {
                    let v = this.load_reg_i32(b, Reg::S(ray.slot + at));
                    b.bitcast(u32_ty, v)
                };
                let (mark, lo, hi) = (word(self, b, 0), word(self, b, 1), word(self, b, 2));
                self.ray_query_cell(b, mark, lo, hi)
            }
        };
        let structure = self.ray_query_structure(b, marked, cell);
        let float = |this: &mut Self, b: &mut Builder, v: u8| {
            let bits = this.load_reg_i32(b, Reg::V(v));
            b.bitcast(f32_ty, bits)
        };
        let origin = ray.origin.map(|v| float(self, b, v));
        let direction = ray.direction.map(|v| float(self, b, v));
        let tmin = match ray.tmin {
            Bound::Reg(r) => float(self, b, r),
            Bound::Const(bits) => b.constant_f32(f32::from_bits(bits)),
        };
        let tmin = self.below(b, tmin);
        let flags = match ray.flags {
            Flags::Fixed(flags) => b.constant_u32(flags),
            Flags::Reg(r) => {
                let bits = self.load_reg_i32(b, Reg::V(r));
                crate::rt_site::register_flags(b, bits)
            }
        };
        let (tmax, constant) = match ray.tmax {
            Bound::Reg(r) => (float(self, b, r), None),
            Bound::Const(bits) => (b.constant_f32(f32::from_bits(bits)), Some(f32::from_bits(bits))),
        };
        self.cut_tmax = constant;
        let mask = match ray.mask_reg {
            Some(s) => {
                let bits = self.load_reg_i32(b, Reg::S(s));
                b.bitcast(u32_ty, bits)
            }
            None => b.constant_u32(ray.mask),
        };
        Walk {
            query: self.cut_state.expect("declared").query,
            structure,
            flags,
            mask,
            origin,
            direction,
            tmin,
            tmax,
            cap: None,
            accept_first: true,
        }
    }

    /// Whether the slot words are a structure view's, and its cell's address.
    fn ray_query_cell(&mut self, b: &mut Builder, mark: Id, lo: Id, hi: Id) -> (Id, Id) {
        let u64_ty = b.int(64, false);
        let expected = b.constant_u32(STRUCTURE_MARK);
        let marked = b.iequal(self.types.bool_, mark, expected);
        let lo = b.uconvert(u64_ty, lo);
        let hi = b.uconvert(u64_ty, hi);
        let shift = b.constant_u64(32);
        let hi = b.shift_left(u64_ty, hi, shift);
        (marked, b.bitwise_or(u64_ty, lo, hi))
    }

    /// [`Self::ray_query_cell`] of the view at `offset` of root table `param`,
    /// read where the walk's own SGPRs no longer hold the table. A table the
    /// block does not give is no structure.
    fn ray_query_table_slot(&mut self, b: &mut Builder, param: usize, offset: u32) -> (Id, Id) {
        let (u32_ty, u64_ty) = (self.types.u32_, b.int(64, false));
        let base = match self.parameter_value(b, param) {
            Ok(base) => base,
            Err(why) => {
                self.gap = self.gap.take().or(Some(why));
                b.constant_u64(0)
            }
        };
        let zero = b.constant_u32(0);
        let words: [Id; 3] = std::array::from_fn(|_| {
            let found = self.new_variable(b, u32_ty);
            b.store(found, zero);
            found
        });
        let null = b.constant_u64(0);
        let some = b.inotequal(self.types.bool_, base, null);
        let at = b.constant_u64(u64::from(offset + SLOT_SIZE_WORD));
        let at = b.iadd(u64_ty, base, at);
        self.title_step(b, some, |this, b| {
            for (k, &found) in words.iter().enumerate() {
                let step = b.constant_u64(4 * k as u64);
                let at = b.iadd(u64_ty, at, step);
                let word = this.load_word(b, u32_ty, at, 4);
                b.store(found, word);
            }
        });
        let [mark, lo, hi] = words.map(|w| b.load(u32_ty, w));
        self.ray_query_cell(b, mark, lo, hi)
    }

    /// The console takes a hit at exactly t min and a ray query does not: the
    /// query starts one float lower where t min is above 0. At 0 (and below,
    /// which `rt_steps::begin` raises to 0) a hit at t = 0 stays a miss.
    fn below(&mut self, b: &mut Builder, tmin: Id) -> Id {
        let (u32_ty, f32_ty) = (self.types.u32_, self.types.f32_);
        let zero = b.constant_f32(0.0);
        let above = b.ford_greater_than(self.types.bool_, tmin, zero);
        let bits = b.bitcast(u32_ty, tmin);
        let one = b.constant_u32(1);
        let lower = b.isub(u32_ty, bits, one);
        let lower = b.bitcast(f32_ty, lower);
        b.select(f32_ty, above, lower, tmin)
    }

    /// The structure a marked slot's cell holds now (`victory_gpu::dxr_cells`: the
    /// queue writes it after each build, so no slot is ever stamped again), or 0:
    /// no mark, no cell, or nothing built. An unmarked slot's words are not read.
    fn ray_query_structure(&mut self, b: &mut Builder, marked: Id, cell: Id) -> Id {
        let u64_ty = b.int(64, false);
        let null = b.constant_u64(0);
        let found = self.new_variable(b, u64_ty);
        b.store(found, null);
        let some = b.inotequal(self.types.bool_, cell, null);
        let read = b.logical_and(self.types.bool_, marked, some);
        self.title_step(b, read, |this, b| {
            let held = this.load_word(b, u64_ty, cell, 8);
            b.store(found, held);
        });
        b.load(u64_ty, found)
    }

    fn ray_query_state(&mut self, b: &mut Builder) -> State {
        if let Some(state) = self.cut_state {
            return state;
        }
        use victory_shader::rt_sites::cut::Word;
        let uses_pos_fetch = self
            .cut
            .as_ref()
            .is_some_and(|c| c.ops.values().any(|o| matches!(o, Cut::Committed(Word::VertexPos(_)))));
        let uses_w2o = self
            .cut
            .as_ref()
            .is_some_and(|c| c.ops.values().any(|o| matches!(o, Cut::Committed(Word::WorldToObjectCol(_)))));
        rt_walk::declare(b, uses_pos_fetch);
        let (bool_ty, u32_ty, f32_ty) = (self.types.bool_, self.types.u32_, self.types.f32_);
        let query_ty = b.type_ray_query();
        let query = self.new_variable(b, query_ty);
        let no = b.constant_bool(false);
        let zero = b.constant_u32(0);
        let zero_f = b.constant_f32(0.0);
        let v3 = b.vector(f32_ty, 3);
        let zero_v3 = b.constant_composite(v3, &[zero_f, zero_f, zero_f]);
        let vertices = uses_pos_fetch.then(|| std::array::from_fn(|_| self.new_variable_init(b, v3, Some(zero_v3))));
        let w2o_cols = uses_w2o.then(|| std::array::from_fn(|_| self.new_variable_init(b, v3, Some(zero_v3))));
        let state = State {
            query,
            live: self.new_variable_init(b, bool_ty, Some(no)),
            done: self.new_variable_init(b, bool_ty, Some(no)),
            count: self.new_variable_init(b, u32_ty, Some(zero)),
            contribution: self.new_variable_init(b, u32_ty, Some(zero)),
            geometry: self.new_variable_init(b, u32_ty, Some(zero)),
            primitive: self.new_variable_init(b, u32_ty, Some(zero)),
            custom: self.new_variable_init(b, u32_ty, Some(zero)),
            instance: self.new_variable_init(b, u32_ty, Some(zero)),
            vertices,
            w2o_cols,
        };
        self.cut_state = Some(state);
        state
    }

    /// Whether `inst` samples inside a candidate body, where lanes hold
    /// different candidates and so different descriptor indices.
    pub(super) fn in_candidate_body(&self, inst: &Inst) -> bool {
        let at = inst.machine.offset;
        self.cut.as_ref().is_some_and(|c| c.bodies.iter().any(|&(from, to)| (from..to).contains(&at)))
    }

    /// Marks every image access chain, image and sampled image made since
    /// function word `from` as non-uniform.
    pub(super) fn decorate_non_uniform(&mut self, b: &mut Builder, from: usize) {
        let ids = non_uniform_results(&b.module.section(victory_spirv::module::Section::Function)[from..]);
        if ids.is_empty() {
            return;
        }
        if !self.non_uniform_declared {
            self.non_uniform_declared = true;
            b.extension("SPV_EXT_descriptor_indexing");
            b.capability(Capability::ShaderNonUniform);
            b.capability(Capability::SampledImageArrayNonUniformIndexing);
        }
        for id in ids {
            b.decorate(id, Decoration::NonUniform, &[]);
        }
    }
}

/// OpImageSampleImplicitLod up to OpImageRead: each takes the image third.
const IMAGE_OPS: std::ops::RangeInclusive<u32> = 87..=98;

/// The results in `words` that an image is used through: what each sample,
/// fetch or gather takes, and whatever in `words` it was made from.
fn non_uniform_results(words: &[u32]) -> Vec<Id> {
    let mut made = std::collections::BTreeMap::new();
    let mut wanted = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if len == 0 || at + len > words.len() {
            break;
        }
        let code = words[at] & 0xffff;
        let operands = &words[at + 1..at + len];
        let of = |op: Op| code == op as u32;
        if (of(Op::SampledImage) || of(Op::Load) || of(Op::AccessChain)) && operands.len() > 2 {
            made.insert(operands[1], operands[2..].to_vec());
        }
        if IMAGE_OPS.contains(&code) && operands.len() > 2 {
            wanted.push(operands[2]);
        }
        at += len;
    }
    let mut out = Vec::new();
    while let Some(id) = wanted.pop() {
        if let Some(from) = made.get(&id)
            && !out.contains(&Id(id))
        {
            out.push(Id(id));
            wanted.extend(from);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Id, non_uniform_results};

    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut out = vec![(operands.len() as u32 + 1) << 16 | op];
        out.extend_from_slice(operands);
        out
    }

    #[test]
    fn a_combined_sampled_image_is_marked_back_to_its_access_chain() {
        // chain 10 = base 5 [index 6]; load 11 of it; sample 12 of the load.
        let words = [inst(65, &[2, 10, 5, 6]), inst(61, &[3, 11, 10]), inst(87, &[4, 12, 11, 7])].concat();
        let mut got = non_uniform_results(&words);
        got.sort_by_key(|i| i.0);
        assert_eq!(got, [Id(10), Id(11)]);
        assert_eq!(non_uniform_results(&words[..words.len() - 5]), []);
    }
}
