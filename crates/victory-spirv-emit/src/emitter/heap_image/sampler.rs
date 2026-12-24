//! The sampler half of the heap form: which sampler heap slot an S# takes, and
//! a sample's image with that sampler in place of its own.

use victory_shader::gfx10::Operand;
use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::super::Emitter;

/// Sampler heap slots below this are literal S# (`desc_heap::sampler_slots`); from here
/// up a run-time hash of the S# words picks `FIRST_HASHED + bucket % HASHED`.
pub const FIRST_HASHED_SLOT: u32 = victory_shader::emit::SAMPLER_FIRST_HASHED;
/// Slots of the hashed range: `SAMPLER_USER_SLOTS - FIRST_HASHED_SLOT - 1` (4,080 - 257 + 1).
pub const HASHED_SLOTS: u32 = victory_shader::emit::SAMPLER_HASHED_SLOTS;

impl<'a> Emitter<'a> {
    /// Whether this module is heap form under `VICTORY_SAMPLER_STATE=1`: every sample
    /// takes its sampler from the sampler heap.
    pub(in crate::emitter) fn heap_sampler_state(&self) -> bool {
        !self.heap_plan.is_empty() && super::super::sampler_pick::sampler_state_on()
    }

    /// The sampler heap slot (`u32`) of the S# in `sampler`'s four SGPRs: a literal is
    /// a specialization constant (named like the legacy path's, the host sets the slot
    /// it wrote that S# at), anything else `FIRST_HASHED_SLOT + bucket % HASHED_SLOTS`
    /// of the same run-time hash the legacy array index uses (the host writes the
    /// sampler there when it learns the words).
    pub(in crate::emitter) fn heap_sampler_slot(
        &mut self,
        b: &mut Builder,
        inst: &victory_shader::ir::Inst,
        sampler: Option<Operand>,
    ) -> Option<Id> {
        let Some(Operand::Scalar { code, .. }) = sampler else {
            return None;
        };
        if code >= 100 {
            return None;
        }
        if let Some(w) = self.literal_sharp_words(inst, code) {
            let key = (victory_shader::sampler_state::canonical(w, false), false);
            let spec = match self.sampler_specs.get(&key) {
                Some(id) => *id,
                None => {
                    let n = self.sampler_specs.len() as u32;
                    let id = b.spec_constant_u32(n, 0);
                    b.name(id, &victory_shader::sampler_spec::name(n, false, key.0));
                    self.sampler_specs.insert(key, id);
                    id
                }
            };
            return Some(spec);
        }
        let bucket = self.runtime_bucket(b, inst, code);
        let u32_ = self.types.u32_;
        let bucket = b.bitcast(u32_, bucket);
        let n = b.constant_u32(HASHED_SLOTS);
        let m = b.umod(u32_, bucket, n);
        let base = b.constant_u32(FIRST_HASHED_SLOT);
        Some(b.iadd(u32_, base, m))
    }

    /// `sampled` (a combined image sampler of Set 1) with the heap sampler `slot` in
    /// place of its own.
    pub(in crate::emitter) fn heap_with_sampler(&mut self, b: &mut Builder, image: Id, sampled_ty: Id, sampled: Id, slot: Id) -> Id {
        let Some(h) = self.heap_img.as_ref() else {
            return sampled;
        };
        let (sheap, ptr, sarray, sty) = (h.sampler_heap, h.pointer, h.sampler_array, h.sampler_ty);
        let img = b.image_from_sampled(image, sampled);
        let at = b.untyped_access_chain(ptr, sarray, sheap, &[slot]);
        let sampler = b.load(sty, at);
        b.sampled_image(sampled_ty, img, sampler)
    }
}
