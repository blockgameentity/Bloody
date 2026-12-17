//! Adjacent first-lane reads of one EXEC share an election and a barrier.
//! Each half publishes its ballot in slot 0 and the elected words in
//! slots 1..=4. Each invocation owns one slot, so there are no racing
//! stores. The two halves read the same winning set, even when every
//! active lane is in the upper half. Only the exact uniform plan uses this.

use super::Emitter;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::Reg;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

impl Emitter<'_> {
    /// Successive reads only write ordinary SGPRs and only read VGPRs.
    /// No intervening instruction can change a source or EXEC.
    fn adjacent_first_sources(&self) -> Vec<Reg> {
        let (block, start) = self.site;
        let Some(guards) = self.st.guards.get(block) else {
            return Vec::new();
        };
        let mut sources = Vec::new();
        for (n, inst) in self.ir.blocks[block]
            .insts
            .iter()
            .enumerate()
            .skip(start)
            .take(4)
        {
            let Fields::Valu(v) = &inst.fields else { break };
            if inst.name() != "v_readfirstlane_b32"
                || !matches!(v.dst, Some(Operand::Scalar { code: 0..=105, .. }))
                || v.dpp.is_some()
                || v.sdwa.is_some()
                || guards.get(n) != guards.get(start)
            {
                break;
            }
            let Operand::Vector { reg, .. } = v.src[0] else {
                break;
            };
            sources.push(Reg::V(reg));
        }
        sources
    }

    pub(super) fn exact_first_words(&mut self, b: &mut Builder, value: Id) -> Option<Id> {
        let (u, i, pred) = (self.types.u32_, self.types.i32_, self.types.bool_);
        let (index, base, _) = self.wave_slots(b)?;
        let sources = self.adjacent_first_sources();
        let zero = b.constant_u32(0);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let mut words = vec![value];
        for &reg in sources.iter().skip(1) {
            words.push(self.load_reg_i32(b, reg));
        }
        if words.len() == 1 && self.lane_xchg.active.is_none() {
            // At full EXEC the owner is lane zero of this console wave.
            let word = b.bitcast(u, value);
            let bank = self.publish_exact(b, word)?;
            let got = self.read_exact(b, bank, base);
            self.finish_exact(b);
            return Some(b.bitcast(i, got));
        }
        let mask = b.constant_u32(31);
        let lane = b.bitwise_and(u, index, mask);
        let (first, mut payload) = if let Some(active) = self.lane_xchg.active {
            let vec = b.vector(u, 4);
            let bits = b.group_ballot(vec, group, active);
            let bits = b.composite_extract(u, bits, 0);
            let any = b.inotequal(pred, bits, zero);
            let first = self.glsl(b, u, super::trans::Glsl::FindILsb, &[bits]);
            (b.select(u, any, first, zero), bits)
        } else {
            (zero, zero)
        };
        for (n, &word) in words.iter().enumerate() {
            let picked = b.group_shuffle(i, group, word, first);
            let picked = b.bitcast(u, picked);
            let slot = b.constant_u32(n as u32 + 1);
            let mine = b.iequal(pred, lane, slot);
            payload = b.select(u, mine, picked, payload);
        }
        let bank = self.publish_exact(b, payload)?;
        let winner = if self.lane_xchg.active.is_some() {
            let low = self.read_exact(b, bank, base);
            let lower = b.inotequal(pred, low, zero);
            let half = b.constant_u32(32);
            let upper = b.iadd(u, base, half);
            b.select(u, lower, base, upper)
        } else {
            base
        };
        self.lane_xchg.first_words.clear();
        for n in (0..words.len()).rev() {
            let slot = b.constant_u32(n as u32 + 1);
            let from = b.iadd(u, winner, slot);
            let got = self.read_exact(b, bank, from);
            let word = b.bitcast(i, got);
            self.lane_xchg
                .first_words
                .push(((self.site.0, self.site.1 + n), word));
        }
        self.finish_exact(b);
        self.lane_xchg.first_words.pop().map(|(_, word)| word)
    }
}
