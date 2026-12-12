//! `s_bcnt1_i32_b64` of a lane mask counted where it stands, at a uniform point of the exact
//! plan (`lane_exact.rs`).
//!
//! A count of a mask the program built from compares and EXEC (`WaveActiveCountBits`) is
//! normally made at every *write* of the mask pair ([`super::masks::WaveMaskBcnt`]): the
//! count itself often runs inside a branch narrowed to one lane, where a ballot sees one lane.
//! On a 32-lane host a wave64's count is two subgroups' ballots added through a cross-half
//! exchange (`wave_count_total`), so each write cost an exchange and a workgroup barrier
//! (`shadowmask:CS_TraceShadowRays_ScreenSpaceOnlyFullRes`: 258 barriers for 11 counts).
//!
//! Where the count is at a point every invocation of the workgroup reaches (a uniform block of
//! the exact plan, outside the state machine) and structurisation knows the mask's lane bit
//! (a derived mask whose diagram is over compare/carry results, uniform values and mask
//! joins only, no opaque or constant mask), every lane can give its own bit there: one ballot
//! per subgroup and one exchange at the count, nothing at the writes. A pair still counted
//! anywhere else keeps the write-time counts.
//!
//! `VICTORY_BCNT_SITE=0` turns it off (keyed).

use victory_spirv::builder::Builder;
use victory_spirv::det::HashSet;
use victory_spirv::module::Id;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Reg};
use victory_shader::structure::{Atom, Bool};

use super::Emitter;

/// `VICTORY_BCNT_SITE` (default on; `0` is off).
pub fn enabled() -> bool {
    !std::env::var_os("VICTORY_BCNT_SITE").is_some_and(|v| v == "0")
}

impl Emitter<'_> {
    /// The lane bit of the mask an `s_bcnt1_i32_b64` at `(block, at)` counts, when it can be
    /// counted there (see the module comment).
    fn bcnt_site_mask(&self, block: usize, at: usize) -> Option<Bool> {
        if !self.lane_xchg.exact || self.use_machine || !self.lane_xchg.uniform.get(block).copied().unwrap_or(false) {
            return None;
        }
        let inst = self.ir.blocks.get(block)?.insts.get(at)?;
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        let Some(&Operand::Scalar { code, .. }) = src.first() else { return None };
        if inst.name() != "s_bcnt1_i32_b64" || code == EXEC {
            return None;
        }
        let lo = inst.read(Reg::S(code))?;
        if self.ir.wave64 && self.st.highs.get(&inst.read(Reg::S(code + 1))?) != Some(&lo) {
            return None;
        }
        let mask = *self.st.masks.get(&lo)?;
        let plain = self.st.bools.support(mask).iter().all(|a| matches!(a, Atom::Lane(_) | Atom::Uniform(_) | Atom::Phi(_)));
        plain.then_some(mask)
    }

    /// Every count of the program that is counted where it stands.
    pub(crate) fn plan_bcnt_sites(&mut self) {
        if !enabled() || !self.lane_xchg.exact || self.use_machine {
            return;
        }
        let mut sites = HashSet::default();
        for (bi, block) in self.ir.blocks.iter().enumerate() {
            for at in 0..block.insts.len() {
                if self.bcnt_site_mask(bi, at).is_some() {
                    sites.insert((bi, at));
                }
            }
        }
        if sites.is_empty() {
            return;
        }
        // A pair some other count still tracks pays its write-time counts anyway: its counts
        // here read those rather than add an exchange of their own.
        // (Leaving a count out may track another pair through the mask operations: to a fixpoint.)
        let code = |&(bi, at): &(usize, usize)| match &self.ir.blocks[bi].insts[at].fields {
            Fields::Sop { src, .. } => match src.first() {
                Some(&Operand::Scalar { code, .. }) => code,
                _ => EXEC,
            },
            _ => EXEC,
        };
        loop {
            let tracking = super::masks::WaveMaskBcnt::from_program_except(self.ir, &sites);
            let before = sites.len();
            sites.retain(|s| !tracking.tracks(code(s)));
            if sites.len() == before {
                self.wave_mask_bcnt = tracking;
                break;
            }
        }
        if !sites.is_empty() {
            self.bcnt_sites = sites;
        }
    }

    /// The count of the instruction being emitted, made here: this lane's bit balloted over
    /// its subgroup, the two halves added (`wave_count_total`). `None` for a count that is not
    /// one of [`Self::plan_bcnt_sites`]'s, or with no exchange at this point.
    pub(crate) fn bcnt_at_site(&mut self, b: &mut Builder) -> Option<Id> {
        let (block, at) = self.site;
        if !self.bcnt_sites.contains(&(block, at)) || !self.can_exchange() {
            return None;
        }
        let mask = self.bcnt_site_mask(block, at)?;
        let bit = self.lane_bit(b, mask)?;
        let u32_ = self.types.u32_;
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(u32_, 4);
        let ballot = b.group_ballot(uvec4, group, bit);
        // GroupOperation::Reduce = 0.
        let count = b.group_ballot_bit_count(u32_, group, 0, ballot);
        let count = self.wave_count_total(b, count);
        Some(b.bitcast(self.types.i32_, count))
    }
}
