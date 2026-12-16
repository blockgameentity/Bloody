//! Buffer accesses whose descriptor is chosen by control flow (or `s_cselect`) between table slots.
//!
//! `CS_PedStandardSkinning_7..12` load `s[8:11]` from table `+0x320` on one side of a branch and from
//! `+0x300` on the other, then store through `s[8:11]` after the join. A table access is emitted by slot
//! (the host stamps the buffer's device address into the slot; the V# words mean nothing to us), and a
//! merged one took the *first* source: every job that chose the other pool wrote over somebody else's
//! vertices and left its own output unwritten (the stretched peds, found 2026-12-16).
//!
//! The choice is in the registers, so the slot travels there: each `s_load` that feeds a merged
//! descriptor leaves the slot's 64-bit address in the descriptor's words 0 and 1 (the V#'s base address,
//! which no program reads as a number), every move, `s_cselect` and join carries it along, and the access
//! resolves the slot those words name. A merge with a descriptor the program builds itself (one program,
//! `CS_TraceShadowRays_ScreenSpaceOnlyCheckerboard`) still takes its first source.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program, Reg};
use victory_shader::resource::{Address, CODE, REGISTER, Register, Resources, Role, Site, Source};
use victory_spirv::builder::Builder;
use victory_spirv::det::HashMap;

use super::Emitter;
use crate::Error;

#[derive(Default)]
pub(crate) struct MergedSlots {
    /// The first dword of each merged descriptor a scalar load reads.
    loads: HashMap<Site, Vec<u8>>,
    /// The table slot of each merged access, by its own descriptor registers.
    accesses: HashMap<Site, Address>,
}

impl MergedSlots {
    pub(crate) fn collect(ir: &Program, res: &Resources) -> Self {
        let mut out = Self::default();
        for d in res.descriptors.iter().filter(|d| d.role == Role::Resource && !matches!(d.source, Source::Loaded { .. })) {
            let inst = &ir.blocks[d.site.0].insts[d.site.1];
            let (Fields::Buffer { rsrc: Operand::Scalar { code, .. }, .. } | Fields::Smem { base: Operand::Scalar { code, .. }, .. }) = inst.fields else {
                continue;
            };
            let slots: Option<Vec<(Site, u8, Address)>> = d
                .source
                .leaves()
                .into_iter()
                .map(|leaf| {
                    let Source::Loaded { load, first } = leaf else { return None };
                    let a = res.scalar.iter().find(|(at, _)| at == load)?.1;
                    (a.param != CODE && a.param != REGISTER).then_some((*load, *first, a))
                })
                .collect();
            let Some(slots) = slots else { continue };
            let at = |s: &(Site, u8, Address)| (s.2.param, s.2.dynamic, s.2.offset.wrapping_add(u32::from(s.1) * 4));
            if slots.iter().all(|s| at(s) == at(&slots[0])) {
                continue;
            }
            let (Some(lo), Some(hi)) = (inst.read(Reg::S(code)), inst.read(Reg::S(code + 1))) else { continue };
            for (load, first, _) in slots {
                let firsts = out.loads.entry(load).or_default();
                if !firsts.contains(&first) {
                    firsts.push(first);
                }
            }
            let register = Some(Register { lo, hi: Some(hi), high: 0 });
            out.accesses.insert(d.site, Address { param: REGISTER, offset: 0, dynamic: None, register });
        }
        out
    }

    pub(crate) fn access(&self, site: Site) -> Option<Address> {
        self.accesses.get(&site).copied()
    }
}

impl Emitter<'_> {
    /// After the `s_load` at the current site: the slot addresses its merged descriptors are named by.
    pub(super) fn leave_merged_slots(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Some(firsts) = self.merged_slots.loads.get(&self.site).cloned() else { return Ok(()) };
        let (Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. }, Some((_, address))) =
            (&inst.fields, self.res.scalar.iter().find(|(at, _)| *at == self.site))
        else {
            return Ok(());
        };
        let (code, address) = (*code, *address);
        let table = self.base_address(b, inst, address)?;
        let offset = self.byte_offset(b, address)?;
        let (u64_, u32_) = (b.int(64, false), self.types.u32_);
        let offset = b.uconvert(u64_, offset);
        let table = b.iadd(u64_, table, offset);
        for first in firsts {
            let step = b.constant_u64(u64::from(first) * 4);
            let slot = b.iadd(u64_, table, step);
            let shift = b.constant_u64(32);
            let high = b.shift_right_logical(u64_, slot, shift);
            for (k, half) in [(0, slot), (1, high)] {
                let word = b.uconvert(u32_, half);
                self.store_i32(b, Reg::S(code.wrapping_add(first + k)), word);
            }
        }
        Ok(())
    }
}
