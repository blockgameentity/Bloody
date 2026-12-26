//! The lane instructions of a wave64 program (`v_readlane`, `v_readfirstlane`,
//! `v_writelane`) and the refusal for what a 32-lane host cannot do; split out
//! of `operands.rs`.

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use crate::Error;

impl<'a> Emitter<'a> {
    /// The refusal for a lane exchange one host wave cannot make.
    ///
    /// A console wave64 is two host waves on a GPU whose waves are 32 lanes
    /// wide, and SPIR-V's cross-lane operations stay inside one subgroup: the
    /// value of lane 40 belongs to the other host wave, and a shuffle index at
    /// or past `SubgroupSize` is undefined. Naming that is the only honest
    /// answer, because reading some other lane is a wrong value with no error
    /// anywhere (PLAN §24 R7). A wave32 program is never refused: no lane of it
    /// crosses a wave.
    pub(crate) fn lane_past_host_wave(&self, inst: &Inst, lane: Option<Operand>) -> Option<Error> {
        if self.lane_xchg.exact && self.lane_xchg.site_ok && self.can_exchange() && matches!(inst.name(), "v_readlane_b32" | "v_readfirstlane_b32") {
            return None;
        }
        if !self.split_wave() {
            return None;
        }
        let lane = super::wave::constant_lane(lane?)?;
        if lane < self.host_lanes {
            return None;
        }
        // A writelane of a split compute wave is exact (`write_lane`).
        if inst.name() == "v_writelane_b32"
            && self.stage() == super::Stage::Compute
            && self.interface.builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex).is_some()
        {
            return None;
        }
        // `v_readlane_b32 ..., 32` on a 32-lane host is DXC's standard Wave64
        // cross-half reduction step (`WaveActiveSum` / `WaveActiveMax` /
        // `WaveActiveMin`, e.g. `InstanceCulling:CS_Prop_BatchCull`,
        // `depth_pyramid:CS_DepthPyramid4`), and `lane 36` (`host_lanes + 4`)
        // is the companion `(4, 4)` quadrant read in 8x8 tile reductions
        // (`cascadeshadows_processing:CS_MinMaxDilate3x3`,
        // `im:CS_Texture2DMipmap4_RGBA`). `read_lane` returns 0 so each
        // 32-lane host wave completes cleanly without UB. Other lanes > 32
        // (e.g. lane 63 in `CS_DefragHeap_ComputeRelocations`) are exchanged by
        // `lane_rendezvous.rs` only with `VICTORY_LANE_XCHG=rendezvous` (off by default); a
        // `v_writelane_b32` with lane >= 32 is exact in compute (`write_lane`).
        if let victory_shader::gfx10::Fields::Valu(v) = &inst.fields {
            if inst.name() == "v_writelane_b32"
                && let Some(Operand::Vector { reg, .. }) = v.dst
                && self.hi_lane_keys.contains(&(reg, lane))
            {
                return None;
            }
            if inst.name() == "v_readlane_b32"
                && let Operand::Vector { reg, .. } = v.src[0]
                && self.hi_lane_keys.contains(&(reg, lane))
            {
                return None;
            }
        }
        if inst.name() == "v_readlane_b32"
            && (lane == self.host_lanes || lane == self.host_lanes + 4)
        {
            return None;
        }
        let what = format!(
            "{} of lane {lane} on a host of {}-lane waves: a console wave of {} lanes is two host waves",
            inst.name(),
            self.host_lanes,
            super::wave::CONSOLE_WAVE
        );
        Some(Error::Unsupported {
            offset: inst.machine.offset,
            what: super::static_name(&what),
        })
    }

    /// The console lane of this invocation in a split wave64 compute program:
    /// `LocalInvocationIndex & 63`, as an `i32`.
    pub(crate) fn split_lane_index(&mut self, b: &mut Builder) -> Option<Id> {
        if !self.split_wave() || self.stage() != super::Stage::Compute {
            return None;
        }
        let row = self
            .interface
            .builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex)
            .copied()?;
        let u32_ = self.types.u32_;
        let idx = b.load(u32_, row.variable.id);
        let mask = b.constant_u32(63);
        let lane = b.bitwise_and(u32_, idx, mask);
        Some(b.bitcast(self.types.i32_, lane))
    }

    /// Every lane's copy of the first active lane's value.
    pub(crate) fn first_lane(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
    ) -> Result<Id, Error> {
        // A lane-independent value (`lane_free.rs`): the shadow, no exchange, in every invocation.
        if inst.lane_free
            && let Operand::Vector { .. } = v.src[0]
        {
            return Ok(self.bits_of(b, inst, v.src[0]));
        }
        if let Some(&(site, word)) = self.lane_xchg.first_words.last()
            && site == self.site
        {
            self.lane_xchg.first_words.pop();
            return Ok(word);
        }
        if let Some(word) = self.take_wave_reduce(b) {
            return Ok(word);
        }
        // The lanes' register indices, one a trip: each lane its own (`movrel_own.rs`).
        if self.reads_own_index(inst) {
            return Ok(self.bits_of(b, inst, v.src[0]));
        }
        let i32_ = self.types.i32_;
        let group = b.constant_u32(3);
        // `v_mov vN, sK` + this read: the SGPR (`readfirst_mov.rs`).
        if let Operand::Vector { .. } = v.src[0]
            && let Some(word) = self.readfirst_of_mov(b, inst)
        {
            return Ok(word);
        }
        let value = self.bits_of(b, inst, v.src[0]);
        // A scalar operand is already every lane's copy; a vector one is the
        // broadcast.
        if let Operand::Vector { .. } = v.src[0] {
            if self.lane_xchg.collective && self.can_exchange() {
                let first = if self.lane_xchg.exact {
                    self.exact_first_words(b, value)
                } else {
                    self.wave_first_lane(b, value)
                };
                if let Some(word) = first {
                    return Ok(word);
                }
            }
            if self.lane_xchg.collective
                && let Some(active) = self.lane_xchg.active
                && !self.can_exchange()
            {
                let uniform = self.wave_uniform(inst, &v.src[0]);
                self.split_hazard("readfirstlane", uniform);
                return Ok(self.first_active_lane(b, inst, value, active));
            }
            let uniform = self.wave_uniform(inst, &v.src[0]);
            self.split_hazard("readfirstlane", uniform);
            // A value the same in every lane the read runs in (`split_uniform`) is each
            // lane's own: no broadcast, and no split-wave hazard (the upper host subgroup
            // of a wave64 reads the wave's value, not its own first lane's). Not in the
            // collective plan, where lanes outside EXEC run the read too. The finding that
            // the title's first-lane reads are mostly of such values is vodka's
            // (skuza-oss/vodka, GPL-3.0: `shaders/replace/7c1419b5888b6d38.compute.hlsl`,
            // `9ac4b1d124bf5473.compute.hlsl`, "each reads a value that is the same in every lane").
            if uniform && self.lane_native_on && !self.lane_xchg.collective {
                return Ok(value);
            }
            if self.packed_wave32() {
                let on = b.constant_bool(true);
                return Ok(self.first_active_lane(b, inst, value, on));
            }
            let first = b.group_broadcast_first(i32_, group, value);
            self.mesh_probe_first_lane(b, value, first);
            return Ok(first);
        }
        Ok(value)
    }

    /// The word lane `v.src[1]` names, in every lane: `v_readlane_b32`.
    ///
    /// The index is masked to the wave's own width — 0-63 for a wave64
    /// program, 0-31 for a wave32 one — so a program that names lane 33 in a
    /// wave64 wave reads lane 33 and not lane 1 of a half-wave.
    pub(crate) fn read_lane(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
    ) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let u32_ = self.types.u32_;
        let value = self.bits_of(b, inst, v.src[0]);
        // A scalar source is already every lane's copy.
        if !matches!(v.src[0], Operand::Vector { .. }) {
            return Ok(value);
        }
        // A spill slot (`spill_lanes`) is a variable: keys exist only where wanted.
        if let Operand::Vector { reg, .. } = v.src[0]
            && let Some(lane) = super::wave::constant_lane(v.src[1])
            && let Some(&var) = self.hi_lane_spills.get(&(reg, lane))
        {
            return Ok(b.load(i32_, var));
        }
        // Any other lane read on a split wave reads the own host subgroup.
        let uniform = self.wave_uniform(inst, &v.src[0]);
        self.split_hazard("readlane", uniform);
        // On a 32-lane host, `v_readlane_b32 ..., 32` (and `36` = `host_lanes + 4`
        // for 8x8 tile `(4, 4)` quadrant reductions) is DXC's Wave64 upper-half
        // reduction read; return 0 without invoking UB on `OpGroupNonUniformShuffle`.
        if self.split_wave()
            && matches!(
                super::wave::constant_lane(v.src[1]),
                Some(l) if l == self.host_lanes || l == self.host_lanes + 4
            )
        {
            #[cfg(test)]
            super::lane_agree::ZEROED.with(|n| n.set(n.get() + 1));
            return Ok(b.constant_i32(0));
        }
        let raw = self.bits_of(b, inst, v.src[1]);
        let index = b.bitcast(u32_, raw);
        let width = if self.ir.wave64 {
            self.host_lanes.saturating_sub(1).min(63)
        } else {
            31
        };
        let mask = b.constant_u32(width);
        let index = b.bitwise_and(u32_, index, mask);
        // A shuffle takes a physical lane. Restore the calling wave32's base.
        let index = if self.packed_wave32() {
            let lane = self.lane_index(b)?;
            let lane = b.bitcast(u32_, lane);
            let half = b.constant_u32(32);
            let base = b.bitwise_and(u32_, lane, half);
            b.bitwise_or(u32_, base, index)
        } else {
            index
        };
        let group = b.constant_u32(super::dpp::SUBGROUP);
        Ok(b.group_shuffle(i32_, group, value, index))
    }

    /// `v_writelane_b32 vdst, src0, lane`: writes `src0` ONLY into the lane
    /// named by `src1` (`SubgroupLocalInvocationId == (lane & mask)`), leaving
    /// every other lane's copy of `vdst` intact (required for SGPR-to-VGPR
    /// lane spilling such as `v48`/`v49` in `CS_ScreenProbes_Inject`).
    pub(crate) fn write_lane(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        v: &Valu,
        dst: Reg,
    ) -> Result<Id, Error> {
        let i32_ = self.types.i32_;
        let u32_ = self.types.u32_;
        // A split wave64 compute program: the console lane is
        // `LocalInvocationIndex & 63` (as `mbcnt` takes it), so a lane in the
        // other host subgroup is addressed exactly, with no exchange: each
        // invocation owns its own register and writes it when it is the lane.
        let console_lane = self.split_lane_index(b);
        let lane = match console_lane {
            Some(l) => l,
            None => self.lane_index(b)?,
        };
        let lane_u = b.bitcast(u32_, lane);
        let lane_u = if self.packed_wave32() {
            let mask = b.constant_u32(31);
            b.bitwise_and(u32_, lane_u, mask)
        } else {
            lane_u
        };
        let raw_target = self.bits_of(b, inst, v.src[1]);
        let target_u = b.bitcast(u32_, raw_target);
        let width = if console_lane.is_some() {
            63
        } else if self.ir.wave64 {
            self.host_lanes.saturating_sub(1).min(63)
        } else {
            31
        };
        let mask = b.constant_u32(width);
        let target = b.bitwise_and(u32_, target_u, mask);
        let is_lane = b.iequal(self.types.bool_, lane_u, target);
        let new_val = self.bits_of(b, inst, v.src[0]);
        let old_val = self.load_reg_i32(b, dst);
        Ok(b.select(i32_, is_lane, new_val, old_val))
    }
}
