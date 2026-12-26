//! `VICTORY_UNSET_SGPR` (keyed; on by default, `=0` = old): a join of an SGPR nobody wrote and one known value is that
//! value, for the resource tracker (`resource.rs`).
//!
//! RDNA2 ISA, "Initial wave state": the hardware loads the user SGPRs and the enabled system SGPRs; every other one
//! holds no defined value. `indirect_light_probes:CS_Alpha_Schedule` (667cc1a585e8888d) writes the high half of a root
//! table's pointer (`s_mov_b32 s25, 0`) in a region behind `s_and_saveexec` and loads descriptors through `s[24:25]` after
//! it: on the console the wave always goes in, so `s25` is 0. The join (unset, 0) hid the root table, the address was taken
//! from registers, where no root pointer is, and the last image store and three buffer stores of the program were lost.

use crate::ir::{Reg, Value};
use crate::native::HwStage;

/// The most SGPRs a compute wave starts with: 16 user, three group ids, the group info, the scratch offset.
const MOST_AT_START: u8 = 16 + 3 + 1 + 1;
/// General SGPRs end here (VCC and the rest follow).
const GENERAL: u8 = 106;

/// Per value: an input in a register the hardware never sets. None without the switch, or outside compute.
pub(crate) fn unset(inputs: &[(Reg, Value)], stage: HwStage, values: usize) -> Vec<bool> {
    let mut out = vec![false; values];
    if stage == HwStage::Cs && std::env::var_os("VICTORY_UNSET_SGPR").is_none_or(|v| v != "0") {
        for (_, v) in inputs.iter().filter(|(r, _)| matches!(r, Reg::S(n) if (MOST_AT_START..GENERAL).contains(n))) {
            out[v.0 as usize] = true;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::native::{HwStage, RootParam, RootType};
    use crate::resource::{REGISTER, track};

    /// `s24 = s2; if (lanes) { s25 = <hi> } ; s_load_dwordx4 s[8:11], s[24:25], 0x20; buffer_load_dword`.
    fn param_with(high: u32) -> Option<usize> {
        let words = [
            0xBE98_0302, // s_mov_b32 s24, s2
            0x7D88_0081, // v_cmp_gt_u32 vcc, 1, v0
            0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
            0xBF88_0001, // s_cbranch_execz to the restore
            high,
            0xBEFE_0400, // s_mov_b64 exec, s[0:1]
            0xF408_020C, 0xFA00_0020, // s_load_dwordx4 s[8:11], s[24:25], 0x20
            0xE030_2000, 0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen
            0xBF81_0000,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 256).unwrap();
        let table = RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 0 };
        let st = crate::structure::structure(&p).ok();
        track(&p, &[table], HwStage::Cs, st.as_ref()).ok().map(|r| r.scalar[0].1.param)
    }

    #[test]
    fn a_half_written_behind_a_lane_branch_keeps_its_root_table() {
        const ZERO: u32 = 0xBE99_0380; // s_mov_b32 s25, 0
        assert_eq!(param_with(ZERO), Some(0));
        // A user SGPR is a value of its own.
        const S25_IS_S3: u32 = 0xBE99_0303;
        assert_ne!(param_with(S25_IS_S3), Some(0));
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_UNSET_SGPR", "0") };
        assert!(matches!(param_with(ZERO), None | Some(REGISTER)));
    }
}
