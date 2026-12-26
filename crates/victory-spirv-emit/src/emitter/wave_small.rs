//! `VICTORY_WAVE_REDUCE_SMALL` (keyed; on by default, `=0` = old): a wave64 group of at most 32 threads is one host
//! subgroup, so its other half is empty and the Reduce is the whole answer, at any block. RDNA2 ISA:
//! `s_or_saveexec_b64 -1` turns on the lanes the group has not, too, and `v_cndmask` gives them the identity. On the
//! host they do not exist, and a shuffle that names one is undefined: `ShallowWaterSim:CS_GenerateDisturbOverlappingPairs`
//! (5f7acb70b1c19f97, one thread) counted its pairs several times.

use victory_shader::native::{HwStage, NativeProgram, StageIo};

/// Whether the console wave64 of `program` is one host subgroup: its workgroup has no thread past `host_lanes`.
pub(crate) fn one_subgroup(program: &NativeProgram, host_lanes: u32) -> bool {
    let StageIo::Cs(cs) = &program.io else { return false };
    program.stage == HwStage::Cs
        && cs.threads.iter().map(|t| (*t).max(1)).product::<u32>() <= host_lanes
        && std::env::var_os("VICTORY_WAVE_REDUCE_SMALL").is_none_or(|v| v != "0")
}
