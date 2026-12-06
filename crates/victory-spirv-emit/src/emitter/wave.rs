//! The host's wave width, and what a console wave wider than it cannot say.
//!
//! A console program is written against a wave of 64 lanes (GFX10's widest, and
//! what `native::NativeProgram::wave64` names). Vulkan has one cross-lane unit
//! per shader: the subgroup. On a host whose waves are 64 lanes wide a console
//! wave *is* a subgroup, which is the translation everything here assumes --
//! `SubgroupLocalInvocationId` is the console's lane index, and a DPP, a
//! swizzle or a readlane is one `OpGroupNonUniform*` over the whole wave.
//!
//! On a host of 32-lane waves a console wave64 is **two host subgroups**, and
//! no SPIR-V instruction reaches from one into the other. What survives the
//! split unchanged is everything whose reach is narrower than a host wave:
//!
//! * `ds_swizzle_b32` in quad mode reads within a row of 4, and in bitmask mode
//!   within the lane's group of 32 (`lane & !31 | ((lane & 31 & and) | or) ^ xor`),
//!   so a host wave of 32 lanes holds the whole group;
//! * DPP16 selects within a row of 16 (`lane & 0x30` keeps the row), DPP8
//!   within a group of 8;
//! * `ds_bpermute_b32` permutes within the lane's group of 32;
//! * a `v_cmpx`/EXEC mask is per-lane booleans by the time the emitter sees it
//!   (`structure` removes EXEC), so a guard is one selection on this lane's own
//!   bit and no 64-lane mask is balloted.
//!
//! What does not survive is a lane *exchange* whose lane is in the other half:
//! `v_readlane_b32 s2, v0, 40` asks the second host wave for a value, and a
//! shuffle index at or past `SubgroupSize` is undefined behaviour. Those are
//! refused by name ([`super::operands::Emitter::lane_past_host_wave`]) rather
//! than translated into a shuffle that reads some other lane, because a wrong
//! lane is a wrong picture with no error anywhere.
//!
//! The width comes from `victory_shader::emit::host_max_wave`, which the device
//! sets from its `VkPhysicalDeviceSubgroupProperties::waveLaneCountMax`
//! (`victory-gpu::host`) and a caller can state with `VICTORY_HOST_MAX_WAVE`.

use victory_shader::gfx10::Operand;

use super::operands::const_value;

/// Lanes in a console wave: the widest GFX10 has, and what a wave64 program's
/// lane numbering, masks and wave id are laid out in.
pub(crate) const CONSOLE_WAVE: u32 = 64;

/// The lanes one host wave carries.
///
/// Zero means the device stated nothing, and 64 is then the honest assumption:
/// it is the console's own wave, and it is what this crate translated for
/// before the width was read at all. A width above the console's is the
/// console's, because no lane above its own wave is addressable.
pub(crate) fn host_lanes() -> u32 {
    match victory_shader::emit::host_max_wave() {
        0 => CONSOLE_WAVE,
        stated if stated > CONSOLE_WAVE => CONSOLE_WAVE,
        stated => stated,
    }
}

/// The lane a constant operand names, when it names one.
///
/// `v_readlane_b32`/`v_writelane_b32` take their lane as an SGPR or an inline
/// constant; only the constant form can be checked at translation time, and it
/// is the form every spill and every hand-written program uses.
pub(crate) fn constant_lane(operand: Operand) -> Option<u32> {
    match operand {
        Operand::Literal(x) => Some(x),
        // Codes 128..=192 are the inline integers 0..=64; the rest of the
        // inline space is negative or a float bit pattern, not a lane.
        Operand::Const(code) => u32::try_from(const_value(code)).ok(),
        _ => None,
    }
}
