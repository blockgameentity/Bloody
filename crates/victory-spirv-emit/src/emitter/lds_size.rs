//! The declared size of the `Workgroup` LDS array (`VICTORY_LDS_EXACT`).

use super::memory::LDS_DWORDS;

/// `VICTORY_LDS_EXACT=1` (off by default): declare the `Workgroup` array at the
/// size the program's own header asks for (compute `rsrc2` LDS_SIZE, mesh
/// `lds_bytes`; rounded up to a power of two, indices masked into it) instead of
/// the console's 64 KiB maximum. A 64 KiB `Workgroup` variable leaves an SM
/// room for one workgroup (Ada: 100 KiB of shared memory per SM), so a 64-thread
/// compute group runs with 2 resident warps and nothing hides memory latency.
pub(crate) fn lds_exact() -> bool {
    std::env::var_os("VICTORY_LDS_EXACT").is_some_and(|v| v == "1")
}

/// The declared LDS length in dwords for a program, a power of two; the
/// maximum when the switch is off or the header names no size.
pub(crate) fn lds_dwords_for(program: &victory_shader::native::NativeProgram) -> u32 {
    use victory_shader::native::StageIo;
    if !lds_exact() {
        return LDS_DWORDS;
    }
    let bytes = match &program.io {
        StageIo::Cs(cs) => cs.lds_bytes(),
        StageIo::Ms(ms) => ms.lds_bytes,
        _ => 0,
    };
    if bytes == 0 {
        return LDS_DWORDS;
    }
    bytes.div_ceil(4).next_power_of_two().clamp(64, LDS_DWORDS)
}
